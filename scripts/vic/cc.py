import time
import threading
import numpy as np


class ComplianceController:
    """
    导纳式柔顺控制器

    用法：
        controller = ComplianceController(
            control_dim=1,
            force_dim=3,
            stiffness=300.0,
            damping=20.0,
            inertia=1.0,
            force_projection=[0, 0, 1],
            freq=200
        )

        x_out = controller.update(x_cmd=[20.0], force=[0.1, 0.2, 3.0])
    """

    def __init__(
        self,
        control_dim=1,
        force_dim=3,
        stiffness=300.0,
        stiffness_negative=None,
        damping=20.0,
        inertia=1.0,
        force_projection=None,
        freq=200,
        force_ref=None,
        max_offset=None,
        max_velocity=None,
        max_acceleration=None,
    ):
        self.control_dim = int(control_dim)
        self.force_dim = int(force_dim)

        self.freq = float(freq)
        self.dt_default = 1.0 / self.freq

        self.K = self._to_vector(stiffness, self.control_dim)
        self.K_positive = self.K
        self.K_negative = (
            self.K.copy()
            if stiffness_negative is None
            else self._to_vector(stiffness_negative, self.control_dim)
        )
        self.D = self._to_vector(damping, self.control_dim)
        self.M = self._to_vector(inertia, self.control_dim)

        if np.any(self.K_negative < 0):
            raise ValueError("stiffness_negative must be >= 0")

        if np.any(self.M <= 0):
            raise ValueError("inertia 必须大于 0")
        if np.any(self.D < 0):
            raise ValueError("damping 不能小于 0")
        if np.any(self.K < 0):
            raise ValueError("stiffness 不能小于 0")

        self.force_ref = (
            np.zeros(self.force_dim)
            if force_ref is None
            else np.asarray(force_ref, dtype=float).reshape(self.force_dim)
        )

        if force_projection is None:
            # 默认：夹爪一维控制使用 Fz
            self.force_projection = np.zeros((self.control_dim, self.force_dim))
            self.force_projection[0, min(2, self.force_dim - 1)] = 1.0
        else:
            fp = np.asarray(force_projection, dtype=float)

            if fp.ndim == 1:
                fp = fp.reshape(1, -1)

            if fp.shape != (self.control_dim, self.force_dim):
                raise ValueError(
                    f"force_projection 形状应为 "
                    f"({self.control_dim}, {self.force_dim})，当前为 {fp.shape}"
                )

            self.force_projection = fp

        self.max_offset = self._optional_vector(max_offset, self.control_dim)
        self.max_velocity = self._optional_vector(max_velocity, self.control_dim)
        self.max_acceleration = self._optional_vector(max_acceleration, self.control_dim)

        self.offset = np.zeros(self.control_dim)
        self.velocity = np.zeros(self.control_dim)
        self.acceleration = np.zeros(self.control_dim)

        self.last_time = None

        self.lock = threading.RLock()
        self.running = False
        self.thread = None

        self.loop_count = 0
        self.jitter_history = []

    def _to_vector(self, value, dim):
        arr = np.asarray(value, dtype=float)

        if arr.ndim == 0:
            return np.full(dim, float(arr))

        arr = arr.reshape(-1)
        if arr.size != dim:
            raise ValueError(f"参数维度应为 {dim}，当前为 {arr.size}")

        return arr

    def _optional_vector(self, value, dim):
        if value is None:
            return None
        return self._to_vector(value, dim)

    def reset_state(self):
        """
        清除柔顺状态。
        通常在夹爪重新使能、重新标定、切换任务时调用。
        """
        with self.lock:
            self.offset[:] = 0.0
            self.velocity[:] = 0.0
            self.acceleration[:] = 0.0
            self.last_time = None

    def set_force_ref(self, force_ref):
        """
        设置参考力。

        比如夹爪希望保持 3N 接触力，且用 Fz 控制：
            set_force_ref([0, 0, 3])
        """
        force_ref = np.asarray(force_ref, dtype=float).reshape(self.force_dim)
        with self.lock:
            self.force_ref = force_ref.copy()

    def tare_force(self, current_force):
        """
        力传感器清零。

        把当前力作为零点，后续控制中会自动减掉。
        """
        current_force = np.asarray(current_force, dtype=float).reshape(self.force_dim)
        with self.lock:
            self.force_ref = current_force.copy()

    def update(self, x_cmd, force, dt=None):
        """
        单步柔顺控制。

        参数：
            x_cmd: 控制输入位置，shape = (control_dim,)
            force: 当前力，shape = (force_dim,)
            dt: 控制周期，不传则内部自动计算

        返回：
            x_out: 柔顺修正后的位置
        """
        now = time.perf_counter()

        with self.lock:
            x_cmd = np.asarray(x_cmd, dtype=float).reshape(self.control_dim)
            force = np.asarray(force, dtype=float).reshape(self.force_dim)

            if dt is None:
                if self.last_time is None:
                    dt = self.dt_default
                else:
                    dt = now - self.last_time

                self.last_time = now

            dt = float(dt)

            if dt <= 0:
                dt = self.dt_default

            # 防止系统突然卡顿后，积分步长过大导致位置跳变
            dt = min(dt, 3.0 * self.dt_default)

            # 把 3维/6维力映射到控制维度
            # 例如夹爪一维控制时，通常只取法向力 Fz
            force_error = force - self.force_ref
            generalized_force = self.force_projection @ force_error

            # 导纳模型：
            # M * a + D * v + K * x = F
            active_stiffness = np.where(self.offset >= 0.0, self.K_positive, self.K_negative)
            self.acceleration = (
                generalized_force
                - self.D * self.velocity
                - active_stiffness * self.offset
            ) / self.M

            if self.max_acceleration is not None:
                self.acceleration = np.clip(
                    self.acceleration,
                    -self.max_acceleration,
                    self.max_acceleration,
                )

            self.velocity = self.velocity + self.acceleration * dt

            if self.max_velocity is not None:
                self.velocity = np.clip(
                    self.velocity,
                    -self.max_velocity,
                    self.max_velocity,
                )

            self.offset = self.offset + self.velocity * dt

            if self.max_offset is not None:
                self.offset = np.clip(
                    self.offset,
                    -self.max_offset,
                    self.max_offset,
                )

            x_out = x_cmd + self.offset
            if np.linalg.norm(generalized_force) < 0.02:
                if np.linalg.norm(self.velocity) < 0.05:
                    self.velocity[:] = 0.0
            return x_out.copy()

    def get_state(self):
        """
        获取当前柔顺状态。
        """
        with self.lock:
            return {
                "offset": self.offset.copy(),
                "velocity": self.velocity.copy(),
                "acceleration": self.acceleration.copy(),
                "force_ref": self.force_ref.copy(),
            }

    def start_loop(self, read_callback, write_callback):
        """
        启动 200Hz 控制线程。

        read_callback 需要返回：
            x_cmd, force

        write_callback 接收：
            x_out

        示例：
            def read():
                return [20.0], sensor.get_force()

            def write(x):
                motor.set_position(x[0])

            controller.start_loop(read, write)
        """
        if self.running:
            return

        self.running = True
        self.thread = threading.Thread(
            target=self._loop,
            args=(read_callback, write_callback),
            daemon=True,
        )
        self.thread.start()

    def stop_loop(self):
        """
        停止控制线程。
        """
        self.running = False

        if self.thread is not None:
            self.thread.join(timeout=1.0)
            self.thread = None

    def _loop(self, read_callback, write_callback):
        period_ns = int(1e9 / self.freq)
        next_time = time.perf_counter_ns()

        self.loop_count = 0
        self.jitter_history.clear()

        while self.running:
            start_ns = time.perf_counter_ns()

            x_cmd, force = read_callback()
            x_out = self.update(x_cmd, force, dt=self.dt_default)
            write_callback(x_out)

            self.loop_count += 1

            next_time += period_ns
            now_ns = time.perf_counter_ns()

            sleep_ns = next_time - now_ns

            if sleep_ns > 0:
                time.sleep(sleep_ns / 1e9)
            else:
                # 如果已经超时，不再补睡，直接进入下一轮
                next_time = now_ns

            end_ns = time.perf_counter_ns()
            actual_period = (end_ns - start_ns) / 1e9
            jitter = actual_period - self.dt_default
            self.jitter_history.append(jitter)

            if len(self.jitter_history) > 1000:
                self.jitter_history.pop(0)

    def get_loop_info(self):
        """
        查看控制循环运行情况。
        """
        with self.lock:
            if len(self.jitter_history) == 0:
                return {
                    "loop_count": self.loop_count,
                    "mean_jitter": 0.0,
                    "max_abs_jitter": 0.0,
                }

            jitters = np.asarray(self.jitter_history)

            return {
                "loop_count": self.loop_count,
                "mean_jitter": float(np.mean(jitters)),
                "max_abs_jitter": float(np.max(np.abs(jitters))),
            }

    def set_stiffness(self, stiffness, stiffness_negative=None):
        """
        运行时更新柔顺刚度。

        stiffness: 正向 offset 使用的刚度，shape=(control_dim,)
        stiffness_negative: 负向 offset 使用的刚度；如果不传，则与 stiffness 相同
        """
        k_pos = self._to_vector(stiffness, self.control_dim)

        if stiffness_negative is None:
            k_neg = k_pos.copy()
        else:
            k_neg = self._to_vector(stiffness_negative, self.control_dim)

        if np.any(k_pos < 0) or np.any(k_neg < 0):
            raise ValueError("stiffness must be >= 0")

        with self.lock:
            self.K = k_pos.copy()
            self.K_positive = k_pos.copy()
            self.K_negative = k_neg.copy()


    def get_stiffness(self):
        """读取当前刚度，便于记录数据。"""
        with self.lock:
            return {
                "K_positive": self.K_positive.copy(),
                "K_negative": self.K_negative.copy(),
            }
        
    def __del__(self):
        self.stop_loop()
   
