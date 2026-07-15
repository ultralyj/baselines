#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
hardware.py
===========
硬件接口对象 - 统一管理所有硬件连接并缓存高频数据。

管理设备:
  - UR5 机械臂 (RTDE): 关节角度 + TCP 位姿 (读) + servoL (写)
  - Robotiq 2F-85 夹爪 (Modbus RTU): 位置读/写
  - 双 M2020 Elite 触觉传感器 (串口): 分布力 (54维) + 合力 wrench (12维)
  - Intel RealSense 相机 (USB): RGB 图像

缓存策略:
  - wrench 缓存: ComplianceLoop 通过 read_and_cache_wrench() 读取并缓存,
                 ObservationCollector 通过 get_cached_wrench() 读取缓存
  - 分布力缓冲区: 100Hz 后台线程读取 distributed_force (54维) 存入 deque,
                 ObservationCollector 通过 get_tactile_history() 采样

用法:
    hw_cfg = load_hardware_config()
    hw = HardwareInterface(hw_cfg)
    hw.connect()
    pose = hw.get_tcp_pose()
    hw.servoL(target_pose)
    hw.close()
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rtde_control
import rtde_receive
import pyrealsense2 as rs

# 将 scripts/ 加入 sys.path 以导入 vic 包
SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from .dual_tactile_reader import DualTactileReader
from .robotiq import Robotiq2F85

logger = logging.getLogger(__name__)

# --- 结构常量 (由硬件物理结构决定, 非可配参数) ---
N_JOINTS = 6      # UR5 6 自由度
N_TCP = 6         # TCP 位姿 (x, y, z, rx, ry, rz)
N_GRIPPER = 1     # 夹爪位置
N_WRENCH = 12     # 双指 wrench (6 + 6)
N_STIFFNESS = 6   # 3 平移 + 3 旋转
N_LOOP = 1        # 循环计数
STATE_DIM = N_JOINTS + N_TCP + N_GRIPPER + N_WRENCH + N_STIFFNESS + N_LOOP  # 32
TACTILE_INPUT_DIM = 54  # left(9,3)=27 + right(9,3)=27


@dataclass
class HardwareConfig:
    """硬件配置。"""
    robot_ip: str
    gripper_port: str
    gripper_slave_id: int
    camera_serials: dict[str, str]
    camera_width: int
    camera_height: int
    camera_fps: int
    tactile_left_port: str
    tactile_right_port: str
    tactile_module_id: int
    tactile_force_full_scale: float
    tactile_force_deadband: list[float]
    tactile_sensor_pos_left: list[float]
    tactile_sensor_pos_right: list[float]
    tactile_history_len: int
    tactile_low_history_len: int
    tactile_buffer_fps: float
    tactile_buffer_size: int
    calibrate_tactile: bool
    calibrate_wait_s: float
    default_ur5_home: list[float]


class HardwareInterface:
    """硬件接口对象 - 统一管理所有硬件连接并缓存高频数据。

    Args:
        config: HardwareConfig 数据类 (由 config_loader 加载)。
    """

    def __init__(self, config: HardwareConfig):
        self.config = config

        # --- 硬件句柄 (connect() 中赋值) ---
        self.rtde_rec = None
        self.rtde_ctrl = None
        self.gripper = None
        self.tactile: DualTactileReader | None = None
        self._rs_pipelines: dict[str, Any] = {}

        # --- 触觉分布力缓冲区 ---
        self._tactile_buffer: deque[tuple[float, np.ndarray]] = deque(
            maxlen=config.tactile_buffer_size
        )
        self._tactile_lock = threading.Lock()
        self._buffer_thread: threading.Thread | None = None
        self._buffer_running = threading.Event()

        # --- wrench 缓存 (由 ComplianceLoop 写, ObservationCollector 读) ---
        self._wrench_cache: np.ndarray = np.zeros(N_WRENCH, dtype=float)
        self._wrench_lock = threading.Lock()

        self._connected = False

    # ------------------------------------------------------------------
    # 便捷属性
    # ------------------------------------------------------------------

    @property
    def camera_serials(self) -> dict[str, str]:
        return self.config.camera_serials

    @property
    def tactile_history_len(self) -> int:
        return self.config.tactile_history_len

    @property
    def tactile_low_history_len(self) -> int:
        return self.config.tactile_low_history_len

    # ------------------------------------------------------------------
    # 连接 / 断开
    # ------------------------------------------------------------------

    def connect(self) -> None:
        """连接所有硬件设备并启动后台线程。"""
        if self._connected:
            logger.warning("HardwareInterface already connected.")
            return

        cfg = self.config

        # 1. UR5 RTDE
        logger.info("Connecting UR5 RTDE at %s ...", cfg.robot_ip)
        self.rtde_rec = rtde_receive.RTDEReceiveInterface(cfg.robot_ip)
        self.rtde_ctrl = rtde_control.RTDEControlInterface(cfg.robot_ip)
        logger.info(
            "UR5 connected. joints=%s",
            self._format_joints(self.rtde_rec.getActualQ()),
        )
        logger.info("Go to home pose...")
        self.moveJ(cfg.default_ur5_home)

        # 2. 触觉传感器
        logger.info(
            "Connecting tactile sensors: left=%s right=%s",
            cfg.tactile_left_port,
            cfg.tactile_right_port,
        )
        self.tactile = DualTactileReader(
            left_port=cfg.tactile_left_port,
            right_port=cfg.tactile_right_port,
            module_id=cfg.tactile_module_id,
            force_full_scale=cfg.tactile_force_full_scale,
            force_deadband=cfg.tactile_force_deadband,
            sensor_pos_left=cfg.tactile_sensor_pos_left,
            sensor_pos_right=cfg.tactile_sensor_pos_right,
        )
        if cfg.calibrate_tactile:
            logger.info("Calibrating tactile sensors (wait %.1fs) ...", cfg.calibrate_wait_s)
            self.tactile.calibrate(wait_s=cfg.calibrate_wait_s)
        logger.info("Tactile sensors connected.")

        # 3. Robotiq 夹爪
        logger.info("Connecting Robotiq gripper at %s ...", cfg.gripper_port)
        self.gripper = Robotiq2F85(
            port=cfg.gripper_port,
            slave_id=cfg.gripper_slave_id,
        )
        self.gripper.connect()
        self.gripper.activate()
        self.gripper.start_control_thread(
            frequency=30.0,
            send_if_same=False,
            min_position_delta=1,
            read_status=True,
        )
        logger.info("Gripper connected and activated.")

        # 4. RealSense 相机
        for cam_name, serial in cfg.camera_serials.items():
            logger.info("Starting RealSense '%s' (serial=%s) ...", cam_name, serial)
            pipeline = rs.pipeline()
            rscfg = rs.config()
            rscfg.enable_device(serial)
            rscfg.enable_stream(
                rs.stream.color,
                cfg.camera_width,
                cfg.camera_height,
                rs.format.rgb8,
                cfg.camera_fps,
            )
            pipeline.start(rscfg)
            self._rs_pipelines[cam_name] = pipeline
        logger.info("All cameras started.")

        # 5. 启动触觉分布力缓冲线程
        self._buffer_running.set()
        self._buffer_thread = threading.Thread(
            target=self._tactile_buffer_loop,
            name="TactileBufferThread",
            daemon=True,
        )
        self._buffer_thread.start()

        # 6. 等待缓冲区填充
        self._wait_for_tactile_buffer(
            min_samples=cfg.tactile_history_len, timeout_s=3.0
        )

        self._connected = True
        logger.info("HardwareInterface connected.")

    def close(self) -> None:
        """停止所有线程并断开硬件连接。"""
        # 停止触觉缓冲线程
        self._buffer_running.clear()
        if self._buffer_thread is not None and self._buffer_thread.is_alive():
            self._buffer_thread.join(timeout=2.0)
        self._buffer_thread = None

        # 断开夹爪
        if self.gripper is not None:
            try:
                self.gripper.close_port()
            except Exception:
                logger.exception("Failed to close gripper.")
            self.gripper = None

        # 断开触觉
        if self.tactile is not None:
            try:
                self.tactile.close()
            except Exception:
                logger.exception("Failed to close tactile reader.")
            self.tactile = None

        # 停止相机
        for name, pipeline in self._rs_pipelines.items():
            try:
                pipeline.stop()
            except Exception:
                logger.exception("Failed to stop camera '%s'.", name)
        self._rs_pipelines.clear()

        # 停止 servo + 断开 RTDE control
        if self.rtde_ctrl is not None:
            try:
                self.rtde_ctrl.servoStop()
            except Exception:
                logger.exception("Failed to servoStop.")
            try:
                self.rtde_ctrl.stopJ()
            except Exception:
                pass
            try:
                self.rtde_ctrl.disconnect()
            except Exception:
                logger.exception("Failed to disconnect RTDE control.")
            self.rtde_ctrl = None

        # 断开 RTDE receive
        if self.rtde_rec is not None:
            try:
                self.rtde_rec.disconnect()
            except Exception:
                logger.exception("Failed to disconnect RTDE receive.")
            self.rtde_rec = None

        self._connected = False
        logger.info("HardwareInterface disconnected.")

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    # ------------------------------------------------------------------
    # 数据读取 (供 ObservationCollector 使用)
    # ------------------------------------------------------------------

    def get_tcp_pose(self) -> np.ndarray:
        """读取当前 TCP 位姿 (6,) [x, y, z, rx, ry, rz] (m + axis-angle rad)。"""
        return np.asarray(self.rtde_rec.getActualTCPPose(), dtype=float)

    def get_joints(self) -> np.ndarray:
        """读取当前关节角度 (6,) rad。"""
        return np.asarray(self.rtde_rec.getActualQ(), dtype=float)

    def get_gripper_position(self) -> float:
        """读取夹爪位置, 归一化到 0=open, 1=closed。"""
        status = self.gripper.get_latest_status()
        if status is None:
            return 0.0
        return float(status.position) / 255.0

    def get_camera_frame(self, cam_name: str) -> np.ndarray:
        """从 RealSense 读取一帧 RGB 图像 (H, W, 3) uint8。"""
        pipeline = self._rs_pipelines[cam_name]
        frames = pipeline.wait_for_frames(timeout_ms=2000)
        color_frame = frames.get_color_frame()
        if not color_frame:
            raise RuntimeError(f"RealSense '{cam_name}' returned empty frame.")
        return np.asanyarray(color_frame.get_data())  # (H, W, 3) RGB

    def get_tactile_history(self) -> tuple[np.ndarray, np.ndarray]:
        """从缓冲区采样高频和低频触觉历史。

        Returns:
            tactile_history: (tactile_history_len, 54) float32
            tactile_low:     (tactile_low_history_len, 54) float32
        """
        with self._tactile_lock:
            buffer = list(self._tactile_buffer)

        n = len(buffer)
        dim = TACTILE_INPUT_DIM
        hist_len = self.config.tactile_history_len
        low_len = self.config.tactile_low_history_len

        if n == 0:
            return (
                np.zeros((hist_len, dim), dtype=np.float32),
                np.zeros((low_len, dim), dtype=np.float32),
            )

        values = np.stack([sample for _, sample in buffer])  # (n, 54)

        # 高频历史: 取最后 hist_len 个样本
        if n >= hist_len:
            history = values[-hist_len:]
        else:
            pad = np.zeros((hist_len - n, dim), dtype=np.float32)
            history = np.concatenate([pad, values], axis=0)

        # 低频历史: 均匀采样 low_len 个点
        if n >= low_len:
            indices = np.linspace(0, n - 1, low_len, dtype=int)
            low = values[indices]
        else:
            pad = np.zeros((low_len - n, dim), dtype=np.float32)
            low = np.concatenate([pad, values], axis=0)

        return history.astype(np.float32), low.astype(np.float32)

    # ------------------------------------------------------------------
    # Wrench 缓存 (由 ComplianceLoop 写, ObservationCollector 读)
    # ------------------------------------------------------------------

    def read_and_cache_wrench(self) -> np.ndarray | None:
        """读取最新 wrench 并缓存 (由 ComplianceLoop 在 200Hz 回调中调用)。

        Returns:
            (12,) 归一化 wrench [wrench_l(6), wrench_r(6)], 或 None
        """
        wrench = self.tactile.read_lr_wrench_normalized()
        if wrench is not None:
            with self._wrench_lock:
                self._wrench_cache = np.asarray(wrench, dtype=float)
        return wrench

    def get_cached_wrench(self) -> np.ndarray:
        """读取缓存的 wrench (由 ObservationCollector 调用, 不触发传感器读取)。"""
        with self._wrench_lock:
            return self._wrench_cache.copy()

    # ------------------------------------------------------------------
    # 控制输出 (供 ComplianceLoop 使用)
    # ------------------------------------------------------------------

    def servoL(
        self,
        pose: np.ndarray | list[float],
        *,
        speed: float,
        acc: float,
        servo_time: float,
        lookahead: float,
        gain: int,
    ) -> None:
        """发送 servoL 指令到 UR5。"""
        self.rtde_ctrl.servoL(
            np.asarray(pose, dtype=float).tolist(),
            speed,
            acc,
            servo_time,
            lookahead,
            gain,
        )

    def set_gripper_position_01(self, position_01: float) -> None:
        """设置夹爪目标位置 (0=open, 1=closed)。"""
        position_01 = max(0.0, min(1.0, float(position_01)))
        self.gripper.set_target_position(
            position=int(position_01 * 255),
            speed=100,
            force=80,
        )

    def moveJ(self, joints: np.ndarray | list[float], speed: float = 1.0, acc: float = 1.0) -> None:
        """关节空间移动 (用于初始化)。"""
        self.rtde_ctrl.moveJ(
            np.asarray(joints, dtype=float).tolist(),
            speed,
            acc,
        )

    # ------------------------------------------------------------------
    # 内部: 触觉分布力缓冲区
    # ------------------------------------------------------------------

    def _tactile_buffer_loop(self) -> None:
        """后台线程: 以 ~100Hz 读取分布力并缓存到 deque。"""
        period = 1.0 / max(self.config.tactile_buffer_fps, 1.0)

        while self._buffer_running.is_set():
            t0 = time.perf_counter()

            try:
                latest_l = self.tactile.sensor_l.get_latest()
                latest_r = self.tactile.sensor_r.get_latest()

                dist_l = latest_l.get("distributed_force")
                dist_r = latest_r.get("distributed_force")

                if dist_l is not None and dist_r is not None:
                    flat_l = np.asarray(
                        [p["force_N"] for p in dist_l], dtype=float
                    ).reshape(-1)  # (27,)
                    flat_r = np.asarray(
                        [p["force_N"] for p in dist_r], dtype=float
                    ).reshape(-1)  # (27,)
                    sample = np.concatenate([flat_l, flat_r])  # (54,)
                    ts = time.monotonic()

                    with self._tactile_lock:
                        self._tactile_buffer.append((ts, sample))

            except Exception:
                logger.debug("Tactile buffer read failed.", exc_info=True)

            elapsed = time.perf_counter() - t0
            sleep_time = period - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _wait_for_tactile_buffer(self, min_samples: int, timeout_s: float) -> None:
        """等待触觉缓冲区积累至少 min_samples 个样本。"""
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            with self._tactile_lock:
                n = len(self._tactile_buffer)
            if n >= min_samples:
                return
            time.sleep(0.05)
        logger.warning(
            "Tactile buffer only has %d/%d samples after %.1fs. "
            "Tactile history will be zero-padded.",
            len(self._tactile_buffer),
            min_samples,
            timeout_s,
        )

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------

    @staticmethod
    def _format_joints(joints, precision: int = 3) -> str:
        return "[" + ", ".join(f"{j:.{precision}f}" for j in joints) + "]"
