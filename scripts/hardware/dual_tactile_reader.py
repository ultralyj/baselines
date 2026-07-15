import logging
import threading
import time
from collections import deque
from typing import Any

import numpy as np

from .m2020 import M2020EliteTactileSensor


logger = logging.getLogger(__name__)


class DualTactileReader:
    """
    双指尖 M2020 触觉传感器读取与归一化封装。

    arm 用 12 维输入：
        [Fx_l, Fy_l, Fz_l, Tx_l, Ty_l, Tz_l,
         Fx_r, Fy_r, Fz_r, Tx_r, Ty_r, Tz_r]

    gripper 用 6 维输入：
        [Fx_l, Fy_l, Fz_l, Fx_r, Fy_r, Fz_r]
    """

    def __init__(
        self,
        left_port: str,
        right_port: str,
        module_id: int = 0x00,
        force_full_scale: float = 25.0,
        force_deadband: list[float] | np.ndarray | None = None,
        sensor_pos_left: list[float] | np.ndarray | None = None,
        sensor_pos_right: list[float] | np.ndarray | None = None,
        auto_start: bool = True,
        episode_sample_interval_s: float = 0.005,
        max_episode_samples: int = 200_000,
    ):
        if episode_sample_interval_s <= 0:
            raise ValueError("episode_sample_interval_s must be positive")
        if max_episode_samples <= 0:
            raise ValueError("max_episode_samples must be positive")

        self.force_full_scale = float(force_full_scale)
        self.force_deadband = (
            np.asarray(force_deadband, dtype=float)
            if force_deadband is not None
            else np.array([0.3, 0.3, 0.3], dtype=float)
        )
        self.sensor_pos_left = (
            np.asarray(sensor_pos_left, dtype=float)
            if sensor_pos_left is not None
            else np.array([0.0, 0.02, 0.0], dtype=float)
        )
        self.sensor_pos_right = (
            np.asarray(sensor_pos_right, dtype=float)
            if sensor_pos_right is not None
            else np.array([0.0, -0.02, 0.0], dtype=float)
        )

        self.sensor_l = M2020EliteTactileSensor(
            port=left_port,
            module_id=module_id,
            auto_start=auto_start,
        )
        self.sensor_r = M2020EliteTactileSensor(
            port=right_port,
            module_id=module_id,
            auto_start=auto_start,
        )

        self.torque_full_scale_l = self._calc_torque_full_scale(self.sensor_pos_left)
        self.torque_full_scale_r = self._calc_torque_full_scale(self.sensor_pos_right)

        self._episode_sample_interval_s = episode_sample_interval_s
        self._episode_buffer = deque(maxlen=max_episode_samples)
        self._episode_lock = threading.Lock()
        self._episode_recording = False
        self._episode_start_monotonic: float | None = None
        self._last_buffered_sensor_sequences: tuple[int | None, int | None] = (None, None)
        self._episode_samples_seen = 0
        self._episode_stop_event = threading.Event()
        self._episode_thread = threading.Thread(
            target=self._episode_buffer_loop,
            name="DualTactileEpisodeBufferThread",
            daemon=True,
        )
        self._episode_thread.start()

    def _calc_torque_full_scale(self, sensor_pos_in_tool):
        value = self.force_full_scale * np.linalg.norm(sensor_pos_in_tool)
        return value if value > 1e-6 else 1.0

    def calibrate(self, wait_s=1.0):
        time.sleep(wait_s)
        self.sensor_l.calibrate()
        self.sensor_r.calibrate()

    def read_force_N(self, sensor):
        force_msg = sensor.get_resultant_force()

        if force_msg is None:
            return None

        force_N = np.asarray(force_msg["force_N"], dtype=float)

        for i in range(3):
            if abs(force_N[i]) < self.force_deadband[i]:
                force_N[i] = 0.0

        return force_N

    def force_to_wrench_normalized(self, force_N, sensor_pos_in_tool, torque_full_scale_Nm):
        torque_Nm = np.cross(sensor_pos_in_tool, force_N)

        force_norm = force_N / self.force_full_scale
        torque_norm = torque_Nm / torque_full_scale_Nm

        return np.concatenate([force_norm, torque_norm])

    def read_lr_force_normalized(self):
        force_l_N = self.read_force_N(self.sensor_l)
        force_r_N = self.read_force_N(self.sensor_r)

        if force_l_N is None:
            force_l_N = np.zeros(3, dtype=float)

        if force_r_N is None:
            force_r_N = np.zeros(3, dtype=float)

        force_l = force_l_N / self.force_full_scale
        force_r = force_r_N / self.force_full_scale

        return np.concatenate([force_l, force_r])

    def read_lr_wrench_normalized(self):
        force_l_N = self.read_force_N(self.sensor_l)
        force_r_N = self.read_force_N(self.sensor_r)

        if force_l_N is None:
            force_l_N = np.zeros(3, dtype=float)

        if force_r_N is None:
            force_r_N = np.zeros(3, dtype=float)

        wrench_l = self.force_to_wrench_normalized(
            force_l_N,
            self.sensor_pos_left,
            self.torque_full_scale_l,
        )

        wrench_r = self.force_to_wrench_normalized(
            force_r_N,
            self.sensor_pos_right,
            self.torque_full_scale_r,
        )

        return np.concatenate([wrench_l, wrench_r])

    def start_episode(self) -> None:
        """Clear the history and start buffering tactile snapshots."""

        with self._episode_lock:
            self._episode_buffer.clear()
            self._episode_start_monotonic = time.monotonic()
            self._last_buffered_sensor_sequences = (None, None)
            self._episode_samples_seen = 0
            self._episode_recording = True

    def stop_episode(self) -> dict[str, np.ndarray]:
        """Stop buffering and return a NumPy snapshot for the main thread to save."""

        with self._episode_lock:
            self._episode_recording = False
            samples = list(self._episode_buffer)
            episode_start = self._episode_start_monotonic
            dropped_samples = max(0, self._episode_samples_seen - len(samples))

        if dropped_samples:
            logger.warning("Dropped %d tactile samples because the episode buffer was full.", dropped_samples)

        timestamps = np.asarray(
            [sample["timestamp_monotonic_s"] for sample in samples],
            dtype=float,
        )
        if episode_start is None:
            relative_timestamps = np.empty((0,), dtype=float)
        else:
            relative_timestamps = timestamps - episode_start

        return {
            "time_s": relative_timestamps,
            "timestamp_monotonic_s": timestamps,
            "sensor_update_time_left_unix_s": self._array_from_samples(
                samples, "sensor_update_time_left_unix_s"
            ),
            "sensor_update_time_right_unix_s": self._array_from_samples(
                samples, "sensor_update_time_right_unix_s"
            ),
            "sensor_frame_sequence_left": self._array_from_samples(
                samples, "sensor_frame_sequence_left"
            ),
            "sensor_frame_sequence_right": self._array_from_samples(
                samples, "sensor_frame_sequence_right"
            ),
            "resultant_force_left_N": self._stack_from_samples(
                samples, "resultant_force_left_N", (3,)
            ),
            "resultant_force_right_N": self._stack_from_samples(
                samples, "resultant_force_right_N", (3,)
            ),
            "distributed_force_left_N": self._stack_from_samples(
                samples, "distributed_force_left_N", (9, 3)
            ),
            "distributed_force_right_N": self._stack_from_samples(
                samples, "distributed_force_right_N", (9, 3)
            ),
            "force_lr_normalized": self._stack_from_samples(
                samples, "force_lr_normalized", (6,)
            ),
            "wrench_lr_normalized": self._stack_from_samples(
                samples, "wrench_lr_normalized", (12,)
            ),
            "dropped_samples": np.asarray(dropped_samples, dtype=np.int64),
        }

    @staticmethod
    def _array_from_samples(samples: list[dict[str, Any]], key: str) -> np.ndarray:
        return np.asarray([sample[key] for sample in samples], dtype=float)

    @staticmethod
    def _stack_from_samples(
        samples: list[dict[str, Any]],
        key: str,
        empty_shape: tuple[int, ...],
    ) -> np.ndarray:
        if not samples:
            return np.empty((0, *empty_shape), dtype=float)
        return np.stack([sample[key] for sample in samples])

    def _episode_buffer_loop(self) -> None:
        while not self._episode_stop_event.wait(self._episode_sample_interval_s):
            with self._episode_lock:
                if not self._episode_recording:
                    continue

            try:
                latest_l = self.sensor_l.get_latest()
                latest_r = self.sensor_r.get_latest()
                sensor_sequences = (
                    latest_l["frame_sequence"],
                    latest_r["frame_sequence"],
                )

                with self._episode_lock:
                    if (
                        not self._episode_recording
                        or not self._both_sensors_have_new_frames(
                            sensor_sequences,
                            self._last_buffered_sensor_sequences,
                        )
                    ):
                        continue

                    self._episode_buffer.append(self._build_episode_sample(latest_l, latest_r))
                    self._last_buffered_sensor_sequences = sensor_sequences
                    self._episode_samples_seen += 1
            except Exception:
                logger.exception("Failed to buffer tactile sensor snapshot.")

    @staticmethod
    def _both_sensors_have_new_frames(
        sensor_sequences: tuple[int | None, int | None],
        previous_sequences: tuple[int | None, int | None],
    ) -> bool:
        return all(
            sequence is not None and sequence != previous
            for sequence, previous in zip(sensor_sequences, previous_sequences, strict=True)
        )

    def _build_episode_sample(
        self,
        latest_l: dict[str, Any],
        latest_r: dict[str, Any],
    ) -> dict[str, Any]:
        force_l_N = self._resultant_force_from_latest(latest_l)
        force_r_N = self._resultant_force_from_latest(latest_r)
        force_lr_normalized = np.concatenate(
            [force_l_N / self.force_full_scale, force_r_N / self.force_full_scale]
        )
        wrench_lr_normalized = np.concatenate(
            [
                self.force_to_wrench_normalized(
                    force_l_N,
                    self.sensor_pos_left,
                    self.torque_full_scale_l,
                ),
                self.force_to_wrench_normalized(
                    force_r_N,
                    self.sensor_pos_right,
                    self.torque_full_scale_r,
                ),
            ]
        )

        return {
            "timestamp_monotonic_s": time.monotonic(),
            "sensor_update_time_left_unix_s": self._timestamp_or_nan(latest_l["last_update_time"]),
            "sensor_update_time_right_unix_s": self._timestamp_or_nan(latest_r["last_update_time"]),
            "sensor_frame_sequence_left": self._timestamp_or_nan(latest_l["frame_sequence"]),
            "sensor_frame_sequence_right": self._timestamp_or_nan(latest_r["frame_sequence"]),
            "resultant_force_left_N": force_l_N,
            "resultant_force_right_N": force_r_N,
            "distributed_force_left_N": self._distributed_force_from_latest(latest_l),
            "distributed_force_right_N": self._distributed_force_from_latest(latest_r),
            "force_lr_normalized": force_lr_normalized,
            "wrench_lr_normalized": wrench_lr_normalized,
        }

    @staticmethod
    def _timestamp_or_nan(timestamp: float | None) -> float:
        return np.nan if timestamp is None else timestamp

    @staticmethod
    def _resultant_force_from_latest(latest: dict[str, Any]) -> np.ndarray:
        resultant = latest["resultant_force"]
        if resultant is None:
            return np.full((3,), np.nan, dtype=float)
        return np.asarray(resultant["force_N"], dtype=float)

    @staticmethod
    def _distributed_force_from_latest(latest: dict[str, Any]) -> np.ndarray:
        distributed = latest["distributed_force"]
        if distributed is None:
            return np.full((9, 3), np.nan, dtype=float)
        return np.asarray([point["force_N"] for point in distributed], dtype=float)

    def close(self) -> None:
        """Stop the episode buffer and release both serial sensors."""

        with self._episode_lock:
            self._episode_recording = False
        self._episode_stop_event.set()
        if self._episode_thread.is_alive():
            self._episode_thread.join(timeout=1.0)
        self.sensor_l.close()
        self.sensor_r.close()
