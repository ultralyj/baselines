#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
observation.py
==============
观测采集器 - 从 HardwareInterface 构建观测字典。

不直接管理硬件, 所有数据从 HardwareInterface 读取。

支持两种模式 (由 state_dim 控制):

1. 旧模式 (state_dim=32, 默认): DP / PI0.5 非触觉 / Wall-X / LingBot-VA
   - observation.state (32维): [joints(6), tcp(6), gripper(1), wrench(12), stiffness(6), loop(1)]
   - observation.tactile_history (100, 54): 全量 9×3×2
   - observation.tactile_low (30, 54): 同上
   - 刚度嵌入 state[25:31], 无单独 stiffness key

2. 新模式 (state_dim=10): PI0.5 触觉增强 (cross5_30D + 6D rotation)
   - observation.state (10维): [xyz(3), rot_6d(6), gripper(1)]
   - observation.tactile_history (100, 30): cross5 5×3×2
   - observation.tactile_low (30, 30): 同上
   - observation.target_stiffness (6,): 单独输入

用法:
    hw = HardwareInterface(hw_cfg)
    hw.connect()
    # 旧模式 (DP/PI05/WallX/LingBot)
    obs_collector = ObservationCollector(hardware=hw, initial_stiffness=comp_cfg.initial_stiffness)
    # 新模式 (PI0.5 触觉)
    obs_collector = ObservationCollector(hardware=hw, state_dim=10, initial_stiffness=comp_cfg.initial_stiffness)
    obs = obs_collector.get_observation()
    obs_collector.set_current_stiffness(stiffness)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

# 将 scripts/ 加入 sys.path 以导入 hardware 包和 rotation_utils
SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from rotation_utils import axis_angle_to_6d
from hardware.hardware import (
    N_GRIPPER,
    N_JOINTS,
    N_STIFFNESS,
    N_TCP,
    N_WRENCH,
    STATE_DIM,
)

logger = logging.getLogger(__name__)

# cross5 触觉点索引 (与训练配置一致)
CROSS5_POINT_INDICES = (1, 3, 4, 5, 7)


class ObservationCollector:
    """观测采集器 - 从 HardwareInterface 构建观测字典。

    不直接管理硬件, 所有数据从 HardwareInterface 读取。

    Args:
        hardware: HardwareInterface 对象 (已连接)。
        state_dim: 状态维度。32=旧模式 (DP/PI05/WallX/LingBot), 10=新模式 (PI0.5 触觉 6D rotation)。
        initial_stiffness: 初始刚度 (6,), 从 compliance config 获取。
    """

    def __init__(
        self,
        hardware: Any,
        state_dim: int = STATE_DIM,
        initial_stiffness: np.ndarray | list[float] | None = None,
    ):
        self.hw = hardware
        self.state_dim = state_dim

        self._current_stiffness = (
            np.asarray(initial_stiffness, dtype=float)
            if initial_stiffness is not None
            else np.zeros(N_STIFFNESS, dtype=float)
        )
        self._loop_count = 0

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def get_observation(self) -> dict[str, torch.Tensor]:
        """采集一次完整观测, 返回无 batch 维度的 torch.Tensor 字典。

        根据 state_dim 自动选择模式:
        - state_dim=10: 新模式 (10D state, 30D cross5 tactile, separate stiffness)
        - 其他: 旧模式 (32D state, 54D tactile, stiffness in state)
        """
        obs: dict[str, torch.Tensor] = {}

        # --- 相机图像 (两种模式共用) ---
        for cam_name in self.hw.camera_serials:
            color = self.hw.get_camera_frame(cam_name)  # (H, W, 3) uint8 RGB
            tensor = torch.from_numpy(color).permute(2, 0, 1).float() / 255.0  # (3, H, W)
            obs[f"observation.images.{cam_name}"] = tensor

        # --- 触觉历史 (两种模式共用读取, 选点不同) ---
        tactile_history, tactile_low = self.hw.get_tactile_history()  # (100, 54), (30, 54)

        if self.state_dim == 10:
            self._build_new_mode_obs(obs, tactile_history, tactile_low)
        else:
            self._build_legacy_mode_obs(obs, tactile_history, tactile_low)

        self._loop_count += 1

        return obs

    def set_current_stiffness(self, stiffness: np.ndarray | torch.Tensor) -> None:
        """更新当前刚度 (用于将模型输出的 stiffness 反馈到下一次观测)。

        Args:
            stiffness: (6,) 数组或张量。
        """
        if isinstance(stiffness, torch.Tensor):
            stiffness = stiffness.detach().cpu().numpy()
        self._current_stiffness = np.asarray(stiffness, dtype=float).reshape(-1)[:N_STIFFNESS].copy()

    # ------------------------------------------------------------------
    # 内部: 新模式 (PI0.5 触觉 6D rotation + cross5 30D)
    # ------------------------------------------------------------------

    def _build_new_mode_obs(
        self,
        obs: dict[str, torch.Tensor],
        tactile_history: np.ndarray,
        tactile_low: np.ndarray,
    ) -> None:
        """新模式: 10D state [xyz, rot_6d, gripper], 30D cross5 tactile, separate stiffness。"""

        # --- 10D 机器人状态 ---
        tcp_pose = self.hw.get_tcp_pose()  # (6,) [x, y, z, rx, ry, rz]
        gripper_pos = self.hw.get_gripper_position()  # float

        # rotvec(3) -> rotation_6d(6)
        rotvec = torch.from_numpy(np.asarray(tcp_pose[3:6], dtype=np.float32)).float()
        rot_6d = axis_angle_to_6d(rotvec).numpy()

        state = np.empty(10, dtype=np.float32)
        state[:3] = tcp_pose[:3]       # xyz
        state[3:9] = rot_6d            # rotation 6D
        state[9] = gripper_pos         # gripper
        obs["observation.state"] = torch.from_numpy(state)

        # --- 30D cross5 触觉 ---
        obs["observation.tactile_history"] = torch.from_numpy(
            self._select_cross5(tactile_history)  # (100, 30)
        )
        obs["observation.tactile_low"] = torch.from_numpy(
            self._select_cross5(tactile_low)  # (30, 30)
        )

        # --- 当前刚度 (单独输入) ---
        obs["observation.target_stiffness"] = torch.from_numpy(
            self._current_stiffness.astype(np.float32)
        )

    # ------------------------------------------------------------------
    # 内部: 旧模式 (DP / PI0.5 非触觉 / Wall-X / LingBot-VA)
    # ------------------------------------------------------------------

    def _build_legacy_mode_obs(
        self,
        obs: dict[str, torch.Tensor],
        tactile_history: np.ndarray,
        tactile_low: np.ndarray,
    ) -> None:
        """旧模式: 32D state [joints, tcp, gripper, wrench, stiffness, loop], 54D tactile。"""

        # --- 32D 机器人状态 ---
        joints = self.hw.get_joints()  # (6,)
        tcp_pose = self.hw.get_tcp_pose()  # (6,)
        gripper_pos = self.hw.get_gripper_position()  # float
        wrench = self.hw.get_cached_wrench()  # (12,)

        state = np.empty(self.state_dim, dtype=float)
        state[0:N_JOINTS] = joints
        state[N_JOINTS:N_JOINTS + N_TCP] = tcp_pose
        state[N_JOINTS + N_TCP] = gripper_pos
        state[N_JOINTS + N_TCP + N_GRIPPER:N_JOINTS + N_TCP + N_GRIPPER + N_WRENCH] = wrench
        state[N_JOINTS + N_TCP + N_GRIPPER + N_WRENCH:N_JOINTS + N_TCP + N_GRIPPER + N_WRENCH + N_STIFFNESS] = self._current_stiffness
        state[N_JOINTS + N_TCP + N_GRIPPER + N_WRENCH + N_STIFFNESS] = float(self._loop_count)

        obs["observation.state"] = torch.from_numpy(state.astype(np.float32))

        # --- 54D 全量触觉 ---
        obs["observation.tactile_history"] = torch.from_numpy(tactile_history)
        obs["observation.tactile_low"] = torch.from_numpy(tactile_low)

    # ------------------------------------------------------------------
    # 静态方法
    # ------------------------------------------------------------------

    @staticmethod
    def _select_cross5(data_54d: np.ndarray) -> np.ndarray:
        """从 54D 触觉数据选择十字五点, 输出 30D。

        54D = left(27) + right(27), 每侧 27D = 9 points × 3 axes。
        选择索引 [1,3,4,5,7] -> 每侧 15D, 拼接为 30D。
        训练端顺序: left[p1,p3,p4,p5,p7 的 xyz] + right[同上]。
        """
        arr = np.asarray(data_54d, dtype=np.float32)
        leading = arr.shape[:-1]

        # 拆分左右, reshape 为 (..., 9, 3)
        left = arr[..., :27].reshape(*leading, 9, 3)
        right = arr[..., 27:].reshape(*leading, 9, 3)

        # 选择 cross5 点
        left_sel = left[..., CROSS5_POINT_INDICES, :].reshape(*leading, 15)
        right_sel = right[..., CROSS5_POINT_INDICES, :].reshape(*leading, 15)

        # 拼接: left(15) + right(15) = 30
        return np.concatenate([left_sel, right_sel], axis=-1)
