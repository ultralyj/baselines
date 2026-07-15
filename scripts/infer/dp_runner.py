#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
dp_runner.py
============
Diffusion Policy (DP) 推理 Runner。

与 PI05TacRunner 的区别:
  - 无语言指令 (DP 无语言条件)
  - 无 stiffness 输出 (仅 7 维 action)
  - 无触觉历史 (DP 仅用 observation.state 中的 12 维 wrench)
  - 需要观测历史 (n_obs_steps=2, 维护 deque)
  - predict_action_chunk() 代替 predict_action_and_stiffness_chunk()

用法:
    runner = DPRunner(
        config_path="scripts/train/configs/diffusion_baseline.yaml",
        pretrained_path="outputs/diffusion_baseline_better/checkpoints/010000/pretrained_model",
    )
    actions = runner.infer(obs)  # obs 为无 batch 维度的观测字典
"""

from __future__ import annotations

import logging
import sys
import threading
from collections import deque
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

# 将 scripts/ 和 scripts/train/ 加入 sys.path
SCRIPTS_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = SCRIPTS_DIR / "train"
sys.path.insert(0, str(TRAIN_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

from config_loader import load_config

logger = logging.getLogger(__name__)

_ACTION = "action"


class DPRunner:
    """Diffusion Policy 推理 Runner。

    封装完整的推理流程:
      1. 加载训练配置 + 模型权重 + 预处理器/后处理器
      2. infer(obs) 接受原始观测, 返回反归一化的 action chunk

    Args:
        config_path: YAML 配置文件路径 (diffusion_baseline.yaml)
        pretrained_path: checkpoint 的 pretrained_model 目录
        device: 计算设备 (如 "cuda", "cpu")
    """

    def __init__(
        self,
        config_path: str,
        pretrained_path: str | None = None,
        device: str | None = None,
    ):
        from lerobot.utils.import_utils import register_third_party_plugins
        from lerobot.utils.utils import init_logging

        register_third_party_plugins()
        init_logging()

        # --- 1. 加载配置 ---
        cfg, custom = load_config(config_path, skip_validation=True)
        if cfg.policy.type != "diffusion":
            raise ValueError(f"仅支持 diffusion, 得到 {cfg.policy.type}")

        if pretrained_path is not None:
            cfg.policy.pretrained_path = pretrained_path
        if device is not None:
            cfg.policy.device = device

        self.cfg = cfg
        self.device = torch.device(cfg.policy.device)

        # --- 2. 创建数据集 (仅用于 meta/stats) ---
        from action_split_dataset import make_action_split_dataset

        dataset = make_action_split_dataset(
            cfg,
            custom.action_indices,
            custom.action_names,
            state_indices=custom.state_indices,
            state_names=custom.state_names,
            rotation_indices=custom.rotation_indices,
        )
        self.dataset = dataset

        # 缓存维度信息
        self.n_obs_steps = cfg.policy.n_obs_steps        # 2
        self.n_action_steps = cfg.policy.n_action_steps  # 32
        self.chunk_size = self.n_action_steps            # 别名, 与 PI05TacRunner 一致
        self.state_dim = self._get_state_dim(dataset)
        self.state_indices = custom.state_indices         # None 或 list[int]
        self.rotation_indices = custom.rotation_indices   # None 或 list[int]
        self.camera_keys = list(dataset.meta.camera_keys)
        self.action_dim = 7  # 6 TCP + 1 gripper (旋转转换前的原始维度)

        # --- 3. 创建策略 ---
        from lerobot.policies import make_policy

        self.policy = make_policy(cfg=cfg.policy, ds_meta=dataset.meta)
        self.policy.eval()

        # --- 4. 创建预处理器 / 后处理器 ---
        from lerobot.policies import make_pre_post_processors

        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=cfg.policy,
            pretrained_path=cfg.policy.pretrained_path,
            dataset_stats=dataset.meta.stats,
        )

        # --- 5. 观测历史 ---
        self._obs_history: deque[dict[str, Tensor]] = deque(maxlen=self.n_obs_steps)
        self._obs_lock = threading.Lock()  # 保护 _obs_history 的线程安全访问

        logger.info(
            "DPRunner 初始化完成: device=%s, n_obs_steps=%d, "
            "n_action_steps=%d, state_dim=%d, rotation=%s, camera_keys=%s",
            self.device, self.n_obs_steps, self.n_action_steps,
            self.state_dim, self.rotation_indices is not None, self.camera_keys,
        )

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """清空观测历史 (每个 episode 开始时调用)。"""
        with self._obs_lock:
            self._obs_history.clear()

    def feed_observation(self, obs: dict[str, Any]) -> None:
        """向观测历史添加一帧 (用于异步推理时主线程持续喂入 obs)。

        在同步模式下不需要调用此方法 (infer() 内部会自动添加)。
        在异步模式下, 主线程每步调用此方法, 确保 DP 的 n_obs_steps=2
        历史中有连续的观测帧。
        """
        dp_obs = self._filter_obs(obs)
        with self._obs_lock:
            self._obs_history.append(dp_obs)

    @torch.no_grad()
    def infer(self, obs: dict[str, Any]) -> Tensor:
        """对单步观测运行推理。

        Args:
            obs: 观测字典 (无 batch 维度), 需包含:
                - "observation.images.<cam>": (C, H, W) float32 [0, 1]
                - "observation.state": (state_dim,) float32
                其他键 (如 tactile_history) 会被自动过滤掉。

        Returns:
            actions: (n_action_steps, 7) float32 - 反归一化后的控制动作
        """
        # 1. 过滤到 DP 所需的键, 加入历史 (线程安全)
        dp_obs = self._filter_obs(obs)
        with self._obs_lock:
            self._obs_history.append(dp_obs)

            # 不足 n_obs_steps 时用第一帧填充
            while len(self._obs_history) < self.n_obs_steps:
                self._obs_history.appendleft(dp_obs)

            # 取快照 (后续 GPU 推理不需要持锁)
            history = list(self._obs_history)

        # 2. 构建 batch: (1, n_obs_steps, ...)
        batch = self._build_batch(dp_obs, history)

        # 3. 预处理 (归一化 / 移至设备)
        batch = self.preprocessor(batch)

        # 4. 推理
        actions = self.policy.predict_action_chunk(batch)  # (1, n_action_steps, 7)

        # 5. 后处理 (反归一化)
        actions = self._postprocess_actions(actions)

        # 6. 6D 旋转 -> 3D axis-angle (10 -> 7)
        if self.rotation_indices is not None:
            actions = self._collapse_rotation(actions)

        # 7. 去掉 batch 维度, 移至 CPU
        return actions[0].cpu()  # (n_action_steps, 7)

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _filter_obs(self, obs: dict[str, Any]) -> dict[str, Tensor]:
        """过滤到 DP 所需的观测键, 并按需切片 state + 6D 旋转转换。"""
        dp_obs: dict[str, Tensor] = {}
        for key, value in obs.items():
            if key == "observation.state":
                if self.state_indices is not None:
                    sliced = value[..., self.state_indices]
                    if self.rotation_indices is not None:
                        sliced = self._expand_rotation(sliced)  # 7 -> 10
                    dp_obs[key] = sliced
                else:
                    dp_obs[key] = value
            elif key.startswith("observation.images."):
                dp_obs[key] = value
        return dp_obs

    def _build_batch(self, dp_obs: dict[str, Tensor], history: list[dict[str, Tensor]] | None = None) -> dict[str, Any]:
        """将 n_obs_steps 帧观测堆叠为带 batch 维度的 batch 字典。

        输出形状:
            observation.state:   (1, n_obs_steps, state_dim)
            observation.images.*: (1, n_obs_steps, C, H, W)

        Args:
            dp_obs: 当前观测 (用于确定哪些 key 需要 stack)
            history: 观测历史列表 (已含当前帧)。None 时从 _obs_history 读取。
        """
        batch: dict[str, Any] = {}
        if history is None:
            history = list(self._obs_history)

        for key in dp_obs:
            frames = [h[key] for h in history]  # list of (...)
            stacked = torch.stack(frames, dim=0)  # (n_obs_steps, ...)
            batch[key] = stacked.unsqueeze(0)    # (1, n_obs_steps, ...)

        return batch

    def _postprocess_actions(self, actions: Tensor) -> Tensor:
        """通过 postprocessor 反归一化动作。"""
        try:
            result = self.postprocessor(actions)
            if isinstance(result, dict):
                result = result.get(_ACTION, actions)
            return result
        except Exception as exc:
            logger.warning("反归一化失败, 返回归一化动作: %s", exc)
            return actions

    def _expand_rotation(self, tensor: Tensor) -> Tensor:
        """7D -> 10D: 3D axis-angle 旋转扩展为 6D 连续表示。

        输入: (..., 7) = [pos(3), rot_3d(3), gripper(1)]
        输出: (..., 10) = [pos(3), rot_6d(6), gripper(1)]
        """
        from rotation_utils import axis_angle_to_6d

        rot_start = min(self.rotation_indices)  # 3
        rot_end = max(self.rotation_indices) + 1  # 6
        before_idx = list(range(rot_start))
        after_idx = list(range(rot_end, 7))

        rot_3d = tensor[..., self.rotation_indices]  # (..., 3)
        rot_6d = axis_angle_to_6d(rot_3d)            # (..., 6)
        return torch.cat([
            tensor[..., before_idx],
            rot_6d,
            tensor[..., after_idx],
        ], dim=-1)

    def _collapse_rotation(self, tensor: Tensor) -> Tensor:
        """10D -> 7D: 6D 连续表示收缩为 3D axis-angle。

        输入: (..., 10) = [pos(3), rot_6d(6), gripper(1)]
        输出: (..., 7) = [pos(3), rot_3d(3), gripper(1)]
        """
        from rotation_utils import rotation_6d_to_axis_angle

        rot_start = min(self.rotation_indices)  # 3
        rot_6d = tensor[..., rot_start:rot_start + 6]  # (..., 6)
        rot_3d = rotation_6d_to_axis_angle(rot_6d)     # (..., 3)

        before = tensor[..., :rot_start]               # (..., 3)
        after = tensor[..., rot_start + 6:]             # (..., 1)
        return torch.cat([before, rot_3d, after], dim=-1)

    @staticmethod
    def _get_state_dim(dataset: Any) -> int:
        state_feature = dataset.meta.info.features.get("observation.state")
        if state_feature is not None:
            shape = state_feature.get("shape", [32])
            return shape[0] if isinstance(shape, (list, tuple)) else 32
        return 32
