#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
pi05_runner.py
==============
PI0.5 (无触觉) 推理 Runner。

与 PI05TacRunner (触觉增强) 的区别:
  - 使用 LeRobot 内置 "pi05" 策略 (非 pi05_tac)
  - 使用 ActionSplitDataset (同 DP) 而非 TactileAugmentedDataset
  - 使用 predict_action_chunk() 代替 predict_action_and_stiffness_chunk()
  - 无触觉历史输入, 无刚度输出
  - 仅需 observation.state + observation.images (同 DP)
  - 保留语言指令 (PI0.5 使用 PaliGemma 语言条件)

与 DPRunner 的区别:
  - 有语言指令 (set_task / _build_batch 添加 task 字符串)
  - 使用 PI0.5 的复杂预处理器配置 (PaliGemma tokenizer)
  - 使用 make_policy 传入 rename_map
  - 无观测历史 (PI0.5 n_obs_steps=1, 不需要 deque)

用法:
    runner = PI05Runner(
        config_path="scripts/train/configs/pi05_baseline.yaml",
        pretrained_path="outputs/pi05_baseline/checkpoints/010000/pretrained_model",
    )
    runner.set_task("remove the stopper")
    actions = runner.infer(obs)  # obs 为无 batch 维度的观测字典
"""

from __future__ import annotations

import logging
import sys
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


class PI05Runner:
    """PI0.5 (无触觉) 推理 Runner。

    封装完整的推理流程:
      1. 加载训练配置 + 模型权重 + 预处理器/后处理器
      2. set_task() 设置语言指令
      3. infer(obs) 接受原始观测, 返回反归一化的 action chunk

    Args:
        config_path: YAML 配置文件路径 (pi05_baseline.yaml)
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
        if cfg.policy.type != "pi05":
            raise ValueError(f"仅支持 pi05, 得到 {cfg.policy.type}")

        if pretrained_path is not None:
            cfg.policy.pretrained_path = pretrained_path
        if device is not None:
            cfg.policy.device = device

        self.cfg = cfg
        self.device = torch.device(cfg.policy.device)
        self._task: str = ""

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
        self.chunk_size = cfg.policy.chunk_size
        self.state_dim = self._get_state_dim(dataset)
        self.state_indices = custom.state_indices         # None 或 list[int]
        self.rotation_indices = custom.rotation_indices   # None 或 list[int]
        self.camera_keys = list(dataset.meta.camera_keys)
        self.action_dim = 7  # 6 TCP + 1 gripper (旋转转换前的原始维度)

        # --- 3. 创建策略 ---
        from lerobot.policies import make_policy

        self.policy = make_policy(
            cfg=cfg.policy, ds_meta=dataset.meta, rename_map=cfg.rename_map
        )
        self.policy.eval()

        # --- 4. 创建预处理器 / 后处理器 ---
        self.preprocessor, self.postprocessor = self._make_processors(cfg, dataset)

        logger.info(
            "PI05Runner 初始化完成: device=%s, chunk_size=%d, "
            "state_dim=%d, rotation=%s, camera_keys=%s",
            self.device, self.chunk_size, self.state_dim,
            self.rotation_indices is not None, self.camera_keys,
        )

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def set_task(self, task: str) -> None:
        """设置语言指令。"""
        self._task = task

    def feed_observation(self, obs: dict[str, Any]) -> None:
        """向 runner 喂入观测 (PI0.5 n_obs_steps=1, 无需历史, no-op)。

        仅为与 AsyncInferenceLoop 兼容而存在。
        """
        pass

    @torch.no_grad()
    def infer(self, obs: dict[str, Any]) -> Tensor:
        """对单步观测运行推理。

        Args:
            obs: 观测字典 (无 batch 维度), 需包含:
                - "observation.images.<cam>": (C, H, W) float32 [0, 1]
                - "observation.state": (state_dim,) float32
                其他键 (如 tactile_history) 会被自动过滤掉。

        Returns:
            actions: (chunk_size, 7) float32 - 反归一化后的控制动作
        """
        # 1. 过滤到 PI0.5 所需的键, 构建 batch
        batch = self._build_batch(obs)

        # 2. 预处理 (归一化 / tokenize / 移至设备)
        batch = self.preprocessor(batch)

        # 3. 推理
        actions = self.policy.predict_action_chunk(batch)  # (1, chunk_size, 7)

        # 4. 后处理 (反归一化)
        actions = self._postprocess_actions(actions)

        # 5. 6D 旋转 -> 3D axis-angle (10 -> 7)
        if self.rotation_indices is not None:
            actions = self._collapse_rotation(actions)

        # 6. 去掉 batch 维度, 移至 CPU
        return actions[0].cpu()  # (chunk_size, 7)

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _filter_obs(self, obs: dict[str, Any]) -> dict[str, Tensor]:
        """过滤到 PI0.5 所需的观测键 (同 DP), 并按需切片 state + 6D 旋转转换。"""
        filtered: dict[str, Tensor] = {}
        for key, value in obs.items():
            if key == "observation.state":
                if self.state_indices is not None:
                    sliced = value[..., self.state_indices]
                    if self.rotation_indices is not None:
                        sliced = self._expand_rotation(sliced)  # 7 -> 10
                    filtered[key] = sliced
                else:
                    filtered[key] = value
            elif key.startswith("observation.images."):
                filtered[key] = value
        return filtered

    def _build_batch(self, obs: dict[str, Any]) -> dict[str, Any]:
        """将无 batch 维度的 obs 转为带 batch 维度的 batch 字典, 并添加语言指令。"""
        filtered = self._filter_obs(obs)
        batch: dict[str, Any] = {}

        for key, value in filtered.items():
            if isinstance(value, Tensor):
                batch[key] = value.unsqueeze(0).to(self.device)
            else:
                batch[key] = value

        batch["task"] = self._task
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

    @staticmethod
    def _make_processors(cfg: Any, dataset: Any) -> tuple[Any, Any]:
        """创建预处理器和后处理器 (PI0.5 复杂配置, 同 PI05TacRunner)。"""
        from lerobot.policies import make_pre_post_processors

        policy_cfg = cfg.policy
        pretrained_path = policy_cfg.pretrained_path
        kwargs: dict[str, Any] = {}
        post_kwargs: dict[str, Any] = {}

        if (pretrained_path and not cfg.resume) or not pretrained_path:
            kwargs["dataset_stats"] = dataset.meta.stats

        if pretrained_path is not None:
            kwargs["preprocessor_overrides"] = {
                "device_processor": {"device": cfg.policy.device},
                "tokenizer_processor": {
                    "tokenizer_name": str(Path(pretrained_path) / "paligemma-3b-pt-224"),
                },
                "normalizer_processor": {
                    "stats": dataset.meta.stats,
                    "features": {**policy_cfg.input_features, **policy_cfg.output_features},
                    "norm_map": policy_cfg.normalization_mapping,
                },
                "rename_observations_processor": {"rename_map": cfg.rename_map},
            }
            post_kwargs["postprocessor_overrides"] = {
                "unnormalizer_processor": {
                    "stats": dataset.meta.stats,
                    "features": policy_cfg.output_features,
                    "norm_map": policy_cfg.normalization_mapping,
                },
            }

        return make_pre_post_processors(
            policy_cfg=policy_cfg,
            pretrained_path=pretrained_path,
            **kwargs,
            **post_kwargs,
        )
