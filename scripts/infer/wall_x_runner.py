#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
wall_x_runner.py
================
Wall-X 推理 Runner。

Wall-X 基于 Qwen2.5-VL, 使用 flow matching 预测动作。
与 PI05Runner 的区别:
  - 使用 LeRobot 内置 "wall_x" 策略 (非 pi05)
  - 简单预处理器 (无 PaliGemma tokenizer)
  - MEAN_STD 归一化 (非 QUANTILES)
  - predict_action_chunk 无流式状态 (无需 reset)
  - n_obs_steps=1, 无观测历史

用法:
    runner = WallXRunner(
        config_path="scripts/train/configs/wall_x_baseline.yaml",
        pretrained_path="outputs/wall_x_baseline/checkpoints/010000/pretrained_model",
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


class WallXRunner:
    """Wall-X 推理 Runner。

    封装完整的推理流程:
      1. 加载训练配置 + 模型权重 + 预处理器/后处理器
      2. set_task() 设置语言指令
      3. infer(obs) 接受原始观测, 返回反归一化的 action chunk

    Args:
        config_path: YAML 配置文件路径 (wall_x_baseline.yaml)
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
        if cfg.policy.type != "wall_x":
            raise ValueError(f"仅支持 wall_x, 得到 {cfg.policy.type}")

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
        self.state_indices = custom.state_indices
        self.rotation_indices = custom.rotation_indices
        self.camera_keys = list(dataset.meta.camera_keys)

        # --- 3. 创建策略 ---
        # LoRA 训练的 checkpoint 包含 PEFT 包装的权重,
        # 需要先应用 LoRA 再加载 checkpoint, 否则 state_dict 键不匹配
        from lerobot.policies import make_policy

        checkpoint_path = cfg.policy.pretrained_path
        if custom.use_lora and checkpoint_path is not None:
            from peft import LoraConfig, get_peft_model
            from safetensors.torch import load_file

            target_modules = custom.lora_target_modules or ["q_proj", "v_proj"]
            lora_config = LoraConfig(
                r=custom.lora_r,
                lora_alpha=custom.lora_alpha,
                target_modules=target_modules,
                lora_dropout=custom.lora_dropout,
                bias="none",
                task_type=None,
            )

            # 检测 checkpoint 是否为 LoRA 训练产物 (含 PEFT 键)
            state_dict = load_file(str(Path(checkpoint_path) / "model.safetensors"))
            has_peft_keys = any("base_model" in k for k in state_dict)

            if has_peft_keys:
                # LoRA 训练 checkpoint: 先加载预训练模型 (含 embed_tokens 等),
                # 应用 LoRA, 再加载 checkpoint 权重 (strict=False, 因 checkpoint
                # 不含被冻结的 embed_tokens/lm_head 等, 这些保留预训练值)
                cfg.policy.pretrained_path = None
                self.policy = make_policy(
                    cfg=cfg.policy, ds_meta=dataset.meta, rename_map=cfg.rename_map
                )
                self.policy.model.model = get_peft_model(
                    self.policy.model.model, lora_config
                )
                self.policy.load_state_dict(state_dict, strict=False)
                cfg.policy.pretrained_path = checkpoint_path
            else:
                # 非 LoRA checkpoint (预训练模型或普通训练产物):
                # make_policy 直接加载, 然后应用 LoRA (adapter 随机初始化)
                self.policy = make_policy(
                    cfg=cfg.policy, ds_meta=dataset.meta, rename_map=cfg.rename_map
                )
                self.policy.model.model = get_peft_model(
                    self.policy.model.model, lora_config
                )
        else:
            self.policy = make_policy(
                cfg=cfg.policy, ds_meta=dataset.meta, rename_map=cfg.rename_map
            )
        self.policy.eval()

        # --- 4. 创建预处理器 / 后处理器 ---
        self.preprocessor, self.postprocessor = self._make_processors(cfg, dataset)

        logger.info(
            "WallXRunner 初始化完成: device=%s, chunk_size=%d, "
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
        """向 runner 喂入观测 (Wall-X n_obs_steps=1, 无需历史, no-op)。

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

        Returns:
            actions: (chunk_size, 7) float32 - 反归一化后的控制动作
        """
        # 1. 过滤到 Wall-X 所需的键, 构建 batch
        batch = self._build_batch(obs)

        # 2. 预处理 (归一化 / 移至设备)
        batch = self.preprocessor(batch)

        # 3. 推理
        actions = self.policy.predict_action_chunk(batch)  # (1, chunk_size, action_dim)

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
        """过滤到 Wall-X 所需的观测键, 并按需切片 state + 6D 旋转转换。"""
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
        """7D -> 10D: 3D axis-angle 旋转扩展为 6D 连续表示。"""
        from rotation_utils import axis_angle_to_6d

        rot_start = min(self.rotation_indices)
        rot_end = max(self.rotation_indices) + 1
        before_idx = list(range(rot_start))
        after_idx = list(range(rot_end, 7))

        rot_3d = tensor[..., self.rotation_indices]
        rot_6d = axis_angle_to_6d(rot_3d)
        return torch.cat([
            tensor[..., before_idx],
            rot_6d,
            tensor[..., after_idx],
        ], dim=-1)

    def _collapse_rotation(self, tensor: Tensor) -> Tensor:
        """10D -> 7D: 6D 连续表示收缩为 3D axis-angle。"""
        from rotation_utils import rotation_6d_to_axis_angle

        rot_start = min(self.rotation_indices)
        rot_6d = tensor[..., rot_start:rot_start + 6]
        rot_3d = rotation_6d_to_axis_angle(rot_6d)

        before = tensor[..., :rot_start]
        after = tensor[..., rot_start + 6:]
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
        """创建预处理器和后处理器 (Wall-X 使用简单路径)。"""
        from lerobot.policies import make_pre_post_processors

        return make_pre_post_processors(
            policy_cfg=cfg.policy,
            pretrained_path=cfg.policy.pretrained_path,
            dataset_stats=dataset.meta.stats,
        )
