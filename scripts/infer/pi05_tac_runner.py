#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
pi05_tac_runner.py
==================
PI0.5 触觉增强策略推理 Runner。

将配置加载、模型创建、预处理、推理、后处理全部封装在此类中,
使主脚本只需调用 set_task() + infer() 即可完成推理。

新模型接口 (cross5_30D + 6D rotation):
  - State:  10D [xyz(3), rot_6d(6), gripper(1)]
  - Action: 10D [xyz(3), rot_6d(6), gripper(1)]  -> 折叠为 7D 执行
  - Tactile: 30D cross5 (5 points × 3 axes × 2 sensors, indices [1,3,4,5,7])

用法:
    runner = PI05TacRunner(pretrained_path="outputs/pretrained_model")
    runner.set_task("remove the stopper")
    actions, stiffness = runner.infer(obs)  # obs 为无 batch 维度的观测字典
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor

# 将 scripts/ 和 scripts/train/ 加入 sys.path
SCRIPTS_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = SCRIPTS_DIR / "train"
sys.path.insert(0, str(TRAIN_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

from rotation_utils import rotation_6d_to_axis_angle

logger = logging.getLogger(__name__)

# LeRobot 常量
_ACTION = "action"


class PI05TacRunner:
    """PI0.5 触觉增强策略推理 Runner。

    封装完整的推理流程:
      1. 从 checkpoint 加载配置 + 模型权重 + 预处理器/后处理器
      2. set_task() 设置语言指令
      3. infer(obs) 接受原始观测, 返回反归一化的 action(7D) / stiffness(6D)

    Args:
        config_path: YAML 配置文件路径 (保留兼容, 新模型不使用)
        pretrained_path: checkpoint 的 pretrained_model 目录路径
        device: 计算设备 (如 "cuda", "cpu")
    """

    def __init__(
        self,
        config_path: str | None = None,
        pretrained_path: str | None = None,
        device: str | None = None,
    ):
        from lerobot.utils.import_utils import register_third_party_plugins
        from lerobot.utils.utils import init_logging

        register_third_party_plugins()
        init_logging()

        if pretrained_path is None:
            raise ValueError(
                "pretrained_path is required. "
                "Pass the checkpoint's pretrained_model directory path."
            )

        # --- 1. 从 checkpoint 加载配置 ---
        # 导入 PI05TacConfig 会自动注册 "pi05_tac" 子类到 PreTrainedConfig
        from policy.pi05_tac_config import PI05TacConfig  # noqa: F401 - ensures registration
        from lerobot.configs import PreTrainedConfig

        # 使用 PreTrainedConfig.from_pretrained (ChoiceRegistry 处理 type 字段)
        policy_cfg = PreTrainedConfig.from_pretrained(pretrained_path)
        # 覆盖 pretrained_path 指向 checkpoint (用于 PaliGemma 加载 + 权重加载)
        policy_cfg.pretrained_path = pretrained_path
        if device is not None:
            policy_cfg.device = device

        self.cfg = policy_cfg
        self.device = torch.device(policy_cfg.device)
        self._task: str = ""

        # --- 2. 缓存维度信息 ---
        # input_features 值为 PolicyFeature dataclass (含 .type / .shape 属性, 非字典)
        state_feat = policy_cfg.input_features["observation.state"]
        state_shape = state_feat.shape
        self.state_dim = state_shape[0] if isinstance(state_shape, (list, tuple)) else 10
        self.tactile_input_dim = policy_cfg.tactile_input_dim  # 30
        self.history_len = policy_cfg.history_len  # 100
        low_feat = policy_cfg.input_features.get("observation.tactile_low")
        low_shape = getattr(low_feat, "shape", (30, 30))
        self.low_history_steps = low_shape[0] if isinstance(low_shape, (list, tuple)) else 30
        self.camera_keys = [
            k for k, f in policy_cfg.input_features.items()
            if f.type == "VISUAL"
        ]
        self.chunk_size = policy_cfg.chunk_size  # 50

        # --- 3. 构建 ds_meta (从 config features, 无需数据集) ---
        ds_meta = self._build_ds_meta(policy_cfg)

        # --- 4. 创建策略 ---
        from lerobot.policies import make_policy
        self.policy = make_policy(cfg=policy_cfg, ds_meta=ds_meta)
        self.policy.eval()

        # --- 5. 创建预处理器 / 后处理器 (从 checkpoint 加载 stats) ---
        self.preprocessor, self.postprocessor = self._make_processors(policy_cfg, pretrained_path)

        # --- 6. 缓存 stiffness 反归一化统计量 ---
        self._stiffness_stats = self._extract_stiffness_stats_from_checkpoint(pretrained_path)

        logger.info(
            "PI05TacRunner 初始化完成: device=%s, chunk_size=%d, "
            "state_dim=%d, tactile_dim=%d, history=%d, low_history=%d",
            self.device, self.chunk_size, self.state_dim,
            self.tactile_input_dim, self.history_len, self.low_history_steps,
        )

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def set_task(self, task: str) -> None:
        """设置语言指令。"""
        self._task = task

    def feed_observation(self, obs: dict[str, Any]) -> None:
        """向 runner 喂入观测 (PI0.5 触觉 n_obs_steps=1, 无需历史, no-op)。

        仅为与 AsyncInferenceLoop 兼容而存在。
        """
        pass

    @torch.no_grad()
    def infer(self, obs: dict[str, Any]) -> tuple[Tensor, Tensor]:
        """对单步观测运行推理。

        Args:
            obs: 观测字典 (无 batch 维度), 需包含:
                - "observation.images.<cam>": (C, H, W) float32 [0, 1]
                - "observation.state": (10,) float32 [xyz, rot_6d, gripper]
                - "observation.tactile_history": (100, 30) float32
                - "observation.tactile_low": (30, 30) float32
                - "observation.target_stiffness": (6,) float32

        Returns:
            actions: (chunk_size, 7) float32 - 反归一化后的控制动作 [xyz, rotvec, gripper]
            stiffness: (chunk_size, 6) float32 - 归一化的目标刚度
        """
        # 1. 构建带 batch 维度的 batch
        batch = self._build_batch(obs)

        # 2. 预处理 (归一化 / tokenize / 移至设备)
        batch = self.preprocessor(batch)

        # 3. 推理
        actions, stiffness = self.policy.predict_action_and_stiffness_chunk(batch)

        # 4. 后处理 (反归一化)
        actions = self._postprocess_actions(actions)       # 10D unnormalize
        stiffness = self._postprocess_stiffness(stiffness)  # 6D unnormalize

        # 5. 折叠 10D -> 7D (rotation_6d -> axis-angle)
        actions = self._collapse_rotation(actions)

        # 6. 去掉 batch 维度, 移至 CPU
        actions = actions[0].cpu()
        stiffness = stiffness[0].cpu()

        return actions, stiffness

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _build_batch(self, obs: dict[str, Any]) -> dict[str, Any]:
        """将无 batch 维度的 obs 转为带 batch 维度的 batch 字典。"""
        batch: dict[str, Any] = {}

        for key, value in obs.items():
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

    def _postprocess_stiffness(self, stiffness: Tensor) -> Tensor:
        """反归一化 stiffness (QUANTILES: q01->-1, q99->+1)。

        postprocessor 只处理 ACTION 特征, 而 stiffness 是 STATE 特征
        (key="observation.target_stiffness"), 需要手动反归一化。
        """
        stats = self._stiffness_stats
        if stats is None:
            return stiffness

        q01 = torch.as_tensor(stats["q01"], device=stiffness.device, dtype=stiffness.dtype)
        q99 = torch.as_tensor(stats["q99"], device=stiffness.device, dtype=stiffness.dtype)
        denom = q99 - q01
        # 与 LeRobot UnnormalizerProcessorStep 一致: (x + 1) * denom / 2 + q01
        return (stiffness + 1.0) * denom / 2.0 + q01

    # ------------------------------------------------------------------
    # 静态辅助方法
    # ------------------------------------------------------------------

    @staticmethod
    def _build_ds_meta(policy_cfg: Any) -> SimpleNamespace:
        """从 policy config 的 features 构建最小 ds_meta (无需数据集)。

        make_policy -> dataset_to_policy_features 期望数据集格式的 plain dict
        (含 "shape"/"dtype"/"names" 键), 而非 PolicyFeature dataclass。
        这里将 PolicyFeature 对象转回数据集格式。
        """
        pf_map = {**policy_cfg.input_features, **policy_cfg.output_features}
        features: dict[str, dict] = {}
        camera_keys: set[str] = set()
        for key, pf in pf_map.items():
            if pf.type == "VISUAL":
                # PolicyFeature 存 (C, H, W); 数据集存 (H, W, C)
                c, h, w = pf.shape
                features[key] = {
                    "dtype": "image",
                    "shape": (h, w, c),
                    "names": ["height", "width", "channel"],
                }
                camera_keys.add(key)
            else:
                features[key] = {
                    "dtype": "float32",
                    "shape": tuple(pf.shape),
                }
        return SimpleNamespace(
            features=features,
            info=SimpleNamespace(features=features),
            stats={},
            camera_keys=camera_keys,
        )

    @staticmethod
    def _make_processors(policy_cfg: Any, pretrained_path: str) -> tuple[Any, Any]:
        """从 checkpoint 创建预处理器/后处理器。

        stats 从 checkpoint 的 safetensors 文件加载, 无需 dataset_stats。
        """
        from lerobot.policies import make_pre_post_processors

        kwargs: dict[str, Any] = {}
        if pretrained_path is not None:
            kwargs["preprocessor_overrides"] = {
                "device_processor": {"device": policy_cfg.device},
                "tokenizer_processor": {
                    "tokenizer_name": str(Path(pretrained_path) / "paligemma-3b-pt-224"),
                },
                # 不覆盖 normalizer_processor - 使用 checkpoint 保存的 stats
            }

        return make_pre_post_processors(
            policy_cfg=policy_cfg,
            pretrained_path=pretrained_path,
            **kwargs,
        )

    @staticmethod
    def _extract_stiffness_stats_from_checkpoint(pretrained_path: str) -> dict[str, Tensor] | None:
        """从 checkpoint 的 preprocessor safetensors 加载 stiffness 的 q01/q99 统计量。"""
        from safetensors.torch import load_file

        stats_path = Path(pretrained_path) / "policy_preprocessor_step_2_normalizer_processor.safetensors"
        if not stats_path.exists():
            logger.warning("Preprocessor stats file not found: %s", stats_path)
            return None

        tensors = load_file(str(stats_path))

        # 尝试多种可能的 key 格式
        stiffness_key = "observation.target_stiffness"
        q01 = tensors.get(f"{stiffness_key}.q01")
        q99 = tensors.get(f"{stiffness_key}.q99")

        if q01 is None or q99 is None:
            # 回退: 遍历所有 key 查找 stiffness 相关的
            logger.debug("Available stat keys: %s", list(tensors.keys()))
            for name, val in tensors.items():
                if stiffness_key in name and name.endswith(".q01"):
                    q01 = val
                if stiffness_key in name and name.endswith(".q99"):
                    q99 = val

        if q01 is None or q99 is None:
            logger.warning(
                "Stiffness q01/q99 not found in %s, skipping unnormalization",
                stats_path.name,
            )
            return None

        logger.info("Stiffness stats loaded: q01=%s, q99=%s", q01.tolist(), q99.tolist())
        return {"q01": q01, "q99": q99}

    @staticmethod
    def _collapse_rotation(actions: Tensor) -> Tensor:
        """将 10D action [xyz, rot_6d, gripper] 折叠为 7D [xyz, rotvec, gripper]。

        在 postprocessor 反归一化之后调用, 输入为真实量纲的 10D action。
        """
        rot_6d = actions[..., 3:9]  # (..., 6)
        rotvec = rotation_6d_to_axis_angle(rot_6d)  # (..., 3)
        return torch.cat([actions[..., :3], rotvec, actions[..., 9:]], dim=-1)  # (..., 7)
