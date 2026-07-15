#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
config_loader.py
================
YAML 配置加载模块。

将 YAML 配置文件转换为 LeRobot 的 TrainPipelineConfig 和自定义参数
CustomTrainParams, 实现配置与代码分离。

工作流程:
1. 读取 YAML 文件
2. 提取 "custom" 部分构建 CustomTrainParams
3. 将剩余部分写入临时 YAML 文件
4. 用 draccus.parse 解析为 TrainPipelineConfig (自动注册策略类型)
5. 调用 cfg.validate() 触发优化器/调度器自动创建
6. 返回 (TrainPipelineConfig, CustomTrainParams)
"""

from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


@dataclass
class CustomTrainParams:
    """自定义训练参数 (非 LeRobot 标准参数)。

    这些参数由本训练脚本使用, 不属于 LeRobot 的 TrainPipelineConfig。
    action_indices 和 action_names 仅用于 diffusion/act baseline;
    PI0.5 由 TactileAugmentedDataset 根据 policy 配置自动拆分, 不需要这两个参数。
    """

    # Action 拆分参数: 从原始 action 中选取的维度索引
    # PI0.5 不需要 (设为 None), diffusion/act 需要指定
    action_indices: list[int] | None = None

    # Action 拆分后各维度的名称 (用于 meta.features)
    # PI0.5 不需要 (设为 None), diffusion/act 需要指定
    action_names: list[str] | None = None

    # State 拆分参数: 从原始 observation.state 中选取的维度索引
    # None 表示不切片 (保持原始维度)
    # 用于相对位姿训练时, 让 state 前 N 维与 action 对齐
    state_indices: list[int] | None = None

    # State 拆分后各维度的名称 (仅 state_indices 非 None 时使用)
    state_names: list[str] | None = None

    # 6D 旋转转换: 7 维切片后, 旋转维度所在的索引列表 (如 [3,4,5])
    # None 表示不做 6D 旋转转换
    # 非 None 时将 3D axis-angle 旋转扩展为 6D 连续表示, 维度 7->10
    rotation_indices: list[int] | None = None

    # 离线验证参数
    offline_val_ratio: float = 0.1          # 验证集 episode 占比
    offline_val_num_batches: int = 50       # 每次验证计算的 batch 数
    offline_val_seed: int = 1000            # 验证集划分随机种子
    offline_val_freq: int = 2000            # 验证频率 (每 N 步验证一次)

    # VRAM 优化参数 (用于大模型在有限显存上训练)
    use_lora: bool = False                          # 启用 LoRA (Wall-X 内置支持)
    lora_r: int = 16                                # LoRA rank
    lora_alpha: int = 32                            # LoRA alpha
    lora_target_modules: list[str] | None = None    # LoRA 目标模块 (None = 默认 q_proj,v_proj)
    lora_dropout: float = 0.1                       # LoRA dropout
    use_8bit_optimizer: bool = False                # 启用 8-bit AdamW (需 bitsandbytes)
    gradient_checkpointing: bool = False            # 启用梯度检查点 (省激活值显存)

    # Loss 加权 (LingBot-VA 双流 loss: latent_loss + action_loss)
    # 默认 1:1; 动作对齐模式可设 latent_loss_weight=0.1, action_loss_weight=1.0
    latent_loss_weight: float = 1.0                 # 视频预测 loss 权重
    action_loss_weight: float = 1.0                 # 动作预测 loss 权重


def load_config(yaml_path: str | Path, skip_validation: bool = False) -> tuple[Any, CustomTrainParams]:
    """从 YAML 文件加载训练配置。

    Args:
        yaml_path: YAML 配置文件路径
        skip_validation: 跳过 validate() (推理时 output_dir 已存在可避免报错)

    Returns:
        (lerobot_config, custom_params) 元组:
        - lerobot_config: LeRobot TrainPipelineConfig 实例
        - custom_params: CustomTrainParams 实例

    Raises:
        FileNotFoundError: YAML 文件不存在
        ValueError: 配置内容无效
    """
    yaml_path = Path(yaml_path)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"配置文件不存在: {yaml_path}")

    # 1. 读取 YAML 文件
    logger.info("正在加载配置文件: %s", yaml_path)
    with open(yaml_path, "r", encoding="utf-8") as f:
        config_dict = yaml.safe_load(f)

    if not isinstance(config_dict, dict):
        raise ValueError(f"配置文件内容应为字典, 实际类型: {type(config_dict)}")

    # 2. 提取 custom 部分
    custom_dict = config_dict.pop("custom", {})
    custom_params = CustomTrainParams(**custom_dict)
    logger.info(
        "自定义参数: action_indices=%s, offline_val_ratio=%.2f, offline_val_freq=%d",
        custom_params.action_indices,
        custom_params.offline_val_ratio,
        custom_params.offline_val_freq,
    )

    # 3. 导入策略模块以注册配置类型 (diffusion, act, pi05_tac 等)
    # draccus 需要这些注册才能通过 policy.type 字段选择正确的配置类
    _ensure_policy_types_registered()

    # 4. 将剩余配置写入临时 YAML, 用 draccus 解析为 TrainPipelineConfig
    lerobot_config = _parse_train_pipeline_config(config_dict)

    # 5. 调用 validate() 触发优化器/调度器自动创建和参数校验
    if not skip_validation:
        lerobot_config.validate()
        logger.info(
            "TrainPipelineConfig 验证通过: policy=%s, steps=%d, batch_size=%d, output_dir=%s",
            lerobot_config.policy.type,
            lerobot_config.steps,
            lerobot_config.batch_size,
            lerobot_config.output_dir,
        )
    else:
        logger.info(
            "TrainPipelineConfig 已加载 (跳过验证): policy=%s, output_dir=%s",
            lerobot_config.policy.type,
            lerobot_config.output_dir,
        )

    return lerobot_config, custom_params


def _ensure_policy_types_registered() -> None:
    """导入策略模块以注册配置类型。

    LeRobot 的策略配置类通过 @PreTrainedConfig.register_subclass 装饰器注册,
    draccus 需要这些注册才能根据 policy.type 字段选择正确的类。
    导入 lerobot.policies 会触发所有标准策略 (diffusion, act 等) 的注册。
    导入 scripts.policy 会触发 PI0.5 触觉策略 (pi05_tac) 的注册。
    """
    import sys

    import lerobot.policies  # noqa: F401 - 导入即注册所有标准策略类型

    # 注册 PI0.5 触觉策略类型 (pi05_tac)
    scripts_dir = str(Path(__file__).parent.parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import policy  # noqa: F401 - 导入即注册 pi05_tac 策略类型

    logger.debug("已导入 lerobot.policies 和 scripts.policy, 策略类型已注册")


def _parse_train_pipeline_config(config_dict: dict[str, Any]) -> Any:
    """用 draccus 将配置字典解析为 TrainPipelineConfig。

    draccus.parse 需要文件路径而非字典, 因此将字典写入临时 YAML 文件。

    Args:
        config_dict: 不含 custom 键的配置字典

    Returns:
        TrainPipelineConfig 实例
    """
    import draccus
    from lerobot.configs.train import TrainPipelineConfig

    # 将配置字典写入临时 YAML 文件
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, encoding="utf-8"
    ) as tmp:
        yaml.dump(config_dict, tmp, default_flow_style=False, allow_unicode=True)
        tmp_path = tmp.name

    try:
        # 使用 draccus 解析 YAML 为 TrainPipelineConfig
        # args=[] 表示不从命令行读取额外参数
        config = draccus.parse(TrainPipelineConfig, config_path=tmp_path, args=[])
        logger.debug("draccus 解析完成")
        return config
    finally:
        # 清理临时文件
        os.unlink(tmp_path)
