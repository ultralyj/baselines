#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
scripts.policy
==============
PI0.5 触觉策略模型包。

包含以下模块:
- past_tactile_encoder: 多尺度 GRU + FiLM 融合的过去触觉编码器
- modeling_pi05_tac: PI0.5 触觉策略模型 (PI05TacPytorch + PI05TacPolicy)
- pi05_tac_config: PI05TacConfig 配置类 (注册 policy.type='pi05_tac')
- tactile_dataset: TactileAugmentedDataset 触觉增强数据集

导入此包即注册 'pi05_tac' 策略类型, 可通过 --policy.type=pi05_tac 使用。
"""

from .pi05_tac_config import PI05TacConfig, PI05TacPolicy
from .tactile_dataset import TactileAugmentedDataset, make_dataset_tac

__all__ = [
    "PI05TacConfig",
    "PI05TacPolicy",
    "TactileAugmentedDataset",
    "make_dataset_tac",
]
