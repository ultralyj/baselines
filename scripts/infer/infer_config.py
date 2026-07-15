#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
infer_config.py
================
推理配置加载器 - 从 YAML 文件加载硬件/柔顺/推理参数为 dataclass。

三份配置文件:
  config/hardware.yaml   -> HardwareConfig (定义在 hardware 包)
  config/compliance.yaml -> ComplianceConfig (定义在 vic.compliance_loop)
  config/inference.yaml  -> InferenceConfig (定义在本文件)

用法:
    hw_cfg, comp_cfg, inf_cfg = load_all_configs()
    hw = HardwareInterface(hw_cfg)
    loop = ComplianceLoop(hw, comp_cfg)
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TypeVar

import yaml

# 将 scripts/ 加入 sys.path 以导入 hardware 和 vic 包
SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from hardware import HardwareConfig
from vic.compliance_loop import ComplianceConfig

T = TypeVar("T")

CONFIG_DIR = Path(__file__).resolve().parent / "config"


# =============================================================================
# 数据类
# =============================================================================

@dataclass
class InferenceConfig:
    """推理配置。"""
    config_path: str
    pretrained_path: str
    device: str | None
    task: str
    max_episodes: int
    max_steps: int
    action_steps: int | None
    action_fps: float
    use_real_hardware: bool
    async_inference: bool = False


# =============================================================================
# 加载函数
# =============================================================================

def load_config(yaml_path: str | Path, config_cls: type[T]) -> T:
    """从 YAML 文件加载配置到 dataclass。

    Args:
        yaml_path: YAML 文件路径。
        config_cls: dataclass 类型。

    Returns:
        dataclass 实例。
    """
    yaml_path = Path(yaml_path)
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    field_names = {f.name for f in fields(config_cls)}
    filtered = {k: v for k, v in data.items() if k in field_names}
    return config_cls(**filtered)


def load_hardware_config(yaml_path: str | Path | None = None) -> HardwareConfig:
    """加载硬件配置。"""
    if yaml_path is None:
        yaml_path = CONFIG_DIR / "hardware.yaml"
    return load_config(yaml_path, HardwareConfig)


def load_compliance_config(yaml_path: str | Path | None = None) -> ComplianceConfig:
    """加载柔顺控制配置。"""
    if yaml_path is None:
        yaml_path = CONFIG_DIR / "compliance.yaml"
    return load_config(yaml_path, ComplianceConfig)


def load_inference_config(yaml_path: str | Path | None = None) -> InferenceConfig:
    """加载推理配置。"""
    if yaml_path is None:
        yaml_path = CONFIG_DIR / "inference.yaml"
    return load_config(yaml_path, InferenceConfig)


def load_all_configs(
    config_dir: str | Path | None = None,
    inference_filename: str = "inference.yaml",
) -> tuple[HardwareConfig, ComplianceConfig, InferenceConfig]:
    """加载全部三份配置。

    Args:
        config_dir: 配置目录路径。None 时使用默认 config/ 目录。
        inference_filename: 推理配置文件名 (默认 "inference.yaml",
            DP 用 "inference_dp.yaml")。

    Returns:
        (HardwareConfig, ComplianceConfig, InferenceConfig)
    """
    if config_dir is None:
        config_dir = CONFIG_DIR
    config_dir = Path(config_dir)

    hw_cfg = load_hardware_config(config_dir / "hardware.yaml")
    comp_cfg = load_compliance_config(config_dir / "compliance.yaml")
    inf_cfg = load_inference_config(config_dir / inference_filename)

    return hw_cfg, comp_cfg, inf_cfg
