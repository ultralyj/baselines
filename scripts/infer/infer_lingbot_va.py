#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
infer_lingbot_va.py
===================
LingBot-VA 推理脚本。

与 infer_pi05.py / infer_wall_x.py 的区别:
  - 使用 LingBotVARunner (lingbot_va 策略, Wan2.2 VAE)
  - 流式 KV cache: 每步推理返回单个 action (非 chunk)
  - 每 episode 开始时调用 model.reset() 重置 KV cache
  - 不支持异步推理 (流式架构不兼容 chunk-based async loop)
  - chunk_size=16 (Wall-X 为 32, PI0.5 为 50)

用法:
  # dummy 模式
  python scripts/infer/infer_lingbot_va.py

  # 真实硬件模式
  python scripts/infer/infer_lingbot_va.py --real

  # 指定配置目录
  python scripts/infer/infer_lingbot_va.py --config-dir scripts/infer/config
"""

from __future__ import annotations

import argparse
import time

import torch

from lingbot_va_runner import LingBotVARunner
from infer_config import load_all_configs
from hardware import HardwareInterface
from hardware.hardware import STATE_DIM
from vic import ComplianceLoop
from observation import ObservationCollector


# =============================================================================
# Dummy 观测 (无硬件时用于测试)
# =============================================================================

def dummy_get_observation(runner: LingBotVARunner, camera_height: int, camera_width: int) -> dict:
    """生成 dummy 观测 (无 batch 维度)。"""
    obs = {}

    for cam_key in runner.camera_keys:
        obs[cam_key] = torch.rand(3, camera_height, camera_width, dtype=torch.float32) * 0.5 + 0.25

    obs["observation.state"] = torch.zeros(STATE_DIM, dtype=torch.float32)

    return obs


# =============================================================================
# 主函数
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LingBot-VA 推理")
    parser.add_argument(
        "--config-dir", type=str, default=None,
        help="配置目录路径 (默认 scripts/infer/config/)",
    )
    parser.add_argument(
        "--real", action="store_true",
        help="强制使用真实硬件 (覆盖 inference_lingbot_va.yaml 中的 use_real_hardware)",
    )
    args = parser.parse_args()

    # 1. 加载配置 (LingBot-VA 不支持异步推理)
    hw_cfg, comp_cfg, inf_cfg = load_all_configs(
        args.config_dir, inference_filename="inference_lingbot_va.yaml"
    )
    use_real = args.real or inf_cfg.use_real_hardware

    # 2. 初始化硬件 (仅真实硬件模式)
    hw = None
    compliance = None
    observation = None
    if use_real:
        hw = HardwareInterface(hw_cfg)
        hw.connect()

        compliance = ComplianceLoop(hw, comp_cfg)
        compliance.start()

    # 3. 初始化模型
    model = LingBotVARunner(
        config_path=inf_cfg.config_path,
        pretrained_path=inf_cfg.pretrained_path,
        device=inf_cfg.device,
    )

    if use_real:
        observation = ObservationCollector(
            hardware=hw,
            initial_stiffness=comp_cfg.initial_stiffness,
        )

    action_period = 1.0 / inf_cfg.action_fps

    # 4. 语言指令
    model.set_task(inf_cfg.task)

    # 5. 推理循环 (同步, 逐步执行)
    try:
        for ep in range(inf_cfg.max_episodes):
            # LingBot-VA 有流式 KV cache, 每 episode 开始时重置
            model.reset()

            for step in range(inf_cfg.max_steps):
                # 获取观测
                if observation is not None:
                    obs = observation.get_observation()
                else:
                    obs = dummy_get_observation(model, hw_cfg.camera_height, hw_cfg.camera_width)

                # 推理 (返回单个 action, 非 chunk)
                action = model.infer(obs)  # (7,)

                # 执行单个 action
                if compliance is not None:
                    compliance.set_reference_pose(action[:6].numpy())
                    compliance.set_gripper_target(float(action[6].item()))
                    time.sleep(action_period)
                # else: dummy 模式, 不执行动作

                if step % 10 == 0:
                    print(f"  [Episode {ep} Step {step}] action={action.numpy().round(4)}")

            print("Episode finished! Starting new episode...")
    finally:
        if compliance is not None:
            compliance.stop()
        if hw is not None:
            hw.close()
