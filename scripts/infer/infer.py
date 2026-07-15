#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
infer.py
========
PI0.5 触觉增强策略实机推理脚本。

流程:
  1. 加载 YAML 配置 (hardware / compliance / inference)
  2. 初始化 PI05TacRunner (模型 checkpoint + 预处理器/后处理器)
  3. 若 use_real_hardware: 初始化 HardwareInterface + ComplianceLoop + ObservationCollector
  4. 设置语言指令
  5. 循环: 获取观测 -> 推理 -> 执行 action chunk

用法:
  # dummy 模式 (config/inference.yaml 中 use_real_hardware: false)
  python scripts/infer/infer.py

  # 真实硬件模式 (config/inference.yaml 中 use_real_hardware: true)
  python scripts/infer/infer.py

  # 指定配置目录
  python scripts/infer/infer.py --config-dir scripts/infer/config

  # 命令行强制真实硬件模式
  python scripts/infer/infer.py --real
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from pi05_tac_runner import PI05TacRunner
from infer_config import load_all_configs
from hardware import HardwareInterface
from vic import ComplianceLoop
from observation import ObservationCollector


# =============================================================================
# Dummy 观测 (无硬件时用于测试)
# =============================================================================

def dummy_get_observation(runner: PI05TacRunner, camera_height: int, camera_width: int) -> dict:
    """生成 dummy 观测 (无 batch 维度)。"""
    obs = {}

    # 相机图像 (C, H, W) float32 [0, 1]
    for cam_key in runner.camera_keys:
        obs[cam_key] = torch.rand(3, camera_height, camera_width, dtype=torch.float32) * 0.5 + 0.25

    # 机器人状态
    obs["observation.state"] = torch.zeros(runner.state_dim, dtype=torch.float32)

    # 触觉历史 (高频 100Hz x 1s)
    obs["observation.tactile_history"] = torch.zeros(
        runner.history_len, runner.tactile_input_dim, dtype=torch.float32
    )

    # 低频触觉 (30Hz)
    obs["observation.tactile_low"] = torch.zeros(
        runner.low_history_steps, runner.tactile_input_dim, dtype=torch.float32
    )

    # 当前刚度 (单独输入)
    obs["observation.target_stiffness"] = torch.zeros(6, dtype=torch.float32)

    return obs


# =============================================================================
# 主函数
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PI0.5 触觉增强策略推理")
    parser.add_argument(
        "--config-dir", type=str, default=None,
        help="配置目录路径 (默认 scripts/infer/config/)",
    )
    parser.add_argument(
        "--real", action="store_true",
        help="强制使用真实硬件 (覆盖 inference.yaml 中的 use_real_hardware)",
    )
    parser.add_argument(
        "--async", action="store_true", dest="async_mode",
        help="启用异步推理 (推理与执行并行, 覆盖配置中的 async_inference)",
    )
    args = parser.parse_args()

    # 1. 加载配置
    hw_cfg, comp_cfg, inf_cfg = load_all_configs(args.config_dir)
    use_real = args.real or inf_cfg.use_real_hardware
    use_async = args.async_mode or inf_cfg.async_inference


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
    model = PI05TacRunner(
        config_path=inf_cfg.config_path,
        pretrained_path=inf_cfg.pretrained_path,
        device=inf_cfg.device,
    )
    
    if use_real:
        observation = ObservationCollector(
            hardware=hw,
            state_dim=model.state_dim,
            initial_stiffness=comp_cfg.initial_stiffness,
        )

    action_steps = inf_cfg.action_steps if inf_cfg.action_steps is not None else model.chunk_size
    action_period = 1.0 / inf_cfg.action_fps
    
    # 4. 语言指令
    model.set_task(inf_cfg.task)

    # 5. 推理循环
    try:
        if use_async:
            # --- 异步推理模式 ---
            from async_inference_loop import AsyncInferenceLoop

            def get_obs():
                if observation is not None:
                    return observation.get_observation()
                else:
                    return dummy_get_observation(model, hw_cfg.camera_height, hw_cfg.camera_width)

            def exec_action(result, step_idx):
                actions, stiffness = result
                if compliance is not None:
                    compliance.set_reference_pose(actions[step_idx, :6].numpy())
                    compliance.set_stiffness(stiffness[step_idx].numpy())
                    compliance.set_gripper_target(float(actions[step_idx, 6].item()))
                    # 反馈刚度到观测 (下一步 observation.target_stiffness 需要当前刚度)
                    observation.set_current_stiffness(stiffness[step_idx].numpy())

            loop = AsyncInferenceLoop(
                runner=model,
                get_observation=get_obs,
                execute_action=exec_action,
                action_fps=inf_cfg.action_fps,
            )
            loop.run(inf_cfg.max_episodes, inf_cfg.max_steps)
        else:
            # --- 同步推理模式 ---
            for ep in range(inf_cfg.max_episodes):
                for step in range(inf_cfg.max_steps):
                    # 获取观测
                    if observation is not None:
                        obs = observation.get_observation()
                    else:
                        obs = dummy_get_observation(model, hw_cfg.camera_height, hw_cfg.camera_width)

                    # 推理
                    actions, stiffness = model.infer(obs)

                    # 执行 action chunk
                    if compliance is not None:
                        n = min(action_steps, actions.shape[0])
                        for i in range(n):
                            compliance.set_reference_pose(actions[i, :6].numpy())
                            compliance.set_stiffness(stiffness[i].numpy())
                            compliance.set_gripper_target(float(actions[i, 6].item()))
                            # 反馈刚度到观测 (下一步 observation.target_stiffness 需要当前刚度)
                            observation.set_current_stiffness(stiffness[i].numpy())
                            time.sleep(action_period)
                    # else: dummy 模式, 不执行动作

                    print(f"  [Episode {ep} Step {step}] "
                          f"action[0]={actions[0].numpy().round(4)}, "
                          f"stiffness[0]={stiffness[0].numpy().round(4)}")

                print("Episode finished! Starting new episode...")
    finally:
        if compliance is not None:
            compliance.stop()
        if hw is not None:
            hw.close()
