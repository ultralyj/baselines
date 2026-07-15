#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
infer_dp.py
===========
Diffusion Policy (DP) 推理脚本。

与 infer.py (PI0.5) 的区别:
  - 无语言指令 (DP 无语言条件)
  - 无 stiffness 输出 (使用固定刚度 initial_stiffness)
  - 无触觉历史输入 (DP 仅用 observation.state 中的 12 维 wrench)
  - 每个 episode 开始时调用 model.reset() 清空观测历史

用法:
  # dummy 模式
  python scripts/infer/infer_dp.py

  # 真实硬件模式
  python scripts/infer/infer_dp.py --real

  # 指定配置目录
  python scripts/infer/infer_dp.py --config-dir scripts/infer/config
"""

from __future__ import annotations

import argparse
import time

import torch

from dp_runner import DPRunner
from infer_config import load_all_configs
from hardware import HardwareInterface
from hardware.hardware import STATE_DIM
from vic import ComplianceLoop
from observation import ObservationCollector


# =============================================================================
# Dummy 观测 (无硬件时用于测试)
# =============================================================================

def dummy_get_observation(runner: DPRunner, camera_height: int, camera_width: int) -> dict:
    """生成 dummy 观测 (无 batch 维度)。

    DP 只需要 state + images, 不需要 tactile_history/tactile_low。
    """
    obs = {}

    for cam_key in runner.camera_keys:
        obs[cam_key] = torch.rand(3, camera_height, camera_width, dtype=torch.float32) * 0.5 + 0.25

    obs["observation.state"] = torch.zeros(STATE_DIM, dtype=torch.float32)

    return obs


# =============================================================================
# 主函数
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Diffusion Policy 推理")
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

    # 1. 加载配置 (使用 inference_dp.yaml 代替默认的 inference.yaml)
    hw_cfg, comp_cfg, inf_cfg = load_all_configs(
        args.config_dir, inference_filename="inference_dp.yaml"
    )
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
    model = DPRunner(
        config_path=inf_cfg.config_path,
        pretrained_path=inf_cfg.pretrained_path,
        device=inf_cfg.device,
    )

    if use_real:
        observation = ObservationCollector(
            hardware=hw,
            initial_stiffness=comp_cfg.initial_stiffness,
        )

    action_steps = inf_cfg.action_steps if inf_cfg.action_steps is not None else model.chunk_size
    action_period = 1.0 / inf_cfg.action_fps

    # 4. 推理循环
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
                if compliance is not None:
                    compliance.set_reference_pose(result[step_idx, :6].numpy())
                    compliance.set_gripper_target(float(result[step_idx, 6].item()))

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
                # 每个 episode 开始时清空观测历史
                model.reset()

                for step in range(inf_cfg.max_steps):
                    # 获取观测
                    if observation is not None:
                        obs = observation.get_observation()
                    else:
                        obs = dummy_get_observation(model, hw_cfg.camera_height, hw_cfg.camera_width)

                    # 推理
                    actions = model.infer(obs)

                    # 执行 action chunk
                    if compliance is not None:
                        n = min(action_steps, actions.shape[0])
                        for i in range(4, n - 4):
                            compliance.set_reference_pose(actions[i, :6].numpy())
                            # DP 无 stiffness 输出, 使用 ComplianceConfig 的初始刚度
                            compliance.set_gripper_target(float(actions[i, 6].item()))
                            time.sleep(action_period)
                    # else: dummy 模式, 不执行动作

                    print(f"  [Episode {ep} Step {step}] "
                          f"action[0]={actions[0].numpy().round(4)}")

                print("Episode finished! Starting new episode...")
    finally:
        if compliance is not None:
            compliance.stop()
        if hw is not None:
            hw.close()
