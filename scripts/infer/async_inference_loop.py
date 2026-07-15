#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
async_inference_loop.py
=======================
异步推理循环 - 与具体策略解耦。

通过 ThreadPoolExecutor 在后台线程执行推理,
主线程同时继续执行当前 chunk 的剩余动作。

流程:
  1. 首次同步推理 (测量推理耗时 -> k 步)
  2. 从 chunk[k] 开始执行 (跳过已过期的前 k 步)
  3. 采集 obs, 启动异步推理
  4. 继续执行 chunk[k+1:], 每步喂入 obs (供 DP n_obs_steps=2)
  5. 异步推理完成时, 切换到新 chunk, 从 step k 开始
  6. 采集 obs, 启动下一次异步推理
  7. 循环 4-6

若 chunk 耗尽但推理未完成, 保持当前位置 (stall)。

与具体策略解耦:
  - runner 只需提供 infer(obs), feed_observation(obs), chunk_size
  - execute_action(result, step_idx) 由调用者定义
  - result 可以是 Tensor (DP/PI05) 或 tuple[Tensor, Tensor] (PI05Tac)
"""

from __future__ import annotations

import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

logger = logging.getLogger(__name__)


class AsyncInferenceLoop:
    """异步推理循环。

    Args:
        runner: 策略 Runner (PI05Runner / PI05TacRunner / DPRunner)
        get_observation: 无参回调, 返回观测字典 (无 batch 维度)
        execute_action: 回调 (result, step_idx) -> None, 执行 chunk 中指定步
        action_fps: 动作执行频率 (Hz), 与训练 fps 一致
    """

    def __init__(
        self,
        runner: Any,
        get_observation: Callable[[], dict],
        execute_action: Callable[[Any, int], None],
        action_fps: float,
    ) -> None:
        self.runner = runner
        self.get_observation = get_observation
        self.execute_action = execute_action
        self.action_period = 1.0 / action_fps
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._future = None
        self._k: int | None = None

    def run(self, max_episodes: int, max_steps: int) -> None:
        """启动异步推理循环。

        Args:
            max_episodes: 总 episode 数
            max_steps: 每个 episode 的最大步数
        """
        try:
            for ep in range(max_episodes):
                self._run_episode(ep, max_steps)
                logger.info("[异步] Episode %d 完成", ep)
        finally:
            self.shutdown()

    def _run_episode(self, ep: int, max_steps: int) -> None:
        """执行单个 episode。"""
        if hasattr(self.runner, "reset"):
            self.runner.reset()

        # 1. 首次观测 + 同步推理 (测量 k)
        obs = self.get_observation()
        self.runner.feed_observation(obs)

        t0 = time.perf_counter()
        result = self.runner.infer(obs)
        elapsed = time.perf_counter() - t0

        k = max(1, int(math.ceil(elapsed / self.action_period)))
        self._k = k

        chunk_size = self.runner.chunk_size
        if k >= chunk_size:
            logger.warning(
                "[异步] 推理耗时 %.3fs = %d 步 >= chunk_size %d, "
                "异步模式收益有限 (chunk 在推理完成前就会耗尽)",
                elapsed, k, chunk_size,
            )

        logger.info(
            "[异步] Episode %d: 首次推理耗时 %.3fs, k=%d 步, chunk_size=%d",
            ep, elapsed, k, chunk_size,
        )

        # 2. 从 step k 开始执行 (跳过已过期的前 k 步)
        chunk_idx = min(k, chunk_size - 1)
        self._future = None  # 尚未启动异步推理

        # 3. 主执行循环
        for step in range(max_steps):
            # --- chunk 耗尽检查 ---
            if chunk_idx >= chunk_size:
                if self._future is not None and self._future.done():
                    # 异步推理完成, 切换到新 chunk
                    result = self._future.result()
                    self._future = None
                    chunk_idx = min(k, chunk_size - 1)
                    logger.debug("[异步] chunk 耗尽后切换, step=%d", step)
                else:
                    # 推理未完成, 保持当前位置 (stall)
                    time.sleep(self.action_period)
                    continue

            # --- 执行动作 ---
            self.execute_action(result, chunk_idx)
            chunk_idx += 1

            # --- 采集 obs, 喂入 runner (供 DP n_obs_steps=2) ---
            obs = self.get_observation()
            self.runner.feed_observation(obs)

            # --- 启动或检查异步推理 ---
            if self._future is None:
                # 首次启动异步推理
                self._future = self._executor.submit(self.runner.infer, obs)
            elif self._future.done():
                # 异步推理完成, 切换到新 chunk
                result = self._future.result()
                self._future = None
                chunk_idx = min(k, chunk_size - 1)
                # 用当前 obs 启动下一次异步推理
                self._future = self._executor.submit(self.runner.infer, obs)
                logger.debug(
                    "[异步] 切换到新 chunk, 从 step %d 开始, exec_step=%d",
                    chunk_idx, step,
                )

            time.sleep(self.action_period)

    def shutdown(self) -> None:
        """关闭线程池, 取消未完成的推理。"""
        if self._future is not None:
            self._future.cancel()
            self._future = None
        self._executor.shutdown(wait=False)
        logger.info("[异步] 线程池已关闭")
