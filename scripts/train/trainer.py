#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
trainer.py
==========
训练循环模块。

包含:
- prepare_batch_for_policy: 将 batch 中的 uint8 图像转为 float32, 然后通过预处理器
- update_policy: 单步训练更新 (前向 + 反向 + 梯度裁剪 + 优化器步进)
- run_training_loop: 主训练循环 (训练 + 离线验证 + 日志 + checkpoint)

本模块从 lerobot_train_tac_offline_val.py 提取训练逻辑,
去除 PI0.5 特定代码, 改善可读性和可维护性。
"""

from __future__ import annotations

import logging
import time
from typing import Any

import torch
from termcolor import colored
from torch.optim import Optimizer
from tqdm import tqdm

from lerobot.common.train_utils import (
    get_step_checkpoint_dir,
    save_checkpoint,
    update_last_checkpoint,
)
from lerobot.common.wandb_utils import WandBLogger
from lerobot.utils.logging_utils import AverageMeter, MetricsTracker
from lerobot.utils.utils import cycle, has_method, inside_slurm

from config_loader import CustomTrainParams
from offline_validator import evaluate_offline_val_loss

logger = logging.getLogger(__name__)


def _expand_wandb_sequence_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """将字典中的列表/元组值展开为带索引的标量键, 用于 WandB 日志记录。

    PI0.5 的 output_dict 包含 loss_per_dim (列表) 等序列指标,
    WandB 不能直接记录列表, 需要展开为 loss_per_dim/0, loss_per_dim/1 等。

    Args:
        metrics: 原始指标字典

    Returns:
        展开后的指标字典 (列表/元组被替换为带索引的标量)
    """
    expanded = dict(metrics)
    for key, value in list(metrics.items()):
        if isinstance(value, (list, tuple)):
            expanded.pop(key, None)
            for index, item in enumerate(value):
                if isinstance(item, (int, float, str)):
                    expanded[f"{key}/{index}"] = item
    return expanded


def prepare_batch_for_policy(
    batch: dict,
    dataset: Any,
    preprocessor: Any,
    device: torch.device | None = None,
) -> dict:
    """将 batch 中的 uint8 相机图像转为 float32, 然后通过预处理器。

    LeRobot 数据集默认返回 uint8 图像 (return_uint8=True) 以节省内存,
    但策略需要 float32 的 [0, 1] 范围图像。

    优化: 若提供 device, 先将 uint8 图像移到 GPU 再转 float32,
    减少 4 倍 CPU->GPU 传输量, 且 GPU 转换更快。

    Args:
        batch: DataLoader 返回的 batch 字典
        dataset: 数据集实例 (用于获取 camera_keys)
        preprocessor: 预处理器 (归一化等)
        device: 计算设备 (若提供, 在 GPU 上做 uint8->float32 转换)

    Returns:
        处理后的 batch 字典
    """
    for cam_key in dataset.meta.camera_keys:
        if cam_key in batch and batch[cam_key].dtype == torch.uint8:
            if device is not None and device.type == "cuda":
                # 先传 uint8 到 GPU (4x 更小), 再在 GPU 上转 float32
                batch[cam_key] = batch[cam_key].to(device, non_blocking=True).to(dtype=torch.float32) / 255.0
            else:
                batch[cam_key] = batch[cam_key].to(dtype=torch.float32) / 255.0
    return preprocessor(batch)


def update_policy(
    train_tracker: MetricsTracker,
    policy: Any,
    batch: dict,
    optimizer: Optimizer,
    grad_clip_norm: float,
    accelerator: Any,
    lr_scheduler: Any = None,
) -> tuple[MetricsTracker, dict | None]:
    """执行一次训练更新 (前向 + 反向 + 梯度裁剪 + 优化器步进)。

    Args:
        train_tracker: 训练指标跟踪器
        policy: 策略模型
        batch: 已预处理的训练 batch
        optimizer: 优化器
        grad_clip_norm: 梯度裁剪范数 (>0 时裁剪, <=0 时不裁剪但计算范数)
        accelerator: Accelerator 实例 (混合精度 + 分布式)
        lr_scheduler: 学习率调度器 (可选)

    Returns:
        (更新后的 train_tracker, 策略输出的字典)
    """
    start_time = time.perf_counter()
    policy.train()

    # 前向传播 (accelerator 处理混合精度)
    with accelerator.autocast():
        loss, output_dict = policy.forward(batch)

    # 反向传播
    accelerator.backward(loss)

    # 梯度裁剪
    if grad_clip_norm > 0:
        grad_norm = accelerator.clip_grad_norm_(policy.parameters(), grad_clip_norm)
    else:
        grad_norm = torch.nn.utils.clip_grad_norm_(
            policy.parameters(), float("inf"), error_if_nonfinite=False
        )

    # 优化器步进
    optimizer.step()
    optimizer.zero_grad()

    # 学习率调度器步进
    if lr_scheduler is not None:
        lr_scheduler.step()

    # 调用策略的 update 钩子 (如存在, 用于 EMA 更新等)
    if has_method(accelerator.unwrap_model(policy, keep_fp32_wrapper=True), "update"):
        accelerator.unwrap_model(policy, keep_fp32_wrapper=True).update()

    # 记录指标
    train_tracker.loss = loss.item()
    train_tracker.grad_norm = grad_norm.item()
    train_tracker.lr = optimizer.param_groups[0]["lr"]
    train_tracker.update_s = time.perf_counter() - start_time

    return train_tracker, output_dict


def run_training_loop(
    cfg: Any,
    custom_params: CustomTrainParams,
    policy: Any,
    dataset: Any,
    optimizer: Optimizer,
    lr_scheduler: Any,
    dataloader: Any,
    val_dataloader: Any | None,
    preprocessor: Any,
    postprocessor: Any,
    accelerator: Any,
    wandb_logger: WandBLogger | None,
    initial_step: int = 0,
) -> None:
    """主训练循环。

    流程:
    1. 创建无限数据迭代器和进度条
    2. 循环 cfg.steps 步:
       a. 获取 batch → 预处理 → update_policy
       b. 更新进度条
       c. 离线验证 (每 offline_val_freq 步)
       d. 日志记录 (每 log_freq 步)
       e. Checkpoint 保存 (每 save_freq 步)

    Args:
        cfg: TrainPipelineConfig 实例
        custom_params: 自定义训练参数
        policy: 策略模型
        dataset: 训练数据集
        optimizer: 优化器
        lr_scheduler: 学习率调度器
        dataloader: 训练 DataLoader
        val_dataloader: 验证 DataLoader (可为 None)
        preprocessor: 预处理器
        postprocessor: 后处理器
        accelerator: Accelerator 实例
        wandb_logger: WandB 日志记录器 (可为 None)
        initial_step: 起始步数 (恢复训练时非 0)
    """
    is_main = accelerator.is_main_process
    dl_iter = cycle(dataloader)
    policy.train()

    # --- 创建训练指标跟踪器 ---
    train_metrics = {
        "loss": AverageMeter("loss", ":.3f"),
        "grad_norm": AverageMeter("grdn", ":.3f"),
        "lr": AverageMeter("lr", ":0.1e"),
        "update_s": AverageMeter("updt_s", ":.3f"),
        "dataloading_s": AverageMeter("data_s", ":.3f"),
    }
    train_tracker = MetricsTracker(
        cfg.batch_size,
        len(dataloader.dataset),
        dataset.num_episodes,
        train_metrics,
        initial_step=initial_step,
        accelerator=accelerator,
    )

    # --- 创建进度条 ---
    progbar = tqdm(
        total=cfg.steps - initial_step,
        desc="训练",
        unit="step",
        disable=inside_slurm(),
        position=0,
        leave=True,
    ) if is_main else None

    effective_batch_size = cfg.batch_size * accelerator.num_processes
    if is_main:
        logger.info(
            "开始训练: 总步数=%d, 有效批次大小=%d (batch_size=%d × 进程数=%d)",
            cfg.steps,
            effective_batch_size,
            cfg.batch_size,
            accelerator.num_processes,
        )

    # --- 主训练循环 ---
    step = initial_step
    for step in range(initial_step, cfg.steps):
        # 1. 获取 batch 并预处理
        data_start = time.perf_counter()
        batch = next(dl_iter)
        batch = prepare_batch_for_policy(batch, dataset, preprocessor, device=accelerator.device)
        train_tracker.dataloading_s = time.perf_counter() - data_start

        # 2. 训练更新 (前向 + 反向 + 优化器步进)
        train_tracker, output_dict = update_policy(
            train_tracker=train_tracker,
            policy=policy,
            batch=batch,
            optimizer=optimizer,
            grad_clip_norm=cfg.optimizer.grad_clip_norm,
            accelerator=accelerator,
            lr_scheduler=lr_scheduler,
        )

        step += 1

        # 更新进度条
        if is_main:
            progbar.update(1)
            progbar.set_postfix(loss=f"{train_tracker.loss.val:.4f}")
        train_tracker.step()

        # 判断当前步是否需要执行特定操作
        is_log_step = cfg.log_freq > 0 and step % cfg.log_freq == 0
        is_saving_step = step % cfg.save_freq == 0 or step == cfg.steps
        is_val_step = (
            custom_params.offline_val_freq > 0
            and step % custom_params.offline_val_freq == 0
            and val_dataloader is not None
        )

        # 3. 离线验证
        if is_val_step:
            val_start = time.perf_counter()
            val_metrics = evaluate_offline_val_loss(
                policy=policy,
                val_dataloader=val_dataloader,
                dataset=dataset,
                preprocessor=preprocessor,
                accelerator=accelerator,
                num_batches=custom_params.offline_val_num_batches,
            )
            val_metrics["eval_s"] = time.perf_counter() - val_start

            if is_main:
                logger.info(
                    "[验证] step=%d  val_loss=%.6f  batches=%d  耗时=%.3fs",
                    step,
                    val_metrics["loss"],
                    val_metrics["num_batches"],
                    val_metrics["eval_s"],
                )
                if wandb_logger:
                    wandb_logger.log_dict(
                        _expand_wandb_sequence_metrics(val_metrics), step, mode="eval"
                    )

        # 4. 日志记录
        if is_log_step and is_main:
            logger.info(train_tracker)
            if wandb_logger:
                wandb_log_dict = train_tracker.to_dict()
                if output_dict:
                    # 将策略输出中的 loss 重命名为 batch_loss, 避免与 tracker.loss 冲突
                    output_metrics = dict(output_dict)
                    if "loss" in output_metrics:
                        output_metrics["batch_loss"] = output_metrics.pop("loss")
                    wandb_log_dict.update(output_metrics)
                # 展开列表/元组指标 (PI0.5 的 loss_per_dim 等)
                wandb_log_dict = _expand_wandb_sequence_metrics(wandb_log_dict)
                wandb_logger.log_dict(wandb_log_dict, step)
            train_tracker.reset_averages()

        # 5. Checkpoint 保存
        if cfg.save_checkpoint and is_saving_step:
            if is_main:
                logger.info("保存 checkpoint: step=%d", step)
                checkpoint_dir = get_step_checkpoint_dir(cfg.output_dir, cfg.steps, step)
                save_checkpoint(
                    checkpoint_dir=checkpoint_dir,
                    step=step,
                    cfg=cfg,
                    policy=accelerator.unwrap_model(policy),
                    optimizer=optimizer,
                    scheduler=lr_scheduler,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                )
                update_last_checkpoint(checkpoint_dir)
                if wandb_logger:
                    wandb_logger.log_policy(checkpoint_dir)
            accelerator.wait_for_everyone()

    # --- 训练结束 ---
    if is_main:
        progbar.close()
        logger.info(colored("训练完成!", "green", attrs=["bold"]))
