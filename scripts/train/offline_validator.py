#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
offline_validator.py
====================
离线验证模块。

提供两个核心功能:
1. split_episode_indices: 将数据集的 episode 划分为训练集和验证集
2. evaluate_offline_val_loss: 在验证集上计算策略的 loss

该模块从现有 lerobot_train_tac_offline_val.py 提取核心逻辑,
去除 PI0.5 特定代码, 使其适用于任意策略 (diffusion, act 等)。
"""

from __future__ import annotations

import inspect
import logging
from typing import Any

import torch
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


def split_episode_indices(
    dataset: Any,
    val_ratio: float = 0.1,
    seed: int = 0,
) -> tuple[list[int], list[int]]:
    """将数据集的 episode 划分为训练集和验证集。

    使用 torch.randperm 进行随机划分, 通过固定种子保证可复现性。

    Args:
        dataset: 数据集实例 (需要有 meta.episodes 或 episodes 属性)
        val_ratio: 验证集占比, 范围 (0, 1)。若 <=0 或 episode 数 <2 则返回全部为训练集
        seed: 随机种子, 用于可复现的划分

    Returns:
        (train_episode_indices, val_episode_indices) 两个列表
    """
    # 获取所有 episode 索引
    episode_indices = _get_all_episode_indices(dataset)

    if val_ratio <= 0 or len(episode_indices) < 2:
        logger.info("离线验证已禁用 (val_ratio=%.2f, episodes=%d)", val_ratio, len(episode_indices))
        return episode_indices, []

    # 计算验证集 episode 数量 (至少 1 个, 至多 len-1 个)
    val_count = int(round(len(episode_indices) * val_ratio))
    val_count = min(max(1, val_count), len(episode_indices) - 1)

    # 使用固定种子的随机排列
    generator = torch.Generator()
    generator.manual_seed(seed)
    order = torch.randperm(len(episode_indices), generator=generator).tolist()

    # 选取验证集索引位置
    val_positions = set(order[:val_count])

    train_indices = [
        ep_idx for pos, ep_idx in enumerate(episode_indices) if pos not in val_positions
    ]
    val_indices = [
        ep_idx for pos, ep_idx in enumerate(episode_indices) if pos in val_positions
    ]

    logger.info(
        "Episode 划分完成: 训练 %d episodes, 验证 %d episodes (val_ratio=%.2f, seed=%d)",
        len(train_indices),
        len(val_indices),
        val_ratio,
        seed,
    )
    return train_indices, val_indices


def _get_all_episode_indices(dataset: Any) -> list[int]:
    """获取数据集中所有 episode 的索引列表。

    优先使用 dataset.episodes (子集), 否则使用全部 episode。

    Args:
        dataset: 数据集实例

    Returns:
        episode 索引列表
    """
    # 如果数据集有显式的 episodes 属性 (如使用了 episodes 子集)
    episodes_attr = getattr(dataset, "episodes", None)
    if episodes_attr is not None:
        return [int(ep_idx) for ep_idx in episodes_attr]

    # 否则使用 meta.episodes 中的全部 episode
    episodes = getattr(dataset.meta, "episodes", None)
    if episodes is None:
        return list(range(dataset.num_episodes))

    # 从 meta.episodes DataFrame 中提取索引
    return [
        int(_to_python_scalar(episodes[idx]["episode_index"]))
        for idx in range(len(episodes))
    ]


def _to_python_scalar(value: Any) -> float | int:
    """将 numpy/tensor 标量转为 Python 原生类型。"""
    if isinstance(value, torch.Tensor):
        return value.item()
    if isinstance(value, (int, float)):
        return value
    import numpy as np
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)) and len(value) == 1:
        return _to_python_scalar(value[0])
    return value


@torch.no_grad()
def evaluate_offline_val_loss(
    policy: Any,
    val_dataloader: DataLoader,
    dataset: Any,
    preprocessor: Any,
    accelerator: Any,
    num_batches: int = 50,
) -> dict[str, Any]:
    """在验证集上计算策略的离线 loss。

    将策略切换到 eval 模式, 遍历验证集 dataloader (最多 num_batches 个 batch),
    计算 loss 并用 accelerator.gather_for_metrics 汇聚多卡结果。

    自动检测策略是否支持 reduction="none":
    - 支持 (如 PI0.5): 返回逐样本 loss, 可更精确地计算验证集平均 loss
    - 不支持 (如 diffusion/act): 返回 batch 内平均标量 loss

    Args:
        policy: 策略模型 (需要有 forward 方法和 eval/train 方法)
        val_dataloader: 验证集 DataLoader
        dataset: 数据集实例 (用于获取 camera_keys 进行图像格式转换)
        preprocessor: 预处理器 (归一化等)
        accelerator: Accelerator 实例 (用于混合精度和分布式汇聚)
        num_batches: 最多计算的 batch 数

    Returns:
        包含 "loss" (float) 和 "num_batches" (int) 的字典,
        若策略返回 loss_per_dim 则也包含该字段

    Raises:
        RuntimeError: 如果验证集 dataloader 未产生任何 batch
    """
    policy.eval()

    batch_losses: list[float] = []
    loss_per_dim_values: list[torch.Tensor] = []

    # 检测策略是否支持 reduction="none" (PI0.5 支持, diffusion/act 不支持)
    supports_reduction_none = _policy_supports_reduction_none(policy)
    logger.info("离线验证: reduction='none' 支持=%s", supports_reduction_none)

    for batch_idx, batch in enumerate(val_dataloader):
        if batch_idx >= num_batches:
            break

        # 将 uint8 相机图像转为 float32 并归一化到 [0, 1]
        batch = _prepare_batch_for_policy(batch, dataset, preprocessor)

        with accelerator.autocast():
            if supports_reduction_none:
                # PI0.5: forward(reduction="none") 返回 (per_sample_loss, loss_dict)
                # per_sample_loss 形状 (B,), 是每个样本的综合 loss
                per_sample_loss, output_dict = policy.forward(batch, reduction="none")
                gathered = accelerator.gather_for_metrics(per_sample_loss.detach()).float()
                batch_losses.append(gathered.mean().item())

                # 收集 per-dim loss (PI0.5 输出 loss_per_dim 列表)
                loss_per_dim = output_dict.get("loss_per_dim") if output_dict else None
                if loss_per_dim is not None:
                    loss_per_dim_tensor = torch.as_tensor(
                        loss_per_dim, dtype=torch.float32, device=per_sample_loss.device
                    )
                    gathered_per_dim = accelerator.gather_for_metrics(loss_per_dim_tensor[None])
                    loss_per_dim_values.append(gathered_per_dim.float().mean(dim=0).cpu())
            else:
                # diffusion/act: forward() 返回 (scalar_loss, output_dict)
                # loss 是 batch 内的平均标量
                loss, _ = policy.forward(batch)
                gathered = accelerator.gather_for_metrics(loss.detach()).float().mean().item()
                batch_losses.append(gathered)

    # 恢复训练模式
    policy.train()

    if not batch_losses:
        raise RuntimeError("验证集 dataloader 未产生任何 batch, 无法计算验证 loss")

    metrics: dict[str, Any] = {
        "loss": sum(batch_losses) / len(batch_losses),
        "num_batches": len(batch_losses),
    }
    if loss_per_dim_values:
        metrics["loss_per_dim"] = torch.stack(loss_per_dim_values).mean(dim=0).tolist()
    return metrics


def _policy_supports_reduction_none(policy: Any) -> bool:
    """检查策略的 forward 方法是否接受 reduction 参数。

    PI0.5 的 forward 签名包含 reduction="mean" 参数,
    diffusion/act 的 forward 不包含此参数。

    Args:
        policy: 策略模型 (可能是 Accelerator 包装后的)

    Returns:
        True 如果 forward 接受 reduction 参数
    """
    # 解包 Accelerator 包装以获取原始策略
    unwrapped = getattr(policy, "module", policy)
    try:
        sig = inspect.signature(unwrapped.forward)
        return "reduction" in sig.parameters
    except (ValueError, TypeError):
        return False


def _prepare_batch_for_policy(batch: dict, dataset: Any, preprocessor: Any) -> dict:
    """将 batch 中的 uint8 相机图像转为 float32, 然后通过预处理器。

    LeRobot 数据集默认返回 uint8 图像以节省内存 (return_uint8=True),
    但策略需要 float32 的 [0, 1] 范围图像, 因此需要在此转换。

    Args:
        batch: DataLoader 返回的 batch 字典
        dataset: 数据集实例 (用于获取 camera_keys)
        preprocessor: 预处理器

    Returns:
        处理后的 batch 字典
    """
    for cam_key in dataset.meta.camera_keys:
        if cam_key in batch and batch[cam_key].dtype == torch.uint8:
            batch[cam_key] = batch[cam_key].to(dtype=torch.float32) / 255.0
    return preprocessor(batch)
