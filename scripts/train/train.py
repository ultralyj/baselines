#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train.py
========
训练主入口脚本。

编排所有模块, 完成 baseline 策略 (diffusion / act / pi05 / pi05_tac) 的训练流程:

1. 解析 YAML 配置文件 -> TrainPipelineConfig + CustomTrainParams
2. 初始化 Accelerator (分布式 + 混合精度)
3. 创建数据集 (diffusion/act/pi05: action 拆分; pi05_tac: 触觉增强)
4. 划分训练集 / 验证集 episode
5. 创建采样器和 DataLoader
6. 创建策略、预处理器、优化器
7. 恢复 checkpoint (如需)
8. 启动训练循环

用法:
    python scripts/train/train.py --config scripts/train/configs/diffusion_baseline.yaml
    python scripts/train/train.py --config scripts/train/configs/act_baseline.yaml
    python scripts/train/train.py --config scripts/train/configs/pi05_baseline.yaml
    python scripts/train/train.py --config scripts/train/configs/pi05_tac_baseline.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from pprint import pformat
from typing import Any

import torch
from termcolor import colored

# 将当前脚本所在目录和 scripts 目录加入 sys.path, 使模块导入正常工作
sys.path.insert(0, str(Path(__file__).parent))          # scripts/train/
sys.path.insert(0, str(Path(__file__).parent.parent))    # scripts/

from config_loader import CustomTrainParams, load_config
from action_split_dataset import make_action_split_dataset
from offline_validator import split_episode_indices
from trainer import run_training_loop

logger = logging.getLogger(__name__)


# =============================================================================
# PI0.5 辅助函数
# =============================================================================

def _is_pi05_tac(cfg: Any) -> bool:
    """检查配置是否为 PI0.5 触觉策略。"""
    return cfg.policy.type == "pi05_tac"


def _is_pi05(cfg: Any) -> bool:
    """检查配置是否为 PI0.5 策略 (触觉或非触觉)。

    pi05: LeRobot 内置 PI0.5, 无触觉, 使用 ActionSplitDataset
    pi05_tac: 自定义 PI0.5 触觉增强, 使用 TactileAugmentedDataset
    两者都需要 PI0.5 的复杂预处理器配置 (PaliGemma tokenizer 等)。
    """
    return cfg.policy.type in ("pi05", "pi05_tac")


def _make_train_dataset(cfg: Any, custom_params: CustomTrainParams) -> Any:
    """根据策略类型创建数据集。

    - diffusion/act/pi05: 使用 ActionSplitDataset, 将 19 维 action 拆分为 7 维控制
    - pi05_tac: 使用 TactileAugmentedDataset, 加载触觉 npz + 拆分 action/stiffness

    Args:
        cfg: TrainPipelineConfig 实例
        custom_params: 自定义训练参数 (包含 action_indices/action_names)

    Returns:
        数据集实例
    """
    if _is_pi05_tac(cfg):
        # pi05_tac: 使用触觉增强数据集
        from policy import make_dataset_tac

        logger.info("正在创建 PI0.5 触觉增强数据集...")
        return make_dataset_tac(cfg)
    else:
        # diffusion/act/pi05: 使用 action 拆分数据集
        if custom_params.action_indices is None or custom_params.action_names is None:
            raise ValueError(
                "diffusion/act/pi05 策略需要在 YAML 配置的 custom 部分设置 action_indices 和 action_names"
            )
        return make_action_split_dataset(
            cfg=cfg,
            action_indices=custom_params.action_indices,
            action_names=custom_params.action_names,
            state_indices=custom_params.state_indices,
            state_names=custom_params.state_names,
            rotation_indices=custom_params.rotation_indices,
        )


def _ensure_tactile_policy_features(policy_cfg: Any, ds_meta: Any) -> None:
    """将触觉特征注册到策略配置的 input_features 中 (仅 PI0.5)。

    make_policy 通过 dataset_to_policy_features 自动推导 input_features,
    但触觉特征 (observation.tactile_history, observation.tactile_low) 可能
    不在默认的特征列表中, 需要手动注册以确保预处理器能正确归一化。

    Args:
        policy_cfg: 策略配置 (PI05TacConfig)
        ds_meta: 数据集元信息
    """
    from lerobot.utils.feature_utils import dataset_to_policy_features

    if not policy_cfg.use_magnetic_tactile:
        return
    if not hasattr(policy_cfg, "input_features"):
        return

    policy_features = dataset_to_policy_features(ds_meta.features)
    tactile_keys = (
        policy_cfg.tactile_history_output_key,
        policy_cfg.tactile_low_output_key,
    )

    for key in tactile_keys:
        feature = policy_features.get(key)
        if feature is None:
            raise KeyError(
                f"触觉特征 {key!r} 不在 dataset.meta.features 中。"
                "make_dataset_tac 必须在 make_policy 之前注册该特征。"
            )
        policy_cfg.input_features.setdefault(key, feature)


def _make_processors(cfg: Any, dataset: Any, device: torch.device) -> tuple[Any, Any]:
    """创建预处理器和后处理器。

    - diffusion/act: 简单创建, 传入 dataset_stats
    - pi05/pi05_tac: 需要传入 preprocessor_overrides 和 postprocessor_overrides,
      以正确配置设备处理器和归一化器

    Args:
        cfg: TrainPipelineConfig 实例
        dataset: 数据集实例
        device: 计算设备

    Returns:
        (preprocessor, postprocessor) 元组
    """
    from lerobot.policies import make_pre_post_processors

    if not _is_pi05(cfg):
        # diffusion/act: 简单创建
        return make_pre_post_processors(
            policy_cfg=cfg.policy,
            pretrained_path=cfg.policy.pretrained_path,
            dataset_stats=dataset.meta.stats,
        )

    # pi05/pi05_tac: 需要更复杂的处理器配置
    processor_pretrained_path = cfg.policy.pretrained_path

    processor_kwargs: dict[str, Any] = {}
    postprocessor_kwargs: dict[str, Any] = {}

    # 无预训练路径或非恢复训练时, 传入 dataset_stats
    if (processor_pretrained_path and not cfg.resume) or not processor_pretrained_path:
        processor_kwargs["dataset_stats"] = dataset.meta.stats

    # 有预训练路径时, 需要配置 preprocessor_overrides
    if processor_pretrained_path is not None:
        processor_kwargs["preprocessor_overrides"] = {
            "device_processor": {"device": device.type},
            "tokenizer_processor": {
                "tokenizer_name": str(Path(cfg.policy.pretrained_path) / "paligemma-3b-pt-224"),
            },
            "normalizer_processor": {
                "stats": dataset.meta.stats,
                "features": {**cfg.policy.input_features, **cfg.policy.output_features},
                "norm_map": cfg.policy.normalization_mapping,
            },
            "rename_observations_processor": {
                "rename_map": cfg.rename_map,
            },
        }
        postprocessor_kwargs["postprocessor_overrides"] = {
            "unnormalizer_processor": {
                "stats": dataset.meta.stats,
                "features": cfg.policy.output_features,
                "norm_map": cfg.policy.normalization_mapping,
            },
        }

    return make_pre_post_processors(
        policy_cfg=cfg.policy,
        pretrained_path=processor_pretrained_path,
        **processor_kwargs,
        **postprocessor_kwargs,
    )


def _log_policy_info(cfg: Any, dataset: Any) -> None:
    """日志输出策略相关信息 (仅主进程)。

    Args:
        cfg: TrainPipelineConfig 实例
        dataset: 数据集实例
    """
    if _is_pi05_tac(cfg):
        _log_pi05_tac_info(cfg, dataset)
    elif cfg.policy.type == "pi05":
        _log_pi05_info(cfg, dataset)


def _log_pi05_info(cfg: Any, dataset: Any) -> None:
    """日志输出非触觉 PI0.5 策略信息。"""
    policy_cfg = cfg.policy
    logger.info(
        "PI0.5 (非触觉): chunk_size=%d, max_action_dim=%d, dtype=%s, train_expert_only=%s",
        policy_cfg.chunk_size,
        policy_cfg.max_action_dim,
        policy_cfg.dtype,
        policy_cfg.train_expert_only,
    )
    action_spec = dataset.meta.features.get("action")
    logger.info(
        "控制动作: shape=%s",
        None if action_spec is None else action_spec.get("shape"),
    )


def _log_pi05_tac_info(cfg: Any, dataset: Any) -> None:
    """日志输出 PI0.5 触觉策略信息。"""
    policy_cfg = cfg.policy
    logger.info(
        "触觉配置: use_magnetic_tactile=%s dim=%d history_len=%d low_history_len=%s tactile_fps=%.1f",
        policy_cfg.use_magnetic_tactile,
        policy_cfg.tactile_input_dim,
        policy_cfg.history_len,
        policy_cfg.tactile_low_history_len,
        policy_cfg.tactile_fps,
    )
    logger.info(
        "刚度头: enabled=%s key=%s dim=%d weight=%.3f",
        policy_cfg.use_stiffness_head,
        policy_cfg.stiffness_output_key,
        policy_cfg.stiffness_dim,
        policy_cfg.stiffness_loss_weight,
    )
    logger.info(
        "触觉重建损失: enabled=%s weight=%.3f",
        policy_cfg.use_tactile_reconstruction_loss,
        policy_cfg.tactile_reconstruction_loss_weight,
    )

    # 输出触觉和刚度特征信息
    stats = getattr(dataset.meta, "stats", {}) or {}
    features = dataset.meta.features
    for key in (policy_cfg.tactile_history_output_key, policy_cfg.tactile_low_output_key):
        spec = features.get(key)
        logger.info(
            "触觉特征 %s: shape=%s dtype=%s stats=%s",
            key,
            None if spec is None else spec.get("shape"),
            None if spec is None else spec.get("dtype"),
            "present" if key in stats else "not present",
        )

    stiffness_spec = features.get(policy_cfg.stiffness_output_key)
    action_spec = features.get("action")
    logger.info(
        "控制动作: shape=%s, 刚度目标: shape=%s",
        None if action_spec is None else action_spec.get("shape"),
        None if stiffness_spec is None else stiffness_spec.get("shape"),
    )


# =============================================================================
# VRAM 优化辅助函数
# =============================================================================

def _apply_lora(policy: Any, custom_params: CustomTrainParams, is_main: bool) -> None:
    """对策略应用 LoRA (低秩适配)。

    支持两种路径:
      - Wall-X: policy.model 有内置 add_lora() 方法
      - LingBot-VA: policy.transformer 用 peft.get_peft_model 包装

    应用后:
    - 基础模型参数 requires_grad=False
    - LoRA adapter 参数 requires_grad=True
    - 覆盖 get_optim_params 只返回可训练参数 (避免为冻结参数分配优化器状态)

    Args:
        policy: 策略模型
        custom_params: 自定义训练参数 (含 LoRA 配置)
        is_main: 是否主进程
    """
    target_modules = custom_params.lora_target_modules

    # --- 路径 1: Wall-X (policy.model) ---
    # 不调用 add_lora() (其内部 task_type="CAUSAL_LM" 会导致 PEFT 寻找
    # prepare_inputs_for_generation, 而 Qwen2_5_VLMoEModel 没有此方法)
    inner = getattr(policy, "model", None)
    if inner is not None and hasattr(inner, "add_lora"):
        from peft import LoraConfig, get_peft_model

        if target_modules is None:
            target_modules = ["q_proj", "v_proj"]
        lora_config = LoraConfig(
            r=custom_params.lora_r,
            lora_alpha=custom_params.lora_alpha,
            target_modules=target_modules,
            lora_dropout=custom_params.lora_dropout,
            bias="none",
            task_type=None,
        )
        inner.model = get_peft_model(inner.model, lora_config)
        policy.get_optim_params = lambda: [p for p in policy.parameters() if p.requires_grad]
        _log_lora_info(policy, custom_params, target_modules, is_main)
        return

    # --- 路径 2: LingBot-VA (policy.transformer + peft) ---
    transformer = getattr(policy, "transformer", None)
    if transformer is not None:
        from peft import LoraConfig, get_peft_model

        if target_modules is None:
            target_modules = ["to_q", "to_v", "to_out.0"]
        lora_config = LoraConfig(
            r=custom_params.lora_r,
            lora_alpha=custom_params.lora_alpha,
            target_modules=target_modules,
            lora_dropout=custom_params.lora_dropout,
            bias="none",
        )
        policy.transformer = get_peft_model(transformer, lora_config)
        policy.get_optim_params = lambda: [p for p in policy.transformer.parameters() if p.requires_grad]
        _log_lora_info(policy, custom_params, target_modules, is_main)
        return

    if is_main:
        logger.warning("策略不支持 LoRA (未找到 add_lora 或 transformer), 跳过")


def _log_lora_info(
    policy: Any,
    custom_params: CustomTrainParams,
    target_modules: list[str],
    is_main: bool,
) -> None:
    """记录 LoRA 应用信息。"""
    if not is_main:
        return
    trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    total = sum(p.numel() for p in policy.parameters())
    logger.info(
        "LoRA 已应用: r=%d, alpha=%d, target=%s, 可训练参数=%s/%s (%.2f%%)",
        custom_params.lora_r,
        custom_params.lora_alpha,
        target_modules,
        f"{trainable:,}",
        f"{total:,}",
        100.0 * trainable / total if total > 0 else 0,
    )


def _enable_gradient_checkpointing(policy: Any, is_main: bool) -> None:
    """启用梯度检查点以节省激活值显存。

    用计算时间换显存: 前向传播不保存中间激活值, 反向传播时重新计算。
    显存节省 ~10x (激活值), 训练速度降低 ~20-30%。

    Wall-X: policy.model (Qwen2_5_VLMoEForAction) -> gradient_checkpointing_enable
    LingBot-VA: policy.transformer (WanTransformer3DModel) -> gradient_checkpointing_enable

    Args:
        policy: 策略模型
        is_main: 是否主进程
    """
    # 尝试在不同的子模块上启用 GC
    for attr in ("model", "transformer"):
        sub = getattr(policy, attr, None)
        if sub is not None and hasattr(sub, "gradient_checkpointing_enable"):
            sub.gradient_checkpointing_enable()
            if is_main:
                logger.info("梯度检查点已启用 (on policy.%s)", attr)
            return

    if is_main:
        logger.warning("策略不支持梯度检查点 (未找到 gradient_checkpointing_enable), 跳过")


def _switch_to_8bit_optimizer(
    optimizer: Any,
    is_main: bool,
) -> Any:
    """将标准 AdamW 替换为 8-bit AdamW (bitsandbytes)。

    8-bit AdamW 将优化器状态 (exp_avg, exp_avg_sq) 从 bf16/fp32 压缩为 int8,
    显存减半。对训练精度影响很小 (grad 仍为 bf16, 只是状态量化)。

    Args:
        optimizer: 原始 torch.optim.AdamW
        is_main: 是否主进程

    Returns:
        新的 bnb.optim.AdamW8bit 优化器
    """
    import bitsandbytes as bnb

    # 从现有优化器提取参数组配置 (lr, betas, eps, weight_decay)
    new_groups = []
    for group in optimizer.param_groups:
        new_groups.append({
            "params": list(group["params"]),
            "lr": group["lr"],
            "betas": tuple(group["betas"]),
            "eps": group["eps"],
            "weight_decay": group["weight_decay"],
        })

    new_optimizer = bnb.optim.AdamW8bit(new_groups)

    if is_main:
        total_params = sum(p.numel() for g in new_groups for p in g["params"])
        logger.info(
            "已切换到 8-bit AdamW (bitsandbytes): %s 参数, 优化器状态显存减半",
            f"{total_params:,}",
        )

    return new_optimizer


def _patch_loss_weights(
    policy: Any,
    custom_params: CustomTrainParams,
    is_main: bool,
) -> None:
    """对 LingBot-VA 的双流 loss 进行加权。

    原始: loss = latent_loss + action_loss
    加权后: loss = latent_w * latent_loss + action_w * action_loss

    通过 monkey-patch training_loss_from_streams 实现, 不修改安装包代码。
    当权重均为 1.0 (默认) 时跳过。

    Args:
        policy: 策略模型 (LingBotVAPolicy)
        custom_params: 自定义训练参数 (含 loss 权重)
        is_main: 是否主进程
    """
    latent_w = custom_params.latent_loss_weight
    action_w = custom_params.action_loss_weight
    if latent_w == 1.0 and action_w == 1.0:
        return

    if not hasattr(policy, "training_loss_from_streams"):
        if is_main:
            logger.warning("策略不支持 loss 加权 (未找到 training_loss_from_streams), 跳过")
        return

    import torch

    def weighted_training_loss(latents, actions, actions_mask, text_emb):
        """替换 training_loss_from_streams, 仅修改最后一行 loss 组合。"""
        if policy.config.attn_mode != "flex":
            raise ValueError(
                "LingBot-VA training requires attn_mode='flex' (block-causal flow-matching masks). "
                "Load/convert the policy with --policy.attn_mode=flex for training/fine-tuning."
            )
        policy._ensure_train_schedulers()
        latent_dict = policy._add_noise_stream(
            latents,
            policy._train_sched_latent,
            action_mask=None,
            action_mode=False,
            noisy_cond_prob=0.5,
        )
        action_dict = policy._add_noise_stream(
            actions,
            policy._train_sched_action,
            action_mask=actions_mask,
            action_mode=True,
            noisy_cond_prob=0.0,
        )
        latent_dict["text_emb"] = text_emb
        action_dict["text_emb"] = text_emb
        action_dict["actions_mask"] = actions_mask
        input_dict = {
            "latent_dict": latent_dict,
            "action_dict": action_dict,
            "chunk_size": int(torch.randint(1, 5, (1,)).item()),
            "window_size": int(torch.randint(4, 65, (1,)).item()),
        }
        pred = policy.transformer(input_dict, train_mode=True)
        latent_loss, action_loss = policy._flow_matching_loss(input_dict, pred)
        loss = latent_w * latent_loss + action_w * action_loss
        return loss, {
            "latent_loss": latent_loss.item(),
            "action_loss": action_loss.item(),
        }

    policy.training_loss_from_streams = weighted_training_loss
    if is_main:
        logger.info(
            "Loss 加权已应用: %.2f * latent_loss + %.2f * action_loss",
            latent_w,
            action_w,
        )

def main() -> None:
    """主函数: 解析命令行参数, 加载配置, 启动训练。"""

    # 0. 注册第三方插件 (LeRobot 需要)
    from lerobot.utils.import_utils import register_third_party_plugins
    register_third_party_plugins()

    # 1. 解析命令行参数
    parser = argparse.ArgumentParser(
        description="LeRobot 数据集 baseline 训练脚本 (diffusion / act / pi05 / pi05_tac)"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="YAML 配置文件路径 (如 scripts/train/configs/diffusion_baseline.yaml)",
    )
    args = parser.parse_args()

    # 2. 加载配置
    cfg, custom_params = load_config(args.config)

    # 3. 初始化 Accelerator
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    force_cpu = cfg.policy.device == "cpu"
    accelerator = Accelerator(
        step_scheduler_with_optimizer=False,
        kwargs_handlers=[ddp_kwargs],
        cpu=force_cpu,
    )

    # 4. 初始化日志、随机种子、cuDNN
    from lerobot.utils.random_utils import set_seed
    from lerobot.utils.utils import format_big_number, init_logging

    init_logging(accelerator=accelerator)
    is_main = accelerator.is_main_process

    if is_main:
        logger.info("启动参数:\n%s", pformat(cfg.to_dict()))

    if cfg.seed is not None:
        set_seed(cfg.seed, accelerator=accelerator)

    device = accelerator.device
    if cfg.cudnn_deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    # 5. 创建 WandB 日志记录器
    from lerobot.common.wandb_utils import WandBLogger

    if cfg.wandb.enable and cfg.wandb.project and is_main:
        wandb_logger = WandBLogger(cfg)
    else:
        wandb_logger = None
        if is_main:
            logger.info(colored("日志将保存在本地 (WandB 未启用)", "yellow", attrs=["bold"]))

    # 6. 创建数据集 (diffusion/act/pi05: action 拆分; pi05_tac: 触觉增强)
    if is_main:
        logger.info("正在创建数据集...")
    dataset = _make_train_dataset(cfg, custom_params)
    if is_main:
        _log_policy_info(cfg, dataset)
    accelerator.wait_for_everyone()

    # 7. 划分训练集 / 验证集 episode
    train_episode_indices, val_episode_indices = split_episode_indices(
        dataset=dataset,
        val_ratio=custom_params.offline_val_ratio,
        seed=custom_params.offline_val_seed,
    )

    # 8. 创建采样器和 DataLoader
    from lerobot.datasets import EpisodeAwareSampler

    drop_n_last_frames = getattr(cfg.policy, "drop_n_last_frames", 0)

    train_sampler = EpisodeAwareSampler(
        dataset.meta.episodes["dataset_from_index"],
        dataset.meta.episodes["dataset_to_index"],
        episode_indices_to_use=train_episode_indices,
        drop_n_last_frames=drop_n_last_frames,
        shuffle=True,
    )

    val_sampler = None
    if val_episode_indices:
        val_sampler = EpisodeAwareSampler(
            dataset.meta.episodes["dataset_from_index"],
            dataset.meta.episodes["dataset_to_index"],
            episode_indices_to_use=val_episode_indices,
            drop_n_last_frames=drop_n_last_frames,
            shuffle=False,
        )

    if is_main:
        logger.info(
            "数据划分: 训练 %d episodes, 验证 %d episodes",
            len(train_episode_indices),
            len(val_episode_indices),
        )

    dataloader = torch.utils.data.DataLoader(
        dataset,
        num_workers=cfg.num_workers,
        batch_size=cfg.batch_size,
        shuffle=False,
        sampler=train_sampler,
        pin_memory=device.type == "cuda",
        drop_last=False,
        prefetch_factor=cfg.prefetch_factor if cfg.num_workers > 0 else None,
        persistent_workers=cfg.persistent_workers and cfg.num_workers > 0,
    )

    val_dataloader = None
    if val_sampler is not None:
        val_dataloader = torch.utils.data.DataLoader(
            dataset,
            num_workers=cfg.num_workers,
            batch_size=cfg.batch_size,
            shuffle=False,
            sampler=val_sampler,
            pin_memory=device.type == "cuda",
            drop_last=False,
            prefetch_factor=cfg.prefetch_factor if cfg.num_workers > 0 else None,
            persistent_workers=cfg.persistent_workers and cfg.num_workers > 0,
        )

    # 9. 创建策略
    from lerobot.policies import make_policy

    if is_main:
        logger.info("正在创建策略: %s", cfg.policy.type)
    policy = make_policy(
        cfg=cfg.policy,
        ds_meta=dataset.meta,
        rename_map=cfg.rename_map,
    )

    # 调试: 确认策略的 output_features 维度 (6D 旋转后应为 10)
    if is_main:
        from lerobot.utils.constants import ACTION as _ACTION
        out_feat = cfg.policy.output_features.get(_ACTION)
        if out_feat is not None:
            logger.info(
                "策略 output_features[%s].shape = %s (6D 旋转后应为 (10,))",
                _ACTION, out_feat.shape,
            )
        else:
            logger.warning("策略 output_features 中无 %s", _ACTION)

    # pi05_tac: 注册触觉特征到策略配置 (确保预处理器能归一化触觉数据)
    if _is_pi05_tac(cfg):
        _ensure_tactile_policy_features(cfg.policy, dataset.meta)
        runtime_policy_cfg = getattr(policy, "config", None)
        if runtime_policy_cfg is not None and runtime_policy_cfg is not cfg.policy:
            _ensure_tactile_policy_features(runtime_policy_cfg, dataset.meta)

    # --- VRAM 优化: 梯度检查点 + LoRA (GC 先于 LoRA, 确保在原始模型上启用) ---
    if custom_params.gradient_checkpointing:
        _enable_gradient_checkpointing(policy, is_main)
    if custom_params.use_lora:
        _apply_lora(policy, custom_params, is_main)

    # --- Loss 加权 (LingBot-VA 动作对齐模式: 降低 latent_loss 权重) ---
    _patch_loss_weights(policy, custom_params, is_main)

    accelerator.wait_for_everyone()

    # 10. 创建预处理器和后处理器 (归一化等)
    if is_main:
        logger.info("正在创建预处理器和后处理器...")
    preprocessor, postprocessor = _make_processors(cfg, dataset, device)

    # 11. 创建优化器和调度器
    from lerobot.optim.factory import make_optimizer_and_scheduler

    if is_main:
        logger.info("正在创建优化器和调度器...")
    optimizer, lr_scheduler = make_optimizer_and_scheduler(cfg, policy)

    # --- VRAM 优化: 8-bit AdamW (替换标准 AdamW 以减半优化器状态显存) ---
    if custom_params.use_8bit_optimizer:
        optimizer = _switch_to_8bit_optimizer(optimizer, is_main)
        # 重建 lr_scheduler (原 scheduler 绑定在旧 optimizer 上)
        if cfg.scheduler is not None:
            lr_scheduler = cfg.scheduler.build(optimizer, cfg.steps)

    # 12. 恢复 checkpoint (如需)
    from lerobot.common.train_utils import load_training_state

    initial_step = 0
    if cfg.resume:
        initial_step, optimizer, lr_scheduler = load_training_state(
            cfg.checkpoint_path, optimizer, lr_scheduler
        )
        if is_main:
            logger.info("从 step %d 恢复训练", initial_step)

    # 13. 打印训练信息
    if is_main:
        num_learnable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
        num_total = sum(p.numel() for p in policy.parameters())
        logger.info(colored("输出目录:", "yellow", attrs=["bold"]) + f" {cfg.output_dir}")
        logger.info(f"训练步数: {cfg.steps}")
        logger.info(f"数据集: {dataset.num_frames} 帧, {dataset.num_episodes} episodes")
        logger.info(f"有效批次大小: {cfg.batch_size} × {accelerator.num_processes} = {cfg.batch_size * accelerator.num_processes}")
        logger.info(f"可训练参数: {num_learnable} ({format_big_number(num_learnable)})")
        logger.info(f"总参数量: {num_total} ({format_big_number(num_total)})")

    # 14. Accelerator 准备 (包装模型/优化器/dataloader 以支持分布式)
    accelerator.wait_for_everyone()
    if val_dataloader is None:
        policy, optimizer, dataloader, lr_scheduler = accelerator.prepare(
            policy, optimizer, dataloader, lr_scheduler
        )
    else:
        policy, optimizer, dataloader, val_dataloader, lr_scheduler = accelerator.prepare(
            policy, optimizer, dataloader, val_dataloader, lr_scheduler
        )

    # 15. 启动训练循环
    run_training_loop(
        cfg=cfg,
        custom_params=custom_params,
        policy=policy,
        dataset=dataset,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        dataloader=dataloader,
        val_dataloader=val_dataloader,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        accelerator=accelerator,
        wandb_logger=wandb_logger,
        initial_step=initial_step,
    )

    # 16. 训练结束
    accelerator.wait_for_everyone()
    accelerator.end_training()
    if is_main:
        logger.info(colored("全部训练流程结束!", "green", attrs=["bold"]))


if __name__ == "__main__":
    main()
