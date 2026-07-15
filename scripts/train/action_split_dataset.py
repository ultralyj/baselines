#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
action_split_dataset.py
=======================
Action 拆分数据集包装器。

将 LeRobotDataset 的原始 19 维 action (6 TCP + 6 joints + 1 gripper + 6 stiffness)
拆分为 7 维控制 action (6 TCP + 1 gripper), 同时更新数据集元信息 (features 和 stats)
使策略和处理器能正确识别新的 action 维度。

与原始 TactileAugmentedDataset 相比:
- 去除触觉 npz 加载 (用户选择只用 observation.state 中的触觉)
- 去除 stiffness 拆分 (用户选择 7 维控制)
- 去除 PI05TacConfig 依赖, 改为纯参数传入
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets import make_dataset
from lerobot.utils.constants import ACTION, OBS_STATE

# 将 scripts/ 加入 sys.path 以导入 rotation_utils
_SCRIPTS_DIR = str(Path(__file__).parent.parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

logger = logging.getLogger(__name__)


def _slice_stat_value(value: Any, indices: list[int]) -> Any:
    """对统计量值按指定索引切片。

    统计量可能是 torch.Tensor, numpy.ndarray, list 或 tuple,
    需要根据类型进行对应的切片操作。

    Args:
        value: 统计量值 (Tensor / ndarray / list / tuple / 标量)
        indices: 要保留的维度索引列表

    Returns:
        切片后的统计量值, 类型与输入一致
    """
    max_idx = max(indices)
    if isinstance(value, torch.Tensor):
        if value.ndim > 0 and value.shape[0] > max_idx:
            return value[indices].clone()
        return value.clone()
    if isinstance(value, np.ndarray):
        if value.ndim > 0 and value.shape[0] > max_idx:
            return value[indices].copy()
        return value.copy()
    if isinstance(value, list) and len(value) > max_idx:
        return [value[i] for i in indices]
    if isinstance(value, tuple) and len(value) > max_idx:
        return tuple(value[i] for i in indices)
    return value


class ActionSplitDataset(Dataset):
    """包装 LeRobotDataset, 将 action 拆分为指定的控制维度。

    工作原理:
    1. 在 __init__ 中修改 dataset.meta 的 features 和 stats, 使 action 维度与目标一致
    2. 在 __getitem__ 中对返回的 action 张量按索引切片
    3. 其余字段 (observation.state, 图像等) 原样透传

    注意: 本类直接修改 base_dataset.meta 对象 (非深拷贝),
    因为 make_policy 和 make_pre_post_processors 需要读取修改后的 meta。
    """

    def __init__(
        self,
        base_dataset: Dataset,
        action_indices: list[int],
        action_names: list[str],
        state_indices: list[int] | None = None,
        state_names: list[str] | None = None,
        rotation_indices: list[int] | None = None,
    ) -> None:
        """
        Args:
            base_dataset: LeRobot 标准 make_dataset() 返回的数据集
            action_indices: 要保留的 action 维度索引 (如 [0,1,2,3,4,5,12])
            action_names: 对应的 action 名称列表 (如 ["target_tcp_pose.x", ..., "target_gripper"])
            state_indices: 要保留的 state 维度索引 (如 [6,7,8,9,10,11,12])
                None 表示不切片 state (保持原始维度)
            state_names: 对应的 state 名称列表, 仅在 state_indices 非 None 时使用
            rotation_indices: 7 维切片后, 旋转维度所在的索引列表 (如 [3,4,5])
                None 表示不做 6D 旋转转换
                非 None 时将 3D axis-angle 旋转扩展为 6D 连续表示, 维度 7->10
        """
        self.base_dataset = base_dataset
        self.action_indices = list(action_indices)
        self.action_names = list(action_names)
        self.state_indices = list(state_indices) if state_indices is not None else None
        self.state_names = list(state_names) if state_names is not None else None
        self.rotation_indices = list(rotation_indices) if rotation_indices is not None else None

        # 共享 base_dataset 的 meta 对象 (make_policy 和处理器需要读取)
        self.meta = base_dataset.meta
        self.episodes = getattr(base_dataset, "episodes", None)

        # 校验: action 索引数量与名称数量一致
        if len(self.action_indices) != len(self.action_names):
            raise ValueError(
                f"action_indices ({len(self.action_indices)}) 与 action_names "
                f"({len(self.action_names)}) 长度不一致"
            )

        # 校验: state 索引数量与名称数量一致
        if self.state_indices is not None and self.state_names is not None:
            if len(self.state_indices) != len(self.state_names):
                raise ValueError(
                    f"state_indices ({len(self.state_indices)}) 与 state_names "
                    f"({len(self.state_names)}) 长度不一致"
                )

        # 修改 meta 中的 action feature 定义和统计量
        self._update_action_feature()
        self._update_action_stats()

        # 修改 meta 中的 state feature 定义和统计量 (可选)
        if self.state_indices is not None:
            self._update_state_feature()
            self._update_state_stats()

        # 6D 旋转转换: 将 3D axis-angle 扩展为 6D 连续表示 (维度 7->10)
        if self.rotation_indices is not None:
            self._convert_rotation_feature(ACTION, self.action_names)
            self._convert_rotation_stats(ACTION, self.action_indices)
            if self.state_indices is not None:
                self._convert_rotation_feature(OBS_STATE, self.state_names)
                self._convert_rotation_stats(OBS_STATE, self.state_indices)

        logger.info(
            "ActionSplitDataset 初始化完成: action 维度=%d, 索引=%s, state 维度=%s, rotation=%s",
            len(self.action_indices),
            self.action_indices,
            len(self.state_indices) if self.state_indices is not None else "未切片",
            self.rotation_indices is not None,
        )

    def _update_action_feature(self) -> None:
        """更新 meta.info.features["action"] 的 shape 和 names。

        make_policy 通过 dataset_to_policy_features(ds_meta.features) 自动推导
        策略的 output_features, 因此修改 features["action"] 的 shape 后,
        策略会自动使用新的 action 维度。

        注意: meta.info 是 DatasetInfo 对象 (非字典), features 是其属性。
        """
        features = self.meta.info.features  # DatasetInfo.features 是字典
        original_shape = features.get(ACTION, {}).get("shape", "?")

        features[ACTION] = {
            "dtype": "float32",
            "shape": (len(self.action_indices),),
            "names": list(self.action_names),
        }
        logger.info(
            "action feature 已更新: shape %s -> %s",
            original_shape,
            features[ACTION]["shape"],
        )

    def _update_action_stats(self) -> None:
        """更新 meta.stats["action"] 的各项统计量, 按索引切片。

        归一化处理器 (normalizer) 使用这些统计量对 action 进行归一化,
        如果不切片, 维度不匹配会导致错误。
        """
        stats = getattr(self.meta, "stats", None)
        if not stats or ACTION not in stats:
            logger.warning("数据集无 action 统计量, 跳过 stats 切片")
            return

        action_stats = stats[ACTION]
        stats[ACTION] = {
            stat_name: _slice_stat_value(stat_value, self.action_indices)
            for stat_name, stat_value in action_stats.items()
        }
        logger.info("action stats 已按索引 %s 切片", self.action_indices)

    def _update_state_feature(self) -> None:
        """更新 meta.info.features["observation.state"] 的 shape 和 names。

        使策略和归一化器使用切片后的 state 维度。
        """
        features = self.meta.info.features
        original_shape = features.get(OBS_STATE, {}).get("shape", "?")

        features[OBS_STATE] = {
            "dtype": "float32",
            "shape": (len(self.state_indices),),
            "names": list(self.state_names),
        }
        logger.info(
            "state feature 已更新: shape %s -> %s",
            original_shape,
            features[OBS_STATE]["shape"],
        )

    def _update_state_stats(self) -> None:
        """更新 meta.stats["observation.state"] 的各项统计量, 按索引切片。"""
        stats = getattr(self.meta, "stats", None)
        if not stats or OBS_STATE not in stats:
            logger.warning("数据集无 observation.state 统计量, 跳过 stats 切片")
            return

        state_stats = stats[OBS_STATE]
        stats[OBS_STATE] = {
            stat_name: _slice_stat_value(stat_value, self.state_indices)
            for stat_name, stat_value in state_stats.items()
        }
        logger.info("state stats 已按索引 %s 切片", self.state_indices)

    # ------------------------------------------------------------------
    # 6D 旋转转换方法
    # ------------------------------------------------------------------

    def _convert_rotation_feature(self, key: str, names: list[str]) -> None:
        """将 feature 定义从 7D 更新为 10D (3D 旋转 -> 6D 连续表示)。

        在 7 维名称列表中, 将 rotation_indices 指定的 3 个旋转名称
        替换为 6 个 "rotation_6d.N" 名称, shape 从 (7,) 变为 (10,)。

        Args:
            key: "action" 或 "observation.state"
            names: 7 维名称列表 (如 ["tcp_pose.x", ..., "tcp_pose.rz", "gripper.pos"])
        """
        features = self.meta.info.features
        rot_start = min(self.rotation_indices)  # 3
        rot_end = max(self.rotation_indices) + 1  # 6

        # 校验 rotation_indices 连续
        expected = list(range(rot_start, rot_end))
        if sorted(self.rotation_indices) != expected:
            raise ValueError(
                f"rotation_indices 必须连续, 得到 {self.rotation_indices}, 期望 {expected}"
            )

        rotation_6d_names = [f"rotation_6d.{i}" for i in range(6)]
        new_names = names[:rot_start] + rotation_6d_names + names[rot_end:]

        old_shape = features.get(key, {}).get("shape", "?")
        features[key] = {
            "dtype": "float32",
            "shape": (len(new_names),),
            "names": new_names,
        }
        logger.info(
            "%s feature 已转换为 10D (6D 旋转): shape %s -> %s",
            key, old_shape, features[key]["shape"],
        )

    def _convert_rotation_stats(self, key: str, original_indices: list[int]) -> None:
        """重新计算含 6D 旋转的统计量。

        从原始数据集采样, 提取旋转 3D, 转换为 6D, 计算统计量,
        然后重组为 10 维统计量: [old[:3], rot_6d_stats(6), old[6:7]]。

        Args:
            key: "action" 或 "observation.state"
            original_indices: 原始数据集中该特征的完整索引列表
                (如 action_indices=[0,1,2,3,4,5,12] 或 state_indices=[6,...,12])
        """
        from rotation_utils import axis_angle_to_6d

        stats = getattr(self.meta, "stats", None)
        if not stats or key not in stats:
            logger.warning("数据集无 %s 统计量, 跳过旋转 stats 转换", key)
            return

        old_stats = stats[key]  # 7-dim stats

        # 映射 rotation_indices (7-dim 中的位置) 到原始数据集索引
        rot_original_indices = [original_indices[i] for i in self.rotation_indices]

        # 直接从 parquet 读取原始数据 (跳过 __getitem__ 的图像解码, 快 ~1000x)
        # hf_dataset 是 HuggingFace Dataset, with_format(None) 返回原始 numpy 数据
        try:
            hf_ds = self.base_dataset.hf_dataset.with_format(None)
            all_data = np.array(hf_ds[key], dtype=np.float32)  # (N, original_dim)
            rot_3d_all = torch.from_numpy(all_data[:, rot_original_indices])  # (N, 3)
        except Exception as exc:
            logger.warning(
                "无法通过 hf_dataset 读取 %s 数据 (%s), 回退到逐帧采样", key, exc,
            )
            n_frames = len(self.base_dataset)
            sample_size = min(n_frames, 10000)
            sample_indices = np.linspace(0, n_frames - 1, sample_size, dtype=int)
            rot_3d_list = []
            for idx in sample_indices:
                item = self.base_dataset[idx]
                data = item.get(key)
                if data is not None:
                    rot_3d = data[..., rot_original_indices]  # (..., 3)
                    rot_3d_list.append(rot_3d.reshape(-1, 3))
            if not rot_3d_list:
                logger.warning("无法从数据集采样 %s 旋转数据, 跳过", key)
                return
            rot_3d_all = torch.cat(rot_3d_list, dim=0)  # (N, 3)

        rot_6d_all = axis_angle_to_6d(rot_3d_all)   # (N, 6)
        rot_6d_np = rot_6d_all.numpy()

        # 计算 6D 旋转的统计量
        rot_stats = {
            "min": rot_6d_np.min(axis=0),
            "max": rot_6d_np.max(axis=0),
            "mean": rot_6d_np.mean(axis=0),
            "std": rot_6d_np.std(axis=0),
            "q01": np.quantile(rot_6d_np, 0.01, axis=0),
            "q10": np.quantile(rot_6d_np, 0.10, axis=0),
            "q50": np.quantile(rot_6d_np, 0.50, axis=0),
            "q90": np.quantile(rot_6d_np, 0.90, axis=0),
            "q99": np.quantile(rot_6d_np, 0.99, axis=0),
        }

        # 重组 10-dim 统计量: [old[:rot_start], rot_6d_stats(6), old[rot_end:7]]
        rot_start = min(self.rotation_indices)  # 3
        rot_end = max(self.rotation_indices) + 1  # 6
        before_idx = list(range(rot_start))  # [0, 1, 2]
        after_idx = list(range(rot_end, 7))  # [6]

        new_stats = {}
        for stat_name, old_val in old_stats.items():
            if stat_name == "count":
                new_stats[stat_name] = old_val
                continue

            if isinstance(old_val, np.ndarray):
                before = old_val[before_idx]
                after = old_val[after_idx]
                middle = rot_stats.get(stat_name, np.zeros(6))
                new_stats[stat_name] = np.concatenate([before, middle, after])
            elif isinstance(old_val, torch.Tensor):
                before = old_val[before_idx]
                after = old_val[after_idx]
                middle = torch.from_numpy(rot_stats.get(stat_name, np.zeros(6))).to(old_val.dtype)
                new_stats[stat_name] = torch.cat([before, middle, after])
            else:
                new_stats[stat_name] = old_val

        stats[key] = new_stats
        logger.info("%s stats 已转换为 10D (含 6D 旋转)", key)

    def _expand_rotation(self, tensor: torch.Tensor) -> torch.Tensor:
        """将 7D 张量中的 3D 旋转扩展为 6D, 输出 10D。

        输入: (..., 7), rotation_indices 指定哪 3 个维度是旋转
        输出: (..., 10)

        布局: [pos(3), rot_6d(6), gripper(1)]
        """
        from rotation_utils import axis_angle_to_6d

        rot_start = min(self.rotation_indices)  # 3
        rot_end = max(self.rotation_indices) + 1  # 6
        before_idx = list(range(rot_start))  # [0, 1, 2]
        after_idx = list(range(rot_end, 7))  # [6]

        rot_3d = tensor[..., self.rotation_indices]  # (..., 3)
        rot_6d = axis_angle_to_6d(rot_3d)            # (..., 6)

        return torch.cat([
            tensor[..., before_idx],
            rot_6d,
            tensor[..., after_idx],
        ], dim=-1)  # (..., 10)

    def __len__(self) -> int:
        """数据集总帧数。"""
        return len(self.base_dataset)

    @property
    def num_frames(self) -> int:
        """数据集总帧数 (代理属性)。"""
        return self.base_dataset.num_frames

    @property
    def num_episodes(self) -> int:
        """数据集总 episode 数 (代理属性)。"""
        return self.base_dataset.num_episodes

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """获取一个样本, 并对 action 按索引切片。

        Args:
            idx: 样本索引

        Returns:
            包含 observation.state, observation.images.*, action 等键的字典,
            其中 action 已被切片为目标控制维度
        """
        item = self.base_dataset[idx]

        # 对 action 按索引切片
        raw_action = item.get(ACTION)
        if raw_action is not None:
            sliced_action = raw_action[..., self.action_indices]
            if self.rotation_indices is not None:
                sliced_action = self._expand_rotation(sliced_action)
            item[ACTION] = sliced_action

        # 对 observation.state 按索引切片 (可选)
        if self.state_indices is not None:
            raw_state = item.get(OBS_STATE)
            if raw_state is not None:
                sliced_state = raw_state[..., self.state_indices]
                if self.rotation_indices is not None:
                    sliced_state = self._expand_rotation(sliced_state)
                item[OBS_STATE] = sliced_state

        return item

    def __getattr__(self, name: str) -> Any:
        """将未定义的属性访问代理到 base_dataset。

        这确保了 camera_keys, hf_dataset, root 等属性都能正常访问。
        注意: __getattr__ 只在常规属性查找失败时调用。
        """
        return getattr(self.base_dataset, name)


def make_action_split_dataset(
    cfg: TrainPipelineConfig,
    action_indices: list[int],
    action_names: list[str],
    state_indices: list[int] | None = None,
    state_names: list[str] | None = None,
    rotation_indices: list[int] | None = None,
) -> ActionSplitDataset:
    """创建带 action (和可选 state) 拆分的 LeRobot 数据集。

    1. 调用 LeRobot 标准 make_dataset() 创建基础数据集 (含 delta_timestamps, 图像变换等)
    2. 用 ActionSplitDataset 包装, 拆分 action 维度, 可选拆分 state 维度
    3. 可选将 3D axis-angle 旋转扩展为 6D 连续表示

    Args:
        cfg: LeRobot TrainPipelineConfig (含 dataset 和 policy 配置)
        action_indices: 要保留的 action 维度索引
        action_names: 对应的 action 名称列表
        state_indices: 要保留的 state 维度索引 (None = 不切片)
        state_names: 对应的 state 名称列表 (仅 state_indices 非 None 时使用)
        rotation_indices: 7 维切片后旋转维度的索引 (如 [3,4,5])
            None = 不做 6D 旋转转换

    Returns:
        ActionSplitDataset 实例
    """
    logger.info("正在创建基础 LeRobot 数据集...")
    base_dataset = make_dataset(cfg)
    logger.info(
        "基础数据集创建完成: %d episodes, %d frames",
        base_dataset.num_episodes,
        base_dataset.num_frames,
    )

    return ActionSplitDataset(
        base_dataset=base_dataset,
        action_indices=action_indices,
        action_names=action_names,
        state_indices=state_indices,
        state_names=state_names,
        rotation_indices=rotation_indices,
    )
