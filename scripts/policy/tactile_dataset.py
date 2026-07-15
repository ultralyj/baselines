#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets import make_dataset
from lerobot.utils.constants import ACTION

from .pi05_tac_config import PI05TacConfig


def _to_python_scalar(value: Any) -> float | int:
    if isinstance(value, torch.Tensor):
        return value.item()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)) and len(value) == 1:
        return _to_python_scalar(value[0])
    return value


class TactileAugmentedDataset(Dataset):
    """Wrap LeRobotDataset and inject 60-dim tactile history and low-rate current tactile tensors."""

    def __init__(self, base_dataset: Dataset, policy_cfg: PI05TacConfig):
        self.base_dataset = base_dataset
        self.policy_cfg = policy_cfg

        self.meta = base_dataset.meta
        self.episodes = getattr(base_dataset, "episodes", None)

        if not hasattr(base_dataset, "root"):
            raise AttributeError("Base dataset has no 'root' attribute; cannot resolve tactile directory.")

        self.dataset_root = Path(base_dataset.root)
        tactile_dir = policy_cfg.tactile_dir if policy_cfg.tactile_dir else str(self.dataset_root / "tactile")
        self.tactile_dir = Path(tactile_dir)
        self.tactile_file_pattern = policy_cfg.tactile_file_pattern
        self.robot_fps = float(self.meta.fps)

        self.tactile_fps = float(policy_cfg.tactile_fps)
        self.history_steps = int(policy_cfg.history_len)
        self.low_history_steps = int(
            policy_cfg.tactile_low_history_len
            or max(1, round(self.history_steps * self.robot_fps / self.tactile_fps))
        )
        self.history_key = policy_cfg.tactile_history_output_key
        self.low_key = policy_cfg.tactile_low_output_key   # 10HZ tactile
        self.stiffness_key = policy_cfg.stiffness_output_key
        self.control_action_indices, self.stiffness_action_indices = self._resolve_action_splits()

        self._episode_tactile_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._augment_meta_with_action_and_stiffness_features()
        self._augment_meta_with_action_and_stiffness_stats()
        if self.policy_cfg.use_magnetic_tactile:
            self._augment_meta_with_tactile_features()
            if self.policy_cfg.tactile_compute_stats:
                self._augment_meta_with_tactile_stats()
        self._episode_end_timestamps = self._build_episode_end_timestamps()

        # 预计算触觉裁剪边界 (q01/q99), 用于 __getitem__ 中裁剪奇异值
        self._tactile_clamp_low: np.ndarray | None = None
        self._tactile_clamp_high: np.ndarray | None = None
        if self.policy_cfg.use_magnetic_tactile and self.policy_cfg.tactile_clamp_outliers:
            self._prepare_tactile_clamp_bounds()

        if self.policy_cfg.use_magnetic_tactile:
            logging.info(
                "Using tactile wrapper: dir=%s history_len=%d low_history_len=%d dim=%d stats=%s",
                self.tactile_dir,
                self.history_steps,
                self.low_history_steps,
                self.policy_cfg.tactile_input_dim,
                "computed" if self.policy_cfg.tactile_compute_stats else "disabled",
            )
        else:
            logging.info("Magnetic tactile disabled; wrapper will only split action/stiffness targets.")
        logging.info(
            "Using action split: %s dim=%d, %s dim=%d",
            ACTION,
            len(self.control_action_indices),
            self.stiffness_key,
            len(self.stiffness_action_indices),
        )

    @staticmethod
    def _tactile_feature(shape: tuple[int, int]) -> dict[str, Any]:
        return {
            "dtype": "float32",
            "shape": shape,
            "names": ["time", "tactile_dim"],
        }

    @staticmethod
    def _vector_feature(names: list[str]) -> dict[str, Any]:
        return {
            "dtype": "float32",
            "shape": (len(names),),
            "names": names,
        }

    @staticmethod
    def _slice_stat_value(value: Any, indices: list[int], original_dim: int) -> Any:
        if isinstance(value, torch.Tensor):
            if value.ndim > 0 and value.shape[0] == original_dim:
                return value[indices].clone()
            return value.clone()
        if isinstance(value, np.ndarray):
            if value.ndim > 0 and value.shape[0] == original_dim:
                return value[indices].copy()
            return value.copy()
        if isinstance(value, list) and len(value) == original_dim:
            return [value[index] for index in indices]
        if isinstance(value, tuple) and len(value) == original_dim:
            return tuple(value[index] for index in indices)
        return value

    def _resolve_action_splits(self) -> tuple[list[int], list[int]]:
        action_feature = self.meta.info.features.get(ACTION)
        if action_feature is None:
            raise KeyError(f"Dataset feature {ACTION!r} is required for action/stiffness splitting.")

        action_names = action_feature.get("names")
        if action_names is None:
            raise ValueError(f"Dataset feature {ACTION!r} must define names to split stiffness targets.")

        control_indices = [
            idx
            for idx, name in enumerate(action_names)
            if any(name.startswith(prefix) for prefix in self.policy_cfg.control_action_name_prefixes)
            or name in self.policy_cfg.control_action_names
        ]
        stiffness_prefix = f"{self.policy_cfg.stiffness_action_prefix}."
        stiffness_indices = [
            idx for idx, name in enumerate(action_names) if name.startswith(stiffness_prefix)
        ]

        if len(control_indices) != self.policy_cfg.control_action_dim:
            raise ValueError(
                f"Expected {self.policy_cfg.control_action_dim} control action dims from "
                f"prefixes={self.policy_cfg.control_action_name_prefixes} and "
                f"names={self.policy_cfg.control_action_names}, got {len(control_indices)}: "
                f"{[action_names[idx] for idx in control_indices]}"
            )
        if len(stiffness_indices) != self.policy_cfg.stiffness_dim:
            raise ValueError(
                f"Expected {self.policy_cfg.stiffness_dim} stiffness dims with prefix "
                f"{self.policy_cfg.stiffness_action_prefix!r}, got {len(stiffness_indices)}: "
                f"{[action_names[idx] for idx in stiffness_indices]}"
            )

        return control_indices, stiffness_indices

    def _augment_meta_with_action_and_stiffness_features(self) -> None:
        features = self.meta.info.features
        action_feature = features[ACTION]
        action_names = list(action_feature["names"])

        control_names = [action_names[index] for index in self.control_action_indices]
        stiffness_names = [action_names[index] for index in self.stiffness_action_indices]

        features[ACTION] = self._vector_feature(control_names)
        features[self.stiffness_key] = self._vector_feature(stiffness_names)

    def _augment_meta_with_action_and_stiffness_stats(self) -> None:
        stats = getattr(self.meta, "stats", None)
        if not stats or ACTION not in stats:
            logging.warning("No action stats found; action/stiffness stats will not be split.")
            return

        action_stats = stats[ACTION]
        original_dim = max([*self.control_action_indices, *self.stiffness_action_indices]) + 1

        stats[ACTION] = {
            stat_name: self._slice_stat_value(stat_value, self.control_action_indices, original_dim)
            for stat_name, stat_value in action_stats.items()
        }
        stats[self.stiffness_key] = {
            stat_name: self._slice_stat_value(stat_value, self.stiffness_action_indices, original_dim)
            for stat_name, stat_value in action_stats.items()
        }

    def _augment_meta_with_tactile_features(self) -> None:
        """Expose tactile tensors through dataset.meta so policy/processors can persist them."""
        features = self.meta.info.features
        feature_specs = {
            self.history_key: self._tactile_feature(
                (self.history_steps, self.policy_cfg.tactile_input_dim)
            ),
            self.low_key: self._tactile_feature(
                (self.low_history_steps, self.policy_cfg.tactile_input_dim)
            ),
        }

        for key, spec in feature_specs.items():
            existing = features.get(key)
            if existing is not None and tuple(existing.get("shape", ())) != tuple(spec["shape"]):
                logging.warning(
                    "Overriding tactile meta feature %s shape from %s to %s",
                    key,
                    existing.get("shape"),
                    spec["shape"],
                )
            features[key] = spec

    def _episode_indices_for_stats(self) -> list[int]:
        if self.episodes is not None:
            return [int(ep_idx) for ep_idx in self.episodes]

        episodes = getattr(self.meta, "episodes", None)
        if episodes is None:
            return []

        return [
            int(_to_python_scalar(episodes[idx]["episode_index"]))
            for idx in range(len(episodes))
        ]

    @staticmethod
    def _make_tactile_stats(values: np.ndarray) -> dict[str, torch.Tensor]:
        if values.ndim != 2:
            raise ValueError(f"Expected tactile stats input shape (N, C), got {values.shape}")

        values = values.astype(np.float32, copy=False)
        return {
            "mean": torch.from_numpy(values.mean(axis=0).astype(np.float32, copy=False)),
            "std": torch.from_numpy(values.std(axis=0).astype(np.float32, copy=False)),
            "min": torch.from_numpy(values.min(axis=0).astype(np.float32, copy=False)),
            "max": torch.from_numpy(values.max(axis=0).astype(np.float32, copy=False)),
            "q01": torch.from_numpy(np.quantile(values, 0.01, axis=0).astype(np.float32, copy=False)),
            "q10": torch.from_numpy(np.quantile(values, 0.10, axis=0).astype(np.float32, copy=False)),
            "q90": torch.from_numpy(np.quantile(values, 0.90, axis=0).astype(np.float32, copy=False)),
            "q99": torch.from_numpy(np.quantile(values, 0.99, axis=0).astype(np.float32, copy=False)),
        }

    def _augment_meta_with_tactile_stats(self) -> None:
        episode_indices = self._episode_indices_for_stats()
        if not episode_indices:
            logging.warning("No episode indices found; tactile stats will not be computed.")
            return

        episode_values = []
        for episode_index in episode_indices:
            _, values = self._load_episode_tactile(episode_index)
            episode_values.append(values)

        all_values = np.concatenate(episode_values, axis=0)
        stats = self._make_tactile_stats(all_values)

        if getattr(self.meta, "stats", None) is None:
            self.meta.stats = {}
        for key in (self.history_key, self.low_key):
            self.meta.stats[key] = {stat_name: stat_value.clone() for stat_name, stat_value in stats.items()}

        logging.info(
            "Computed tactile stats over %d episodes and %d tactile samples.",
            len(episode_indices),
            all_values.shape[0],
        )

    def _prepare_tactile_clamp_bounds(self) -> None:
        """从已计算的触觉统计量中提取 q01/q99 作为裁剪边界。

        某些触觉列在 q99 之外存在稀疏奇异值 (传感器噪声/接触尖峰),
        归一化后会被映射到极端值导致梯度爆炸。
        用 q01/q99 裁剪原始数据可将所有值限制在正常范围内。
        """
        stats = getattr(self.meta, "stats", {}) or {}
        tactile_stats = stats.get(self.history_key)
        if tactile_stats is None:
            logging.warning("tactile_clamp_outliers=True 但触觉统计量未计算, 跳过裁剪")
            return
        q01 = tactile_stats.get("q01")
        q99 = tactile_stats.get("q99")
        if q01 is None or q99 is None:
            logging.warning("触觉统计量中缺少 q01/q99, 跳过裁剪")
            return
        self._tactile_clamp_low = q01.numpy().astype(np.float32)
        self._tactile_clamp_high = q99.numpy().astype(np.float32)
        logging.info(
            "触觉裁剪边界: q01=[%.4f, %.4f], q99=[%.4f, %.4f]",
            float(self._tactile_clamp_low.min()),
            float(self._tactile_clamp_low.max()),
            float(self._tactile_clamp_high.min()),
            float(self._tactile_clamp_high.max()),
        )

    def __len__(self) -> int:
        return len(self.base_dataset)

    @property
    def num_frames(self) -> int:
        return self.base_dataset.num_frames

    @property
    def num_episodes(self) -> int:
        return self.base_dataset.num_episodes

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base_dataset, name)

    def _build_episode_end_timestamps(self) -> dict[int, float]:
        bounds: dict[int, float] = {}
        episodes = getattr(self.meta, "episodes", None)
        if episodes is None:
            return bounds
        for idx in range(len(episodes)):
            ep = episodes[idx]
            ep_idx = int(_to_python_scalar(ep["episode_index"]))
            from_index = int(_to_python_scalar(ep["dataset_from_index"]))
            to_index = int(_to_python_scalar(ep["dataset_to_index"]))
            episode_len = max(1, to_index - from_index)
            bounds[ep_idx] = (episode_len - 1) / self.robot_fps
        return bounds

    def _resolve_tactile_file(self, episode_index: int) -> Path:
        filename = self.tactile_file_pattern.format(episode_index=episode_index)
        return self.tactile_dir / filename

    @staticmethod
    def _truncate_to_shared_len(timestamps: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = min(int(timestamps.shape[0]), int(values.shape[0]))
        if n <= 0:
            raise ValueError("Empty tactile stream after truncation.")
        return timestamps[:n], values[:n]

    @staticmethod
    def _flatten_tactile_values(values: np.ndarray) -> np.ndarray:
        if values.ndim == 3:
            return values.reshape(values.shape[0], -1)
        if values.ndim == 2:
            return values
        raise ValueError(f"Unsupported tactile value shape: {values.shape}")

    @staticmethod
    def _resolve_npz_key(
        npz: np.lib.npyio.NpzFile,
        preferred_key: str,
        fallback_keys: tuple[str, ...],
    ) -> str | None:
        for key in (preferred_key, *fallback_keys):
            if key in npz:
                return key
        return None

    def _tactile_time_fallback_keys(self, preferred_key: str) -> tuple[str, ...]:
        candidates = ("time_s", "t_left", "t_right", "timestamp_monotonic_s")
        return tuple(key for key in candidates if key != preferred_key)

    def _tactile_data_fallback_keys(self, preferred_key: str, *, side: str) -> tuple[str, ...]:
        if side == "left":
            candidates = ("distributed_force_left_N", "data_left", "resultant_force_left_N")
        elif side == "right":
            candidates = ("distributed_force_right_N", "data_right", "resultant_force_right_N")
        else:
            raise ValueError(f"Unsupported tactile side: {side}")
        return tuple(key for key in candidates if key != preferred_key)

    def _extract_stream(
        self,
        npz: np.lib.npyio.NpzFile,
        *,
        time_key: str,
        data_key: str,
        side: str,
        episode_index: int,
        fpath: Path,
    ) -> tuple[np.ndarray, np.ndarray]:
        resolved_time_key = self._resolve_npz_key(
            npz, time_key, self._tactile_time_fallback_keys(time_key)
        )
        resolved_data_key = self._resolve_npz_key(
            npz, data_key, self._tactile_data_fallback_keys(data_key, side=side)
        )
        if resolved_time_key is None or resolved_data_key is None:
            raise KeyError(
                f"Missing tactile keys in {fpath} for episode {episode_index}: "
                f"required ({time_key}, {data_key}), available {list(npz.keys())}"
            )

        timestamps = np.asarray(npz[resolved_time_key], dtype=np.float64).reshape(-1)
        values = np.asarray(npz[resolved_data_key], dtype=np.float32)
        values = self._flatten_tactile_values(values)
        timestamps, values = self._truncate_to_shared_len(timestamps, values)

        finite_mask = np.isfinite(timestamps) & np.isfinite(values).all(axis=1)
        if not finite_mask.any():
            raise ValueError(f"No finite tactile rows in {fpath} for episode {episode_index}.")

        return timestamps[finite_mask], values[finite_mask]

    def _load_episode_tactile(self, episode_index: int) -> tuple[np.ndarray, np.ndarray]:
        fpath = self._resolve_tactile_file(episode_index)
        if not fpath.is_file():
            if self.policy_cfg.tactile_missing_policy == "zeros":
                zeros = np.zeros((1, self.policy_cfg.tactile_input_dim), dtype=np.float32)
                return np.array([0.0], dtype=np.float64), zeros
            raise FileNotFoundError(f"Tactile file not found for episode {episode_index}: {fpath}")

        with np.load(fpath, allow_pickle=True) as npz:
            left_t, left_x = self._extract_stream(
                npz,
                time_key=self.policy_cfg.tactile_left_time_key,
                data_key=self.policy_cfg.tactile_left_data_key,
                side="left",
                episode_index=episode_index,
                fpath=fpath,
            )
            right_t, right_x = self._extract_stream(
                npz,
                time_key=self.policy_cfg.tactile_right_time_key,
                data_key=self.policy_cfg.tactile_right_data_key,
                side="right",
                episode_index=episode_index,
                fpath=fpath,
            )

        n = min(left_t.shape[0], right_t.shape[0], left_x.shape[0], right_x.shape[0])
        if n <= 0:
            raise ValueError(f"No shared tactile samples for episode {episode_index} in {fpath}")

        timestamps = 0.5 * (left_t[:n] + right_t[:n])
        values = np.concatenate([left_x[:n], right_x[:n]], axis=-1)

        order = np.argsort(timestamps, kind="mergesort")
        timestamps = timestamps[order]
        values = values[order]

        if float(self.policy_cfg.tactile_scale) != 1.0:
            values = values * float(self.policy_cfg.tactile_scale)

        values = values.astype(np.float32, copy=False)
        expected_dim = self.policy_cfg.tactile_input_dim
        if values.shape[-1] != expected_dim:
            raise ValueError(
                f"Tactile dim mismatch for episode {episode_index}: got {values.shape[-1]}, "
                f"expected {expected_dim}. Check tactile_input_dim and tactile npz fields."
            )

        return timestamps.astype(np.float64, copy=False), values

    def _get_episode_tactile(self, episode_index: int) -> tuple[np.ndarray, np.ndarray]:
        if episode_index not in self._episode_tactile_cache:
            self._episode_tactile_cache[episode_index] = self._load_episode_tactile(episode_index)
        return self._episode_tactile_cache[episode_index]

    @staticmethod
    def _sample_nearest(
        timestamps: np.ndarray,
        values: np.ndarray,
        query_times: np.ndarray,
    ) -> np.ndarray:
        if timestamps.ndim != 1:
            raise ValueError(f"timestamps must be 1D, got shape {timestamps.shape}")
        if values.ndim != 2:
            raise ValueError(f"values must be 2D, got shape {values.shape}")
        if timestamps.shape[0] != values.shape[0]:
            raise ValueError(
                f"timestamps/value length mismatch: {timestamps.shape[0]} vs {values.shape[0]}"
            )
        if timestamps.shape[0] == 0:
            raise ValueError("Cannot sample from empty tactile stream.")

        clipped_q = np.clip(query_times, timestamps[0], timestamps[-1])
        right_idx = np.searchsorted(timestamps, clipped_q, side="left")
        right_idx = np.clip(right_idx, 0, timestamps.shape[0] - 1)
        left_idx = np.clip(right_idx - 1, 0, timestamps.shape[0] - 1)

        choose_left = np.abs(clipped_q - timestamps[left_idx]) <= np.abs(timestamps[right_idx] - clipped_q)
        nearest_idx = np.where(choose_left, left_idx, right_idx)
        return values[nearest_idx]

    def _make_query_times(
        self,
        current_ts: float,
        episode_end_ts: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        history_offsets = (
            np.arange(self.history_steps, dtype=np.float64) - (self.history_steps - 1)
        ) / self.tactile_fps
        low_offsets = (
            np.arange(self.low_history_steps, dtype=np.float64) - (self.low_history_steps - 1)
        ) / self.robot_fps

        history_q = np.clip(current_ts + history_offsets, 0.0, episode_end_ts)
        tactile_low_q = np.clip(current_ts + low_offsets, 0.0, episode_end_ts)
        return history_q, tactile_low_q

    def _validate_output_dim(self, name: str, value: np.ndarray, expected_dim: int) -> None:
        if value.shape[-1] != expected_dim:
            raise ValueError(f"{name} dim mismatch: got {value.shape[-1]}, expected {expected_dim}")

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.base_dataset[idx]

        raw_action = item.get(ACTION)
        if raw_action is not None:
            item[self.stiffness_key] = raw_action[..., self.stiffness_action_indices]
            item[ACTION] = raw_action[..., self.control_action_indices]

        episode_index = int(_to_python_scalar(item["episode_index"]))
        current_ts = float(_to_python_scalar(item["timestamp"]))
        episode_end_ts = self._episode_end_timestamps.get(episode_index, current_ts)

        if self.policy_cfg.use_magnetic_tactile:
            tactile_ts, tactile_values = self._get_episode_tactile(episode_index)
            history_q, tactile_low_q = self._make_query_times(current_ts, episode_end_ts)

            tactile_history = self._sample_nearest(tactile_ts, tactile_values, history_q)
            tactile_low = self._sample_nearest(tactile_ts, tactile_values, tactile_low_q)

            # 裁剪 q01~q99 之外的奇异值, 防止归一化后产生极端值导致梯度爆炸
            if self._tactile_clamp_low is not None:
                tactile_history = np.clip(
                    tactile_history, self._tactile_clamp_low, self._tactile_clamp_high
                )
                tactile_low = np.clip(
                    tactile_low, self._tactile_clamp_low, self._tactile_clamp_high
                )

            self._validate_output_dim(self.history_key, tactile_history, self.policy_cfg.tactile_input_dim)
            self._validate_output_dim(self.low_key, tactile_low, self.policy_cfg.tactile_input_dim)

            item[self.history_key] = torch.from_numpy(tactile_history.astype(np.float32, copy=False))
            item[self.low_key] = torch.from_numpy(tactile_low.astype(np.float32, copy=False))
        return item


def make_dataset_tac(cfg: TrainPipelineConfig) -> Dataset:
    """Create a LeRobot dataset and optionally augment each item with tactile tensors."""
    if not isinstance(cfg.policy, PI05TacConfig):
        raise TypeError(
            "make_dataset_tac expects cfg.policy to be PI05TacConfig (policy.type='pi05_tac'). "
            f"Got policy type={type(cfg.policy).__name__}."
        )

    base_dataset = make_dataset(cfg)
    return TactileAugmentedDataset(base_dataset=base_dataset, policy_cfg=cfg.policy)


__all__ = ["TactileAugmentedDataset", "make_dataset_tac"]
