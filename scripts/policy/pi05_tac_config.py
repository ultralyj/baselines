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

from dataclasses import dataclass, field

from lerobot.configs import PreTrainedConfig
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from .modeling_pi05_tac import PI05TacPolicy as _BasePI05TacPolicy


@PreTrainedConfig.register_subclass("pi05_tac")
@dataclass
class PI05TacConfig(PI05Config):
    # Model-side tactile dimensions and ablation knobs.
    use_magnetic_tactile: bool = True
    tactile_num_sensors: int = 2
    tactile_source_points_per_sensor: int = 9
    tactile_axes_per_point: int = 3
    tactile_point_indices: list[int] = field(
        default_factory=lambda: [1, 3, 4, 5, 7]
    )
    tactile_input_dim: int = 30
    tactile_force_scale_N: float = 25.0
    tactile_input_clip: float = 1.1
    tactile_history_keys: list[str] = field(
        default_factory=lambda: [
            "observation.tactile_history",
            "observation.tactile",
            "observation.tactile.values",
            "observation.tactile.data",
            "tactile_history",
            "tactile",
        ]
    )
    tactile_low_keys: list[str] = field(
        default_factory=lambda: [
            "observation.tactile_low",
            "tactile_low",
        ]
    )

    tactile_hidden_dim: int = 128
    tactile_gru_layers: int = 1
    tactile_dropout: float = 0.1
    tactile_base_window: int = 10   # 20
    tactile_num_branches: int = 4
    tactile_interval_frames: int = 4

    # Dedicated stiffness target head. The dataset wrapper splits the raw 19-dim action into
    # 7-dim TCP-pose/gripper control and this 6-dim stiffness supervision target.
    use_stiffness_head: bool = True
    stiffness_output_key: str = "observation.target_stiffness"
    stiffness_action_prefix: str = "target_stiffness"
    stiffness_dim: int = 6
    raw_control_action_dim: int = 7
    control_action_dim: int = 10
    control_action_name_prefixes: list[str] = field(default_factory=lambda: ["target_tcp_pose."])
    control_action_names: list[str] = field(default_factory=lambda: ["target_gripper"])
    stiffness_loss_weight: float = 1.0
    stiffness_translation_loss_weight: float = 1.0
    stiffness_rotation_loss_weight: float = 1.0

    # Auxiliary tactile reconstruction loss.
    use_tactile_reconstruction_loss: bool = False
    tactile_reconstruction_loss_weight: float = 1.0
    tactile_reconstruction_axis_weight: float = 1.0
    tactile_reconstruction_mag_weight: float = 0.5
    tactile_reconstruction_spatial_weight: float = 0.3
    tactile_reconstruction_delta_weight: float = 0.5
    tactile_reconstruction_eps: float = 1e-6

    # Dataset-wrapper side options.
    tactile_dir: str | None = None
    tactile_file_pattern: str = "episode_{episode_index:06d}.npz"
    tactile_left_time_key: str = "time_s"
    tactile_right_time_key: str = "time_s"
    tactile_left_data_key: str = "distributed_force_left_N"
    tactile_right_data_key: str = "distributed_force_right_N"
    tactile_merge_mode: str = "concat"
    tactile_missing_policy: str = "error"  # "error" | "zeros"
    history_len: int = 100
    tactile_history_steps: int | None = None
    tactile_fps: float = 100.0
    tactile_low_history_len: int | None = None
    tactile_resample_mode: str = "nearest"  # keep explicit for future extensions
    tactile_scale: float = 1.0
    tactile_compute_stats: bool = True
    tactile_clamp_outliers: bool = True  # 裁剪 q01~q99 之外的奇异值, 防止梯度爆炸
    tactile_history_output_key: str = "observation.tactile_history"
    tactile_low_output_key: str = "observation.tactile_low"

    def __post_init__(self) -> None:
        super().__post_init__()

        if self.tactile_input_dim <= 0:
            raise ValueError(f"tactile_input_dim must be > 0, got {self.tactile_input_dim}")
        if self.stiffness_dim != 6:
            raise ValueError(f"stiffness_dim must be 6, got {self.stiffness_dim}")
        if self.raw_control_action_dim != 7:
            raise ValueError(
                "raw_control_action_dim must be 7 (TCP xyz + rotvec + gripper), "
                f"got {self.raw_control_action_dim}"
            )
        if self.control_action_dim != 10:
            raise ValueError(
                "control_action_dim must be 10 (TCP xyz + rotation_6d + gripper), "
                f"got {self.control_action_dim}"
            )
        if not self.stiffness_output_key.startswith("observation."):
            raise ValueError(
                "stiffness_output_key must start with 'observation.' so processors keep it in the batch. "
                f"Got {self.stiffness_output_key!r}."
            )
        if self.stiffness_loss_weight < 0:
            raise ValueError(f"stiffness_loss_weight must be >= 0, got {self.stiffness_loss_weight}")
        for name in ("stiffness_translation_loss_weight", "stiffness_rotation_loss_weight"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")

        if self.history_len <= 0:
            raise ValueError(f"history_len must be > 0, got {self.history_len}")
        if self.tactile_history_steps is None:
            self.tactile_history_steps = self.history_len
        elif self.tactile_history_steps <= 0:
            raise ValueError(f"tactile_history_steps must be > 0, got {self.tactile_history_steps}")
        else:
            self.history_len = self.tactile_history_steps
        if self.tactile_fps <= 0:
            raise ValueError(f"tactile_fps must be > 0, got {self.tactile_fps}")
        if self.tactile_low_history_len is not None and self.tactile_low_history_len <= 0:
            raise ValueError(
                f"tactile_low_history_len must be > 0, got {self.tactile_low_history_len}"
            )
        if self.tactile_reconstruction_loss_weight < 0:
            raise ValueError(
                "tactile_reconstruction_loss_weight must be >= 0, "
                f"got {self.tactile_reconstruction_loss_weight}"
            )
        for name in (
            "tactile_reconstruction_axis_weight",
            "tactile_reconstruction_mag_weight",
            "tactile_reconstruction_spatial_weight",
            "tactile_reconstruction_delta_weight",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        if self.tactile_reconstruction_eps <= 0:
            raise ValueError(
                f"tactile_reconstruction_eps must be > 0, got {self.tactile_reconstruction_eps}"
            )

        if self.tactile_merge_mode != "concat":
            raise ValueError(
                f"tactile_merge_mode must be 'concat' so left/right 30-dim streams stay as one 60-dim tensor. "
                f"Got {self.tactile_merge_mode}."
            )

        allowed_missing = {"error", "zeros"}
        if self.tactile_missing_policy not in allowed_missing:
            raise ValueError(
                f"Unsupported tactile_missing_policy={self.tactile_missing_policy}. "
                f"Choose one of {sorted(allowed_missing)}."
            )

        if self.tactile_resample_mode != "nearest":
            raise ValueError(
                f"Unsupported tactile_resample_mode={self.tactile_resample_mode}. "
                "Only 'nearest' is currently implemented."
            )

        if self.tactile_history_output_key not in self.tactile_history_keys:
            self.tactile_history_keys = [self.tactile_history_output_key, *self.tactile_history_keys]
        if self.tactile_low_output_key not in self.tactile_low_keys:
            self.tactile_low_keys = [self.tactile_low_output_key, *self.tactile_low_keys]


class PI05TacPolicy(_BasePI05TacPolicy):
    """Adapter that forwards tactile parameters from PI05TacConfig into base PI05TacPolicy kwargs."""

    config_class = PI05TacConfig
    name = "pi05_tac"

    def __init__(self, config: PI05TacConfig, **kwargs):
        tactile_kwargs = (
            "use_magnetic_tactile",
            "tactile_history_keys",
            "tactile_low_keys",
            "tactile_input_dim",
            "tactile_hidden_dim",
            "tactile_gru_layers",
            "tactile_dropout",
            "tactile_base_window",
            "tactile_num_branches",
            "tactile_interval_frames",
            "use_stiffness_head",
            "stiffness_output_key",
            "stiffness_dim",
            "stiffness_loss_weight",
            "stiffness_translation_loss_weight",
            "stiffness_rotation_loss_weight",
            "use_tactile_reconstruction_loss",
            "tactile_reconstruction_loss_weight",
            "tactile_reconstruction_axis_weight",
            "tactile_reconstruction_mag_weight",
            "tactile_reconstruction_spatial_weight",
            "tactile_reconstruction_delta_weight",
            "tactile_reconstruction_eps",
        )
        for key in tactile_kwargs:
            kwargs.setdefault(key, getattr(config, key))
        super().__init__(config=config, **kwargs)


__all__ = ["PI05TacConfig", "PI05TacPolicy"]
