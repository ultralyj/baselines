#!/usr/bin/env python

# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team. All rights reserved.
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

from typing import Any, Unpack

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from lerobot.utils.import_utils import require_package

from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import ActionSelectKwargs, PI05Policy, PI05Pytorch, make_att_2d_masks, pad_vector
from lerobot.policies.pretrained import PreTrainedPolicy
from .past_tactile_encoder import PastTactileEncoder

DEFAULT_TACTILE_HISTORY_KEYS = (
    "observation.tactile_history",
    "observation.tactile",
    "observation.tactile.values",
    "observation.tactile.data",
    "tactile_history",
    "tactile",
)

DEFAULT_TACTILE_LOW_KEYS = (
    "observation.tactile_low",
    "tactile_low",
)


class PI05TacPytorch(PI05Pytorch):
    """PI0.5 backbone with an extra tactile token prepended in suffix embeddings."""

    def __init__(
        self,
        config: PI05Config,
        rtc_processor=None,
        *,
        tactile_input_dim: int = 33,
        tactile_hidden_dim: int = 128,
        tactile_gru_layers: int = 1,
        tactile_dropout: float = 0.1,
        tactile_base_window: int = 20,
        tactile_num_branches: int = 4,
        tactile_interval_frames: int = 4,
        use_magnetic_tactile: bool = True,
        use_stiffness_head: bool = True,
        stiffness_dim: int = 6,
        use_tactile_reconstruction_loss: bool = False,
        tactile_reconstruction_axis_weight: float = 1.0,
        tactile_reconstruction_mag_weight: float = 0.5,
        tactile_reconstruction_spatial_weight: float = 0.3,
        tactile_reconstruction_delta_weight: float = 0.5,
        tactile_reconstruction_eps: float = 1e-6,
    ):
        super().__init__(config, rtc_processor=rtc_processor)

        self.use_magnetic_tactile = bool(use_magnetic_tactile)
        self.use_stiffness_head = bool(use_stiffness_head)
        self.stiffness_dim = int(stiffness_dim)
        self.use_tactile_reconstruction_loss = bool(use_tactile_reconstruction_loss)
        self.tactile_reconstruction_axis_weight = float(tactile_reconstruction_axis_weight)
        self.tactile_reconstruction_mag_weight = float(tactile_reconstruction_mag_weight)
        self.tactile_reconstruction_spatial_weight = float(tactile_reconstruction_spatial_weight)
        self.tactile_reconstruction_delta_weight = float(tactile_reconstruction_delta_weight)
        self.tactile_reconstruction_eps = float(tactile_reconstruction_eps)
        self.tactile_encoder = PastTactileEncoder(
            input_dim=tactile_input_dim,
            hidden_dim=tactile_hidden_dim,
            gru_layers=tactile_gru_layers,
            dropout=tactile_dropout,
            base_window=tactile_base_window,
            num_branches=tactile_num_branches,
            interval_frames=tactile_interval_frames,
        )
        self.tactile_proj = nn.Linear(self.tactile_encoder.hidden_dim, self.action_in_proj.out_features)
        self.tactile_rec_head = nn.Linear(self.tactile_encoder.hidden_dim, tactile_input_dim)
        self.tactile_delta_head = nn.Linear(self.tactile_encoder.hidden_dim, tactile_input_dim)
        self.stiffness_head = nn.Linear(self.action_out_proj.in_features, self.stiffness_dim)
        if not self.use_stiffness_head:
            self.stiffness_head.requires_grad_(False)
        if not self.use_magnetic_tactile:
            self.tactile_encoder.requires_grad_(False)
            self.tactile_proj.requires_grad_(False)
            self.tactile_rec_head.requires_grad_(False)
            self.tactile_delta_head.requires_grad_(False)

        self._cached_tactile_history: Tensor | None = None
        self._cached_tactile_low: Tensor | None = None

    def _set_tactile_history(self, tactile_history: Tensor, tactile_low: Tensor | None = None) -> None:
        if tactile_history.ndim != 3:
            raise ValueError(
                f"Expected tactile history shape (B, T, C), got {tuple(tactile_history.shape)}"
            )
        if tactile_low is not None:
            if tactile_low.ndim != 3:
                raise ValueError(f"Expected tactile_low shape (B, T, C), got {tuple(tactile_low.shape)}")
            if tactile_low.shape[0] != tactile_history.shape[0]:
                raise ValueError(
                    f"Batch size mismatch between tactile history ({tactile_history.shape[0]}) "
                    f"and tactile_low ({tactile_low.shape[0]})."
                )
        self._cached_tactile_history = tactile_history
        self._cached_tactile_low = tactile_low

    def _get_tactile_history(self, batch_size: int) -> Tensor:
        if self._cached_tactile_history is None:
            raise ValueError(
                "Tactile history is required for PI05TacPytorch. "
                "Pass tactile history through forward/sample_actions."
            )

        tactile_history = self._cached_tactile_history
        if tactile_history.shape[0] != batch_size:
            raise ValueError(
                f"Batch size mismatch between actions ({batch_size}) and tactile history "
                f"({tactile_history.shape[0]})."
            )
        return tactile_history

    def _get_tactile_low(self, batch_size: int) -> Tensor | None:
        tactile_low = self._cached_tactile_low
        if tactile_low is not None and tactile_low.shape[0] != batch_size:
            raise ValueError(
                f"Batch size mismatch between actions ({batch_size}) and tactile_low "
                f"({tactile_low.shape[0]})."
            )
        return tactile_low

    def _prepare_tactile_inputs(
        self, tactile_history: Tensor, tactile_low: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        encoder_param = next(self.tactile_encoder.parameters())
        if tactile_history.device != encoder_param.device:
            tactile_history = tactile_history.to(encoder_param.device)
        if tactile_history.dtype != encoder_param.dtype:
            tactile_history = tactile_history.to(dtype=encoder_param.dtype)

        if tactile_low is not None:
            if tactile_low.device != encoder_param.device:
                tactile_low = tactile_low.to(encoder_param.device)
            if tactile_low.dtype != encoder_param.dtype:
                tactile_low = tactile_low.to(dtype=encoder_param.dtype)

        return tactile_history, tactile_low

    def _encode_tactile_latent(self, tactile_history: Tensor, tactile_low: Tensor | None = None) -> Tensor:
        tactile_history, tactile_low = self._prepare_tactile_inputs(tactile_history, tactile_low)

        if tactile_low is not None:
            def tactile_encode_func(tac_hist, tac_low):
                return self.tactile_encoder(tac_hist, tactile_low=tac_low)["z_fused"]

            tactile_latent = self._apply_checkpoint(tactile_encode_func, tactile_history, tactile_low)
        else:
            def tactile_encode_func(tac_hist):
                return self.tactile_encoder(tac_hist)["z_fused"]

            tactile_latent = self._apply_checkpoint(tactile_encode_func, tactile_history)

        return tactile_latent

    def _encode_tactile_token(self, tactile_history: Tensor, tactile_low: Tensor | None = None) -> Tensor:
        tactile_token = self._encode_tactile_latent(tactile_history, tactile_low=tactile_low)

        if self.tactile_proj.weight.dtype == torch.float32:
            tactile_token = tactile_token.to(torch.float32)

        def tactile_proj_func(token):
            return self.tactile_proj(token)

        return self._apply_checkpoint(tactile_proj_func, tactile_token)

    def _predict_stiffness_from_suffix(self, suffix_out: Tensor) -> Tensor:
        if not self.use_stiffness_head:
            raise ValueError("Stiffness head is disabled.")
        if self.stiffness_head.weight.dtype == torch.float32:
            suffix_out = suffix_out.to(torch.float32)

        def stiffness_head_func(out):
            return self.stiffness_head(out)

        return self._apply_checkpoint(stiffness_head_func, suffix_out)

    def _reshape_tactile_points(self, tensor: Tensor) -> Tensor:
        if tensor.shape[-1] % 3 != 0:
            raise ValueError(
                "Tactile reconstruction expects channel dim to be a multiple of 3 "
                f"(x/y/z per point), got {tensor.shape[-1]}."
            )
        return tensor.reshape(tensor.shape[0], -1, 3)

    def tactile_reconstruction_loss(
        self,
        tactile_history: Tensor,
        tactile_low: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        if tactile_low is not None:
            source = tactile_low
        else:
            source = tactile_history

        if source.shape[1] < 1:
            raise ValueError("Expected tactile reconstruction source length T >= 1.")

        target_B = source[:, -1, :]
        if source.shape[1] >= 2:
            prev_B = source[:, -2, :]
        elif tactile_history.shape[1] >= 2:
            prev_B = tactile_history[:, -2, :]
        else:
            prev_B = torch.zeros_like(target_B)

        target_B = target_B.to(device=next(self.parameters()).device, dtype=torch.float32)
        prev_B = prev_B.to(device=target_B.device, dtype=torch.float32)

        tactile_latent = self._encode_tactile_latent(tactile_history, tactile_low=tactile_low)
        if self.tactile_rec_head.weight.dtype == torch.float32:
            tactile_latent = tactile_latent.to(torch.float32)

        def rec_head_func(latent):
            return self.tactile_rec_head(latent)

        def delta_head_func(latent):
            return self.tactile_delta_head(latent)

        pred_B = self._apply_checkpoint(rec_head_func, tactile_latent).to(torch.float32)
        pred_delta_B = self._apply_checkpoint(delta_head_func, tactile_latent).to(torch.float32)

        pred_B_pts = self._reshape_tactile_points(pred_B)
        pred_delta_pts = self._reshape_tactile_points(pred_delta_B)
        target_B_pts = self._reshape_tactile_points(target_B)
        prev_B_pts = self._reshape_tactile_points(prev_B)

        loss_axis = F.smooth_l1_loss(pred_B_pts, target_B_pts, reduction="none").mean(dim=(1, 2))

        pred_mag = torch.norm(pred_B_pts, dim=-1)
        target_mag = torch.norm(target_B_pts, dim=-1)
        loss_mag = F.smooth_l1_loss(pred_mag, target_mag, reduction="none").mean(dim=1)

        eps = self.tactile_reconstruction_eps
        pred_dist = pred_mag / (pred_mag.sum(dim=1, keepdim=True) + eps)
        target_dist = target_mag / (target_mag.sum(dim=1, keepdim=True) + eps)
        loss_spatial = F.smooth_l1_loss(pred_dist, target_dist, reduction="none").mean(dim=1)

        target_delta_pts = target_B_pts - prev_B_pts
        loss_delta = F.smooth_l1_loss(pred_delta_pts, target_delta_pts, reduction="none").mean(dim=(1, 2))

        loss = (
            self.tactile_reconstruction_axis_weight * loss_axis
            + self.tactile_reconstruction_mag_weight * loss_mag
            + self.tactile_reconstruction_spatial_weight * loss_spatial
            + self.tactile_reconstruction_delta_weight * loss_delta
        )

        loss_dict = {
            "loss_rec": loss.mean(),
            "loss_axis": loss_axis.mean(),
            "loss_mag": loss_mag.mean(),
            "loss_spatial": loss_spatial.mean(),
            "loss_delta": loss_delta.mean(),
        }

        return loss, loss_dict

    def embed_suffix(self, noisy_actions, timestep):
        """Embed tactile token + noisy_actions + timestep for Expert Gemma processing."""
        if not self.use_magnetic_tactile:
            return super().embed_suffix(noisy_actions, timestep)

        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = super().embed_suffix(
            noisy_actions, timestep
        )

        tactile_history = self._get_tactile_history(noisy_actions.shape[0])
        tactile_low = self._get_tactile_low(noisy_actions.shape[0])
        tactile_emb = self._encode_tactile_token(tactile_history, tactile_low=tactile_low)
        tactile_emb = tactile_emb.to(device=suffix_embs.device, dtype=suffix_embs.dtype)
        tactile_emb = tactile_emb[:, None, :]

        tactile_pad_mask = torch.ones(
            tactile_emb.shape[0],
            1,
            dtype=torch.bool,
            device=suffix_pad_masks.device,
        )
        tactile_att_mask = torch.ones(
            tactile_emb.shape[0],
            1,
            dtype=suffix_att_masks.dtype,
            device=suffix_att_masks.device,
        )

        suffix_embs = torch.cat([tactile_emb, suffix_embs], dim=1)
        suffix_pad_masks = torch.cat([tactile_pad_mask, suffix_pad_masks], dim=1)
        suffix_att_masks = torch.cat([tactile_att_mask, suffix_att_masks], dim=1)

        return suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond

    def forward(
        self,
        images,
        img_masks,
        tokens,
        masks,
        actions,
        tactile_history=None,
        tactile_low=None,
        noise=None,
        time=None,
        return_stiffness: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor | None]:
        if self.use_magnetic_tactile:
            if tactile_history is None:
                raise ValueError("tactile_history is required when use_magnetic_tactile=True.")
            self._set_tactile_history(tactile_history, tactile_low=tactile_low)

        try:
            if noise is None:
                noise = self.sample_noise(actions.shape, actions.device)

            if time is None:
                time = self.sample_time(actions.shape[0], actions.device)

            time_expanded = time[:, None, None]
            x_t = time_expanded * noise + (1 - time_expanded) * actions
            u_t = noise - actions

            prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, tokens, masks)
            suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(x_t, time)

            if (
                self.paligemma_with_expert.paligemma.model.language_model.layers[0].self_attn.q_proj.weight.dtype
                == torch.bfloat16
            ):
                suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
                prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

            pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
            att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

            att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
            position_ids = torch.cumsum(pad_masks, dim=1) - 1
            att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

            def forward_func(prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond):
                (_, suffix_out), _ = self.paligemma_with_expert.forward(
                    attention_mask=att_2d_masks_4d,
                    position_ids=position_ids,
                    past_key_values=None,
                    inputs_embeds=[prefix_embs, suffix_embs],
                    use_cache=False,
                    adarms_cond=[None, adarms_cond],
                )
                return suffix_out

            suffix_out = self._apply_checkpoint(
                forward_func, prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond
            )
            suffix_out = suffix_out[:, -self.config.chunk_size :]
            suffix_out = suffix_out.to(dtype=torch.float32)

            def action_out_proj_func(out):
                return self.action_out_proj(out)

            v_t = self._apply_checkpoint(action_out_proj_func, suffix_out)
            action_losses = F.mse_loss(u_t, v_t, reduction="none")
            stiffness_pred = None
            if return_stiffness and self.use_stiffness_head:
                stiffness_pred = self._predict_stiffness_from_suffix(suffix_out)
            if return_stiffness:
                return action_losses, stiffness_pred
            return action_losses
        finally:
            self._cached_tactile_history = None
            self._cached_tactile_low = None

    @torch.no_grad()
    def sample_actions(
        self,
        images,
        img_masks,
        tokens,
        masks,
        tactile_history=None,
        tactile_low=None,
        noise=None,
        num_steps=None,
        **kwargs: Unpack[ActionSelectKwargs],
    ) -> Tensor:
        if not self.use_magnetic_tactile:
            return super().sample_actions(
                images,
                img_masks,
                tokens,
                masks,
                noise=noise,
                num_steps=num_steps,
                **kwargs,
            )

        if tactile_history is None:
            raise ValueError("tactile_history is required when use_magnetic_tactile=True.")

        self._set_tactile_history(tactile_history, tactile_low=tactile_low)
        try:
            return super().sample_actions(
                images,
                img_masks,
                tokens,
                masks,
                noise=noise,
                num_steps=num_steps,
                **kwargs,
            )
        finally:
            self._cached_tactile_history = None
            self._cached_tactile_low = None

    @torch.no_grad()
    def predict_stiffness(
        self,
        images,
        img_masks,
        tokens,
        masks,
        actions,
        tactile_history=None,
        tactile_low=None,
    ) -> Tensor:
        if not self.use_stiffness_head:
            raise ValueError("Stiffness head is disabled.")

        if actions.shape[-1] < self.config.max_action_dim:
            actions = pad_vector(actions, self.config.max_action_dim)
        elif actions.shape[-1] > self.config.max_action_dim:
            actions = actions[..., : self.config.max_action_dim]

        if self.use_magnetic_tactile:
            if tactile_history is None:
                raise ValueError("tactile_history is required when use_magnetic_tactile=True.")
            self._set_tactile_history(tactile_history, tactile_low=tactile_low)

        try:
            time = torch.zeros(actions.shape[0], dtype=torch.float32, device=actions.device)
            prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, tokens, masks)
            suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(actions, time)

            if (
                self.paligemma_with_expert.paligemma.model.language_model.layers[0].self_attn.q_proj.weight.dtype
                == torch.bfloat16
            ):
                suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
                prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

            pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
            att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

            att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
            position_ids = torch.cumsum(pad_masks, dim=1) - 1
            att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

            (_, suffix_out), _ = self.paligemma_with_expert.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, suffix_embs],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
            )
            suffix_out = suffix_out[:, -self.config.chunk_size :]
            suffix_out = suffix_out.to(dtype=torch.float32)
            return self._predict_stiffness_from_suffix(suffix_out)
        finally:
            self._cached_tactile_history = None
            self._cached_tactile_low = None


class PI05TacPolicy(PI05Policy):
    """PI0.5 policy variant that injects tactile history in suffix tokens."""

    config_class = PI05Config
    name = "pi05_tac"

    def __init__(
        self,
        config: PI05Config,
        **kwargs,
    ):
        require_package("transformers", extra="pi")
        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        self.config = config

        self.tactile_history_keys = self._resolve_tactile_history_keys(kwargs)
        self.tactile_low_keys = self._resolve_tactile_low_keys(kwargs)
        self.use_magnetic_tactile = bool(kwargs.get("use_magnetic_tactile", True))
        self.use_stiffness_head = bool(kwargs.get("use_stiffness_head", True))
        self.stiffness_output_key = str(kwargs.get("stiffness_output_key", "observation.target_stiffness"))
        self.stiffness_dim = int(kwargs.get("stiffness_dim", 6))
        self.stiffness_loss_weight = float(kwargs.get("stiffness_loss_weight", 1.0))
        self.stiffness_translation_loss_weight = float(
            kwargs.get("stiffness_translation_loss_weight", 1.0)
        )
        self.stiffness_rotation_loss_weight = float(
            kwargs.get("stiffness_rotation_loss_weight", 1.0)
        )
        self.use_tactile_reconstruction_loss = bool(
            kwargs.get("use_tactile_reconstruction_loss", False)
        )
        self.tactile_reconstruction_loss_weight = float(
            kwargs.get("tactile_reconstruction_loss_weight", 1.0)
        )

        tactile_input_dim = int(kwargs.get("tactile_input_dim", 33))

        self.init_rtc_processor()
        self.model = PI05TacPytorch(
            config,
            rtc_processor=self.rtc_processor,
            tactile_input_dim=tactile_input_dim,
            tactile_hidden_dim=int(kwargs.get("tactile_hidden_dim", 128)),
            tactile_gru_layers=int(kwargs.get("tactile_gru_layers", 1)),
            tactile_dropout=float(kwargs.get("tactile_dropout", 0.1)),
            tactile_base_window=int(kwargs.get("tactile_base_window", 20)),
            tactile_num_branches=int(kwargs.get("tactile_num_branches", 4)),
            tactile_interval_frames=int(kwargs.get("tactile_interval_frames", 4)),
            use_magnetic_tactile=self.use_magnetic_tactile,
            use_stiffness_head=self.use_stiffness_head,
            stiffness_dim=self.stiffness_dim,
            use_tactile_reconstruction_loss=self.use_tactile_reconstruction_loss,
            tactile_reconstruction_axis_weight=float(
                kwargs.get("tactile_reconstruction_axis_weight", 1.0)
            ),
            tactile_reconstruction_mag_weight=float(
                kwargs.get("tactile_reconstruction_mag_weight", 0.5)
            ),
            tactile_reconstruction_spatial_weight=float(
                kwargs.get("tactile_reconstruction_spatial_weight", 0.3)
            ),
            tactile_reconstruction_delta_weight=float(
                kwargs.get("tactile_reconstruction_delta_weight", 0.5)
            ),
            tactile_reconstruction_eps=float(kwargs.get("tactile_reconstruction_eps", 1e-6)),
        )

        if config.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

        self.model.to(config.device)
        self.reset()

    @staticmethod
    def _resolve_tactile_history_keys(kwargs) -> list[str]:
        keys = kwargs.get("tactile_history_keys")
        if keys is None:
            key = kwargs.get("tactile_history_key")
            if key is not None:
                keys = [key]

        if keys is None:
            return list(DEFAULT_TACTILE_HISTORY_KEYS)

        if isinstance(keys, str):
            return [keys]

        return list(keys)

    @staticmethod
    def _resolve_tactile_low_keys(kwargs) -> list[str]:
        keys = kwargs.get("tactile_low_keys")
        if keys is None:
            key = kwargs.get("tactile_low_key")
            if key is not None:
                keys = [key]

        if keys is None:
            return list(DEFAULT_TACTILE_LOW_KEYS)

        if isinstance(keys, str):
            return [keys]

        return list(keys)

    def _preprocess_tactile_sequence(
        self,
        batch: dict[str, Tensor],
        keys: list[str],
        *,
        name: str,
        expected_dim: int,
        expected_steps: int | None = None,
    ) -> Tensor:
        tactile_sequence = None
        for key in keys:
            if key in batch:
                tactile_sequence = batch[key]
                break

        if tactile_sequence is None:
            raise ValueError(f"Missing {name} in batch. Expected one of keys: {keys}")

        device = next(self.parameters()).device
        tactile_sequence = tactile_sequence.to(device=device, dtype=torch.float32)

        if tactile_sequence.ndim == 2:
            tactile_sequence = tactile_sequence[:, None, :]

        if tactile_sequence.ndim != 3:
            raise ValueError(f"Expected {name} shape (B, T, C), got {tuple(tactile_sequence.shape)}")

        if expected_steps is not None and tactile_sequence.shape[1] != expected_steps:
            raise ValueError(
                f"Expected {name} horizon {expected_steps}, got {tactile_sequence.shape[1]}"
            )

        current_dim = tactile_sequence.shape[-1]
        if current_dim < expected_dim:
            tactile_sequence = F.pad(tactile_sequence, (0, expected_dim - current_dim))
        elif current_dim > expected_dim:
            tactile_sequence = tactile_sequence[..., :expected_dim]

        return tactile_sequence

    def _preprocess_tactile_history(self, batch: dict[str, Tensor]) -> Tensor:
        return self._preprocess_tactile_sequence(
            batch,
            self.tactile_history_keys,
            name="tactile history",
            expected_dim=self.model.tactile_encoder.input_dim,
        )

    def _preprocess_tactile_low(self, batch: dict[str, Tensor]) -> Tensor:
        return self._preprocess_tactile_sequence(
            batch,
            self.tactile_low_keys,
            name="tactile_low",
            expected_dim=self.model.tactile_encoder.input_dim,
        )

    def _preprocess_stiffness_target(
        self,
        batch: dict[str, Tensor],
        *,
        expected_steps: int | None = None,
    ) -> Tensor:
        if self.stiffness_output_key not in batch:
            raise ValueError(f"Missing stiffness target in batch: {self.stiffness_output_key!r}")

        device = next(self.parameters()).device
        stiffness = batch[self.stiffness_output_key].to(device=device, dtype=torch.float32)
        if stiffness.ndim == 2:
            stiffness = stiffness[:, None, :]
        if stiffness.ndim != 3:
            raise ValueError(
                f"Expected stiffness target shape (B, T, C), got {tuple(stiffness.shape)}"
            )
        if stiffness.shape[-1] != self.stiffness_dim:
            raise ValueError(
                f"Expected stiffness target dim {self.stiffness_dim}, got {stiffness.shape[-1]}"
            )
        if expected_steps is not None and stiffness.shape[1] != expected_steps:
            if stiffness.shape[1] == 1:
                stiffness = stiffness.expand(-1, expected_steps, -1)
            else:
                raise ValueError(
                    f"Expected stiffness target horizon {expected_steps}, got {stiffness.shape[1]}"
                )
        return stiffness

    def _compute_stiffness_loss(
        self,
        pred: Tensor,
        target: Tensor,
    ) -> tuple[Tensor, dict[str, Any]]:
        target = target.to(device=pred.device, dtype=pred.dtype)
        element_loss = F.mse_loss(pred, target, reduction="none")
        weighted_loss = element_loss.clone()
        weighted_loss[..., :3] *= self.stiffness_translation_loss_weight
        weighted_loss[..., 3:] *= self.stiffness_rotation_loss_weight

        per_sample_loss = weighted_loss.mean(dim=(1, 2))
        loss_dict = {
            "loss_stiffness": per_sample_loss.mean().item(),
            "loss_stiffness_trans": element_loss[..., :3].mean().item(),
            "loss_stiffness_rot": element_loss[..., 3:].mean().item(),
            "loss_stiffness_per_dim": element_loss.mean(dim=[0, 1]).detach().cpu().numpy().tolist(),
        }
        return per_sample_loss, loss_dict

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs: Unpack[ActionSelectKwargs]) -> Tensor:
        """Predict a chunk of actions given environment observations."""
        self.eval()

        images, img_masks = self._preprocess_images(batch)
        tokens, masks = batch[f"{OBS_LANGUAGE_TOKENS}"], batch[f"{OBS_LANGUAGE_ATTENTION_MASK}"]
        if self.use_magnetic_tactile:
            tactile_history = self._preprocess_tactile_history(batch)
            tactile_low = self._preprocess_tactile_low(batch)
            actions = self.model.sample_actions(
                images, img_masks, tokens, masks, tactile_history, tactile_low=tactile_low, **kwargs
            )
        else:
            actions = self.model.sample_actions(images, img_masks, tokens, masks, **kwargs)

        original_action_dim = self.config.output_features[ACTION].shape[0]
        actions = actions[:, :, :original_action_dim]

        return actions

    @torch.no_grad()
    def predict_stiffness_chunk(
        self, batch: dict[str, Tensor], **kwargs: Unpack[ActionSelectKwargs]
    ) -> Tensor:
        """Predict a chunk of normalized target stiffness values."""
        self.eval()
        if not self.use_stiffness_head:
            raise ValueError("Stiffness head is disabled.")

        images, img_masks = self._preprocess_images(batch)
        tokens, masks = batch[f"{OBS_LANGUAGE_TOKENS}"], batch[f"{OBS_LANGUAGE_ATTENTION_MASK}"]
        if self.use_magnetic_tactile:
            tactile_history = self._preprocess_tactile_history(batch)
            tactile_low = self._preprocess_tactile_low(batch)
            padded_actions = self.model.sample_actions(
                images, img_masks, tokens, masks, tactile_history, tactile_low=tactile_low, **kwargs
            )
            return self.model.predict_stiffness(
                images, img_masks, tokens, masks, padded_actions, tactile_history, tactile_low=tactile_low
            )

        padded_actions = self.model.sample_actions(images, img_masks, tokens, masks, **kwargs)
        return self.model.predict_stiffness(images, img_masks, tokens, masks, padded_actions)

    @torch.no_grad()
    def predict_action_and_stiffness_chunk(
        self, batch: dict[str, Tensor], **kwargs: Unpack[ActionSelectKwargs]
    ) -> tuple[Tensor, Tensor]:
        """Predict 7-dim control action and 6-dim normalized target stiffness chunks."""
        self.eval()
        if not self.use_stiffness_head:
            raise ValueError("Stiffness head is disabled.")

        images, img_masks = self._preprocess_images(batch)
        tokens, masks = batch[f"{OBS_LANGUAGE_TOKENS}"], batch[f"{OBS_LANGUAGE_ATTENTION_MASK}"]
        if self.use_magnetic_tactile:
            tactile_history = self._preprocess_tactile_history(batch)
            tactile_low = self._preprocess_tactile_low(batch)
            padded_actions = self.model.sample_actions(
                images, img_masks, tokens, masks, tactile_history, tactile_low=tactile_low, **kwargs
            )
            stiffness = self.model.predict_stiffness(
                images, img_masks, tokens, masks, padded_actions, tactile_history, tactile_low=tactile_low
            )
        else:
            padded_actions = self.model.sample_actions(images, img_masks, tokens, masks, **kwargs)
            stiffness = self.model.predict_stiffness(images, img_masks, tokens, masks, padded_actions)

        original_action_dim = self.config.output_features[ACTION].shape[0]
        actions = padded_actions[:, :, :original_action_dim]
        return actions, stiffness

    def forward(self, batch: dict[str, Tensor], reduction: str = "mean") -> tuple[Tensor, dict]:
        """Run the batch through the model and compute the loss for training."""
        images, img_masks = self._preprocess_images(batch)
        tokens, masks = batch[f"{OBS_LANGUAGE_TOKENS}"], batch[f"{OBS_LANGUAGE_ATTENTION_MASK}"]

        actions = self.prepare_action(batch)
        tactile_history = None
        tactile_low = None
        stiffness_pred = None

        if self.use_magnetic_tactile:
            tactile_history = self._preprocess_tactile_history(batch)
            tactile_low = self._preprocess_tactile_low(batch)
            model_output = self.model.forward(
                images,
                img_masks,
                tokens,
                masks,
                actions,
                tactile_history,
                tactile_low=tactile_low,
                return_stiffness=self.use_stiffness_head,
            )
        else:
            model_output = self.model.forward(
                images,
                img_masks,
                tokens,
                masks,
                actions,
                return_stiffness=self.use_stiffness_head,
            )

        if self.use_stiffness_head:
            losses, stiffness_pred = model_output
        else:
            losses = model_output

        original_action_dim = self.config.output_features[ACTION].shape[0]
        losses = losses[:, :, :original_action_dim]
        action_loss = losses.mean()

        loss_dict = {
            "loss_per_dim": losses.mean(dim=[0, 1]).detach().cpu().numpy().tolist(),
            "loss_action": action_loss.item(),
        }

        stiffness_per_sample_loss = None
        if self.use_stiffness_head:
            if stiffness_pred is None:
                raise RuntimeError("Stiffness head is enabled but the model did not return predictions.")
            stiffness_target = self._preprocess_stiffness_target(
                batch, expected_steps=stiffness_pred.shape[1]
            )
            stiffness_per_sample_loss, stiffness_loss_dict = self._compute_stiffness_loss(
                stiffness_pred, stiffness_target
            )
            weighted_stiffness_loss = self.stiffness_loss_weight * stiffness_per_sample_loss.mean()
            loss_dict.update(stiffness_loss_dict)
            loss_dict["loss_stiffness_weighted"] = weighted_stiffness_loss.item()

        rec_per_sample_loss = None
        if self.use_magnetic_tactile and self.use_tactile_reconstruction_loss:
            rec_per_sample_loss, rec_loss_dict = self.model.tactile_reconstruction_loss(
                tactile_history, tactile_low=tactile_low
            )
            weighted_rec_loss = self.tactile_reconstruction_loss_weight * rec_per_sample_loss.mean()
            loss_dict.update(
                {
                    "loss_rec": rec_loss_dict["loss_rec"].item(),
                    "loss_rec_weighted": weighted_rec_loss.item(),
                    "loss_rec_axis": rec_loss_dict["loss_axis"].item(),
                    "loss_rec_mag": rec_loss_dict["loss_mag"].item(),
                    "loss_rec_spatial": rec_loss_dict["loss_spatial"].item(),
                    "loss_rec_delta": rec_loss_dict["loss_delta"].item(),
                }
            )

        if reduction == "none":
            per_sample_loss = losses.mean(dim=(1, 2))
            if stiffness_per_sample_loss is not None:
                per_sample_loss = per_sample_loss + self.stiffness_loss_weight * stiffness_per_sample_loss
            if rec_per_sample_loss is not None:
                per_sample_loss = per_sample_loss + (
                    self.tactile_reconstruction_loss_weight * rec_per_sample_loss
                )
            loss_dict["loss"] = per_sample_loss.mean().item()
            return per_sample_loss, loss_dict

        loss = action_loss
        if stiffness_per_sample_loss is not None:
            loss = loss + self.stiffness_loss_weight * stiffness_per_sample_loss.mean()
        if rec_per_sample_loss is not None:
            loss = loss + self.tactile_reconstruction_loss_weight * rec_per_sample_loss.mean()
        loss_dict["loss"] = loss.item()
        return loss, loss_dict

    @classmethod
    def from_pretrained(cls, *args, strict: bool = False, **kwargs):
        """Default strict=False to allow loading PI0.5 checkpoints without tactile weights."""
        return super().from_pretrained(*args, strict=strict, **kwargs)

    def _get_default_peft_targets(self) -> dict[str, Any]:
        common_projections = (
            "tactile_proj|tactile_rec_head|tactile_delta_head|stiffness_head|"
            "action_in_proj|action_out_proj|time_mlp_in|time_mlp_out"
        )
        target_modules = rf"(.*\.gemma_expert\..*\.self_attn\.(q|v)_proj|model\.({common_projections}))"
        return {
            "target_modules": target_modules,
            "modules_to_save": [],
        }


__all__ = ["PI05TacPytorch", "PI05TacPolicy"]
