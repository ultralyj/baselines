"""
Past tactile encoder with parameterized multi-scale GRU memory and FiLM fusion.

Architecture:
1) Branch 0 is the base branch: take up to `base_window` recent frames (stride=1).
2) Other branches keep the same target token count (`base_window`), but sample
   with larger temporal stride to encode lower-frequency trends.
3) No padding is used. If history is short, branches run on naturally shorter
   sequences.
4) Each branch reports `valid_ratio = actual_tokens / base_window`.
5) FiLM gate logits are biased by `log(valid_ratio)`, so immature low-frequency
   branches are down-weighted early and recover automatically later.
"""

from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor, nn


class _TemporalGRUBranch(nn.Module):
    """One temporal branch that summarizes a strided suffix without padding."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        *,
        base_window: int,
        frame_stride: int,
        num_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if base_window < 1:
            raise ValueError(f"base_window must be >= 1, got {base_window}")
        if frame_stride < 1:
            raise ValueError(f"frame_stride must be >= 1, got {frame_stride}")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.base_window = int(base_window)
        self.frame_stride = int(frame_stride)

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def _slice_strided_suffix(self, x: Tensor) -> Tensor:
        t = x.shape[1]
        idx_desc = torch.arange(
            t - 1,
            -1,
            -self.frame_stride,
            device=x.device,
            dtype=torch.long,
        )
        if idx_desc.numel() > self.base_window:
            idx_desc = idx_desc[: self.base_window]
        idx = torch.flip(idx_desc, dims=[0])  # Keep chronological order.
        return x.index_select(dim=1, index=idx)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        if x.ndim != 3:
            raise ValueError(f"Expected x shape (B, T, C), got {tuple(x.shape)}")
        if x.shape[-1] != self.input_dim:
            raise ValueError(f"Expected channel dim {self.input_dim}, got {x.shape[-1]}")

        x_win = self._slice_strided_suffix(x)
        _, h_n = self.gru(x_win)
        z = h_n[-1]  # (B, hidden_dim)
        actual_tokens = float(x_win.shape[1])
        valid_ratio = x.new_full((x.shape[0],), actual_tokens / float(self.base_window))
        return self.proj(z), valid_ratio


class _MultiScaleFiLMFusion(nn.Module):
    """
    Fuse branch features into one FiLM modulation.

    Each scale predicts gamma/beta from its branch embedding.
    A dynamic gate predicts per-sample scale weights and blends all sets.
    Gate logits are maturity-aware via valid-ratio log bias.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_scales: int,
        *,
        dropout: float = 0.1,
        valid_ratio_eps: float = 1e-4,
    ) -> None:
        super().__init__()
        if num_scales < 1:
            raise ValueError(f"num_scales must be >= 1, got {num_scales}")
        if valid_ratio_eps <= 0:
            raise ValueError(f"valid_ratio_eps must be > 0, got {valid_ratio_eps}")

        self.hidden_dim = hidden_dim
        self.num_scales = num_scales
        self.valid_ratio_eps = float(valid_ratio_eps)

        self.scale_to_film = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim * 2),
                )
                for _ in range(self.num_scales)
            ]
        )

        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * self.num_scales, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.num_scales),
        )

        self.norm = nn.LayerNorm(hidden_dim)
        self.out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, z_base: Tensor, z_scales: list[Tensor], valid_ratios: Tensor) -> Dict[str, Tensor]:
        if len(z_scales) != self.num_scales:
            raise ValueError(f"Expected {self.num_scales} scale features, got {len(z_scales)}")
        if z_base.ndim != 2 or z_base.shape[-1] != self.hidden_dim:
            raise ValueError(f"Expected z_base shape (B, {self.hidden_dim}), got {tuple(z_base.shape)}")
        if valid_ratios.shape != (z_base.shape[0], self.num_scales):
            raise ValueError(
                f"Expected valid_ratios shape {(z_base.shape[0], self.num_scales)}, got {tuple(valid_ratios.shape)}"
            )

        for idx, z in enumerate(z_scales):
            if z.shape != z_base.shape:
                raise ValueError(f"Scale {idx} shape mismatch: {tuple(z.shape)} vs {tuple(z_base.shape)}")

        stacked = torch.stack(z_scales, dim=1)  # (B, S, H)
        gate_in = stacked.reshape(z_base.shape[0], -1)  # (B, S*H)
        scale_logits = self.gate(gate_in)  # (B, S)
        valid_bias = torch.log(valid_ratios.clamp_min(self.valid_ratio_eps))  # (B, S)
        scale_logits = scale_logits + valid_bias
        scale_weights = torch.softmax(scale_logits, dim=-1)  # (B, S)

        gammas: list[Tensor] = []
        betas: list[Tensor] = []
        for idx, head in enumerate(self.scale_to_film):
            film = head(z_scales[idx])  # (B, 2H)
            gamma_delta, beta = torch.chunk(film, chunks=2, dim=-1)
            gammas.append(gamma_delta)
            betas.append(beta)

        gamma_stack = torch.stack(gammas, dim=1)  # (B, S, H)
        beta_stack = torch.stack(betas, dim=1)  # (B, S, H)
        w = scale_weights[:, :, None]  # (B, S, 1)

        gamma_delta = (w * gamma_stack).sum(dim=1)  # (B, H)
        beta = (w * beta_stack).sum(dim=1)  # (B, H)

        gamma = 1.0 + gamma_delta
        z = self.norm(gamma * z_base + beta)
        z = z + self.out(z)

        return {
            "z_fused": z,
            "gamma": gamma,
            "beta": beta,
            "scale_weights": scale_weights,
            "scale_logits": scale_logits,
        }


class PastTactileEncoder(nn.Module):
    """
    Multi-timescale encoder for tactile history.

    Input:
        x: (B, T, C)
    Output dict:
        tactile_token: (B, hidden_dim)
        z_current: current-frame token before FiLM
        z_scale_{i}: branch features
        scale_weights: (B, num_branches)
        scale_valid_ratios: (B, num_branches)
        gamma, beta: final blended FiLM parameters
    """

    def __init__(
        self,
        input_dim: int = 33,
        hidden_dim: int = 128,
        *,
        gru_layers: int = 1,
        dropout: float = 0.1,
        base_window: int = 20,
        num_branches: int = 4,
        interval_frames: int = 4,
        valid_ratio_eps: float = 1e-4,
    ) -> None:
        super().__init__()
        if base_window < 1:
            raise ValueError(f"base_window must be >= 1, got {base_window}")
        if num_branches < 1:
            raise ValueError(f"num_branches must be >= 1, got {num_branches}")
        if interval_frames < 0:
            raise ValueError(f"interval_frames must be >= 0, got {interval_frames}")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.base_window = int(base_window)
        self.num_branches = int(num_branches)
        self.interval_frames = int(interval_frames)
        self.branch_strides = [1 + i * self.interval_frames for i in range(self.num_branches)] # can modify

        self.current_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        self.scale_grus = nn.ModuleList(
            [
                _TemporalGRUBranch(
                    input_dim=input_dim,
                    hidden_dim=hidden_dim,
                    base_window=self.base_window,
                    frame_stride=stride,
                    num_layers=gru_layers,
                    dropout=dropout,
                )
                for stride in self.branch_strides
            ]
        )

        self.film_fusion = _MultiScaleFiLMFusion(
            hidden_dim=hidden_dim,
            num_scales=self.num_branches,
            dropout=dropout,
            valid_ratio_eps=valid_ratio_eps,
        )

    def forward(self, x: Tensor, tactile_low: Tensor | None = None) -> Dict[str, Tensor]:
        if x.ndim != 3:
            raise ValueError(f"Expected x shape (B, T, C), got {tuple(x.shape)}")
        if x.shape[1] < 1:
            raise ValueError("Expected sequence length T >= 1.")
        if x.shape[-1] != self.input_dim:
            raise ValueError(f"Expected channel dim {self.input_dim}, got {x.shape[-1]}")

        current_source = x
        if tactile_low is not None:
            if tactile_low.ndim != 3:
                raise ValueError(f"Expected tactile_low shape (B, T, C), got {tuple(tactile_low.shape)}")
            if tactile_low.shape[0] != x.shape[0]:
                raise ValueError(
                    f"Batch size mismatch between tactile history ({x.shape[0]}) "
                    f"and tactile_low ({tactile_low.shape[0]})."
                )
            if tactile_low.shape[1] < 1:
                raise ValueError("Expected tactile_low sequence length T >= 1.")
            if tactile_low.shape[-1] != self.input_dim:
                raise ValueError(f"Expected tactile_low channel dim {self.input_dim}, got {tactile_low.shape[-1]}")
            current_source = tactile_low

        x_last = current_source[:, -1, :]  # (B, C)
        z_current = self.current_encoder(x_last)  # (B, H)

        z_scales: list[Tensor] = []
        valid_ratios: list[Tensor] = []
        for branch in self.scale_grus:
            z_scale, valid_ratio = branch(x)
            z_scales.append(z_scale)
            valid_ratios.append(valid_ratio)

        scale_valid_ratios = torch.stack(valid_ratios, dim=1)  # (B, S)

        fused = self.film_fusion(
            z_base=z_current,
            z_scales=z_scales,
            valid_ratios=scale_valid_ratios,
        )

        out: Dict[str, Tensor] = {
            "tactile_token": fused["z_fused"],
            "z_fused": fused["z_fused"],
            "z_current": z_current,
            "scale_valid_ratios": scale_valid_ratios,
            "scale_weights": fused["scale_weights"],
            "scale_logits": fused["scale_logits"],
            "gamma": fused["gamma"],
            "beta": fused["beta"],
        }

        for idx, z_scale in enumerate(z_scales):
            out[f"z_scale_{idx}"] = z_scale

        # Keep legacy names for compatibility when branches exist.
        legacy_names = ["z_fast", "z_med", "z_slow", "z_very_slow"]
        for idx, name in enumerate(legacy_names):
            if idx < len(z_scales):
                out[name] = z_scales[idx]

        return out


def _minimal_test() -> None:
    torch.manual_seed(7)
    bsz, t, c = 4, 120, 33
    model = PastTactileEncoder(
        input_dim=c,
        hidden_dim=128,
        gru_layers=1,
        dropout=0.1,
        base_window=20,
        num_branches=4,
        interval_frames=4,
    )
    x = torch.randn(bsz, t, c)
    tactile_low = x[:, ::10, :]
    out = model(x, tactile_low=tactile_low)

    assert out["tactile_token"].shape == (bsz, 128)
    assert out["scale_weights"].shape == (bsz, model.num_branches)
    assert out["scale_valid_ratios"].shape == (bsz, model.num_branches)
    assert torch.all(out["scale_valid_ratios"] <= 1.0 + 1e-6)
    assert torch.allclose(out["scale_weights"].sum(dim=-1), torch.ones(bsz), atol=1e-6)

    # Early short-history stage: low-frequency branches should have lower valid ratios.
    x_short = torch.randn(bsz, 8, c)
    out_short = model(x_short)
    ratios = out_short["scale_valid_ratios"][0]
    assert torch.all(ratios[1:] <= ratios[:-1] + 1e-6)

    loss = out["tactile_token"].pow(2).mean()
    loss.backward()
    print("past_tactile_encoder minimal test passed.")


if __name__ == "__main__":
    _minimal_test()
