"""Reference PyTorch prototype of the Q4-I2-DP 3:1 hybrid macro-block and weight-shared recurrent core."""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from q4_i2_dp.grid import param_int


class GatedLinearStateLayer(nn.Module):
    """Compact fixed-size gated linear recurrent state layer (DeltaNet-style reference)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj_v = nn.Linear(d_model, d_model, bias=False)
        self.proj_g = nn.Linear(d_model, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, prev_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gate = torch.sigmoid(self.proj_g(x))
        val = self.proj_v(x)
        state = (1.0 - gate) * prev_state + gate * val
        return self.norm(x + state), state


class SparseWindowAttentionLayer(nn.Module):
    """Local causal sparse attention layer (QSA-style reference)."""

    def __init__(self, d_model: int, window_size: int) -> None:
        super().__init__()
        self.window_size = window_size
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[1]
        d_model = x.shape[-1]
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = torch.matmul(q, k.mT) / math.sqrt(float(d_model))
        idx = torch.arange(seq_len, device=x.device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        mask = (diff < 0) | (diff >= self.window_size)
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        out = self.o_proj(torch.matmul(attn, v))
        return self.norm(x + out)


class HybridMacroBlock(nn.Module):
    """Grid-configured N:M hybrid macro-block (3x linear-state + 1x sparse-attention)."""

    def __init__(self, d_model: int, n_linear: int, n_sparse: int, window_size: int) -> None:
        super().__init__()
        self.linear_layers = nn.ModuleList([GatedLinearStateLayer(d_model) for _ in range(n_linear)])
        self.sparse_layers = nn.ModuleList([SparseWindowAttentionLayer(d_model, window_size) for _ in range(n_sparse)])

    def forward(self, x: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = x
        s = state
        for layer in self.linear_layers:
            h, s = layer(h, s)
        for layer in self.sparse_layers:
            h = layer(h)
        return h, s


class RecursiveHybridCoreModel(nn.Module):
    """Prelude + Weight-Shared Recurrent Core (K loops + Norm Growth Clamp) + Coda."""

    def __init__(self, grid: dict[str, Any]) -> None:
        super().__init__()
        d_model = param_int(grid, "d_model")
        n_lin = param_int(grid, "deltanet_layers_per_block")
        n_spa = param_int(grid, "qsa_layers_per_block")
        win = param_int(grid, "qsa_window_size")
        n_pre = param_int(grid, "prelude_macro_blocks")
        n_core = param_int(grid, "core_macro_blocks")
        n_coda = param_int(grid, "coda_macro_blocks")
        self.norm_cap = float(param_int(grid, "norm_growth_cap_x100")) / float(param_int(grid, "pct_divisor"))
        self.eps = 1.0 / float(param_int(grid, "eps_micro_divisor"))

        self.prelude = nn.ModuleList([HybridMacroBlock(d_model, n_lin, n_spa, win) for _ in range(n_pre)])
        self.shared_core = nn.ModuleList([HybridMacroBlock(d_model, n_lin, n_spa, win) for _ in range(n_core)])
        self.coda = nn.ModuleList([HybridMacroBlock(d_model, n_lin, n_spa, win) for _ in range(n_coda)])
        self.bridge_gate = nn.Linear(d_model, d_model, bias=False)
        self.out_head = nn.Linear(d_model, d_model, bias=False)

    def forward_with_telemetry(self, x: torch.Tensor, k_loops: int) -> tuple[torch.Tensor, dict[str, Any]]:
        h = x
        state = torch.zeros_like(x)
        for blk in self.prelude:
            h, state = blk(h, state)

        norm_ratios: list[float] = []
        state_divs: list[float] = []
        for _ in range(k_loops):
            h_prev = h
            s_prev = state
            h_in_norm = torch.linalg.vector_norm(h_prev, dim=-1, keepdim=True).clamp(min=self.eps)
            for blk in self.shared_core:
                h, state = blk(h, state)
            alpha = torch.sigmoid(self.bridge_gate(h))
            h = h_prev + alpha * (h - h_prev)
            h_out_norm = torch.linalg.vector_norm(h, dim=-1, keepdim=True).clamp(min=self.eps)
            ratio = h_out_norm / h_in_norm
            scale = torch.clamp(self.norm_cap / ratio, max=1.0)
            h = h * scale
            clamped_ratio = float((torch.linalg.vector_norm(h, dim=-1, keepdim=True) / h_in_norm).max().item())
            div_val = float(torch.linalg.vector_norm(state - s_prev, dim=-1).mean().item())
            norm_ratios.append(clamped_ratio)
            state_divs.append(div_val)

        for blk in self.coda:
            h, state = blk(h, state)
        logits = self.out_head(h)
        layers_per_macro = len(self.shared_core[0].linear_layers) + len(self.shared_core[0].sparse_layers)
        phys_layers = (len(self.prelude) + len(self.shared_core) + len(self.coda)) * layers_per_macro
        eff_layers = (len(self.prelude) + (len(self.shared_core) * k_loops) + len(self.coda)) * layers_per_macro
        return logits, {
            "physical_layers": phys_layers,
            "effective_layers": eff_layers,
            "max_norm_growth_ratio": max(norm_ratios) if norm_ratios else 1.0,
            "pass_state_divergences": state_divs,
        }


def quantize_w4a16_group(w: torch.Tensor, group_size: int, q_max: int, eps: float) -> torch.Tensor:
    """Simulated symmetric group-wise W4A16 weight quantization and dequantization."""
    out_dim, in_dim = w.shape
    n_groups = max(1, in_dim // group_size)
    usable = n_groups * group_size
    w_g = w[:, :usable].reshape(out_dim, n_groups, group_size)
    scales = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=eps) / float(q_max)
    q = torch.round(w_g / scales).clamp(min=-float(q_max), max=float(q_max))
    deq = (q * scales).reshape(out_dim, usable)
    if usable < in_dim:
        return torch.cat([deq, w[:, usable:]], dim=1)
    return deq


def verify_exp043_prefix_determinism(model: RecursiveHybridCoreModel, grid: dict[str, Any]) -> dict[str, Any]:
    """Verify exact 0.0 prefix logit drift when suffixes vary (EXP-043 causal invariance check)."""
    torch.manual_seed(param_int(grid, "random_seed"))
    d_model = param_int(grid, "d_model")
    seq_len = param_int(grid, "seq_len")
    pref_len = param_int(grid, "prefix_len")
    k_loops = param_int(grid, "k_max_loops")
    eps = 1.0 / float(param_int(grid, "eps_micro_divisor"))

    prefix = torch.randn(1, pref_len, d_model)
    suf_a = torch.randn(1, seq_len - pref_len, d_model)
    suf_b = torch.randn(1, seq_len - pref_len, d_model)
    x_a = torch.cat([prefix, suf_a], dim=1)
    x_b = torch.cat([prefix, suf_b], dim=1)
    model.eval()
    with torch.no_grad():
        out_a, tel_a = model.forward_with_telemetry(x_a, k_loops)
        out_b, _ = model.forward_with_telemetry(x_b, k_loops)
        max_diff = float((out_a[:, :pref_len, :] - out_b[:, :pref_len, :]).abs().max().item())
    return {
        "prefix_tokens_checked": pref_len,
        "k_loops_tested": k_loops,
        "max_abs_prefix_logit_diff": max_diff,
        "exp043_zero_drift_passed": max_diff == 0.0,
        "physical_layers": tel_a["physical_layers"],
        "effective_layers_at_k_max": tel_a["effective_layers"],
        "max_norm_growth_ratio": round(float(tel_a["max_norm_growth_ratio"]), param_int(grid, "round_digits")),
        "norm_growth_cap": model.norm_cap,
        "norm_cap_enforced": float(tel_a["max_norm_growth_ratio"]) <= model.norm_cap + eps,
    }
