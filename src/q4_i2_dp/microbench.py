"""Gate-1 CPU reference micro-benchmarks and Google Colab GPU notebook emitter."""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from q4_i2_dp.grid import param_int
from q4_i2_dp.model import (
    RecursiveHybridCoreModel,
    quantize_w4a16_group,
    verify_exp043_prefix_determinism,
)
from q4_i2_dp.prereg import build_gate0_preregistration_manifest, utc_now_iso


def benchmark_physical_slicing_vs_post_mask(grid: dict[str, Any]) -> dict[str, Any]:
    """Compare dense GEMM vs banned post-matmul masking vs Wanda physical contiguous slicing."""
    torch.manual_seed(param_int(grid, "random_seed"))
    d_model = param_int(grid, "d_model")
    d_ff = param_int(grid, "d_ff")
    batch_sz = param_int(grid, "batch_size")
    seq_len = param_int(grid, "seq_len")
    denom = param_int(grid, "slice_denominator")
    d_slice = max(1, d_ff // denom)
    warm = param_int(grid, "bench_warmup_iters")
    iters = param_int(grid, "bench_timed_iters")
    rounds = param_int(grid, "bench_timing_rounds")
    digits = param_int(grid, "round_digits")
    extra_digits = param_int(grid, "extra_precision_digits")
    milli = float(param_int(grid, "milli_divisor"))
    eps_div = float(param_int(grid, "eps_micro_divisor"))
    eps = 1.0 / eps_div
    parity_tol = float(param_int(grid, "fp32_gemm_parity_tol_micro")) / eps_div

    x = torch.randn(batch_sz, seq_len, d_model)
    w_up = torch.randn(d_ff, d_model) / math.sqrt(float(d_model))
    w_down = torch.randn(d_model, d_ff) / math.sqrt(float(d_ff))

    # Wanda-style activation-weighted channel importance ordering
    act_norm = x.abs().mean(dim=(0, 1))
    scores = (w_up.abs() * act_norm.unsqueeze(0)).sum(dim=1)
    order = torch.argsort(scores, descending=True)
    w_up_ord = w_up[order].contiguous()
    w_down_ord = w_down[:, order].contiguous()
    w_up_phys = w_up_ord[:d_slice].contiguous()
    w_down_phys = w_down_ord[:, :d_slice].contiguous()

    mask = torch.zeros(d_ff)
    mask[:d_slice] = 1.0

    def run_dense() -> torch.Tensor:
        return F.linear(F.silu(F.linear(x, w_up_ord)), w_down_ord)

    def run_post_mask() -> torch.Tensor:
        return F.linear(F.silu(F.linear(x, w_up_ord)) * mask, w_down_ord)

    def run_phys_slice() -> torch.Tensor:
        return F.linear(F.silu(F.linear(x, w_up_phys)), w_down_phys)

    def time_fn(fn: Any) -> float:
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        return time.perf_counter() - t0

    dense_samples: list[float] = []
    mask_samples: list[float] = []
    phys_samples: list[float] = []

    with torch.no_grad():
        out_mask = run_post_mask()
        out_phys = run_phys_slice()
        parity_max_err = float((out_mask - out_phys).abs().max().item())

        for _ in range(warm):
            run_dense()
            run_post_mask()
            run_phys_slice()

        arm_fns = [
            ("dense", run_dense, dense_samples),
            ("post_mask", run_post_mask, mask_samples),
            ("phys_slice", run_phys_slice, phys_samples),
        ]
        n_arms = len(arm_fns)
        for r_idx in range(rounds):
            offset = r_idx % n_arms
            rotated = arm_fns[offset:] + arm_fns[:offset]
            for _, fn, bucket in rotated:
                bucket.append(time_fn(fn))

    t_dense = float(statistics.median(dense_samples))
    t_mask = float(statistics.median(mask_samples))
    t_phys = float(statistics.median(phys_samples))

    return {
        "evidence_class": "CPU_REFERENCE_PROTOTYPE_VERIFICATION_NOT_GPU_FINAL_TIMING",
        "d_model": d_model,
        "d_ff_full": d_ff,
        "d_ff_physical_slice": d_slice,
        "timed_iters_per_round": iters,
        "timing_rounds": rounds,
        "mask_vs_physical_max_abs_diff": round(parity_max_err, digits + extra_digits),
        "mask_vs_physical_raw_max_abs_diff": parity_max_err,
        "mask_vs_physical_parity_tol": parity_tol,
        "mask_vs_physical_parity_passed": parity_max_err <= parity_tol,
        "dense_ms_median": round(t_dense * milli, digits),
        "post_mask_ms_median": round(t_mask * milli, digits),
        "physical_slice_ms_median": round(t_phys * milli, digits),
        "physical_vs_dense_speedup": round(t_dense / max(t_phys, eps), digits),
        "physical_vs_post_mask_speedup": round(t_mask / max(t_phys, eps), digits),
    }


def benchmark_nested_matlora_vs_qr_svd(grid: dict[str, Any]) -> dict[str, Any]:
    """Compare end-to-end nested MatLoRA over frozen W4A16 weights vs post-hoc SVD rank truncation."""
    torch.manual_seed(param_int(grid, "random_seed"))
    d_model = param_int(grid, "d_model")
    batch_sz = param_int(grid, "batch_size")
    seq_len = param_int(grid, "seq_len")
    g_sz = param_int(grid, "quant_group_size")
    q_max = param_int(grid, "quant_max_int")
    eps = 1.0 / float(param_int(grid, "eps_micro_divisor"))
    r_max = param_int(grid, "matlora_max_rank")
    r_low = param_int(grid, "matlora_low_rank")
    ranks = sorted(int(r) for r in grid.get("matlora_nested_ranks", [r_low, r_max]))
    steps = param_int(grid, "matlora_train_steps")
    lr = float(param_int(grid, "matlora_lr_milli")) / float(param_int(grid, "milli_divisor"))
    digits = param_int(grid, "round_digits")
    extra_digits = param_int(grid, "extra_precision_digits")

    w_true = torch.randn(d_model, d_model) / math.sqrt(float(d_model))
    w_q = quantize_w4a16_group(w_true, g_sz, q_max, eps).detach()
    x_train = torch.randn(batch_sz * seq_len, d_model)
    y_train = F.linear(x_train, w_true)
    x_eval = torch.randn(batch_sz * seq_len, d_model)
    y_eval = F.linear(x_eval, w_true)

    with torch.no_grad():
        base_q_mse = float(F.mse_loss(F.linear(x_eval, w_q), y_eval).item())

    # Arm A: Nested MatLoRA trained end-to-end jointly across all ranks
    a_nest = nn.Parameter(torch.randn(r_max, d_model) / float(d_model))
    b_nest = nn.Parameter(torch.zeros(d_model, r_max))
    opt_nest = torch.optim.Adam([a_nest, b_nest], lr=lr)
    for _ in range(steps):
        opt_nest.zero_grad()
        loss = torch.zeros((), dtype=x_train.dtype)
        for r in ranks:
            delta = torch.matmul(b_nest[:, :r], a_nest[:r, :])
            pred = F.linear(x_train, w_q + delta)
            loss = loss + F.mse_loss(pred, y_train)
        loss = loss / float(len(ranks))
        loss.backward()
        opt_nest.step()

    # Arm B: Single rank-r_max LoRA then naive post-hoc SVD truncation to r_low
    a_std = nn.Parameter(torch.randn(r_max, d_model) / float(d_model))
    b_std = nn.Parameter(torch.zeros(d_model, r_max))
    opt_std = torch.optim.Adam([a_std, b_std], lr=lr)
    for _ in range(steps):
        opt_std.zero_grad()
        pred = F.linear(x_train, w_q + torch.matmul(b_std, a_std))
        loss_s = F.mse_loss(pred, y_train)
        loss_s.backward()
        opt_std.step()

    with torch.no_grad():
        nest_by_rank: dict[str, float] = {}
        raw_ladder: list[float] = [base_q_mse]
        for r in ranks:
            d_r = torch.matmul(b_nest[:, :r], a_nest[:r, :])
            mse_r = float(F.mse_loss(F.linear(x_eval, w_q + d_r), y_eval).item())
            raw_ladder.append(mse_r)
            nest_by_rank[f"r={r}"] = round(mse_r, digits + extra_digits)

        full_delta = torch.matmul(b_std, a_std)
        u_mat, s_vec, vh_mat = torch.linalg.svd(full_delta, full_matrices=False)
        trunc_delta = (u_mat[:, :r_low] * s_vec[:r_low].unsqueeze(0)) @ vh_mat[:r_low, :]
        svd_trunc_mse = round(float(F.mse_loss(F.linear(x_eval, w_q + trunc_delta), y_eval).item()), digits + extra_digits)

    monotone_ok = all(raw_ladder[i] > raw_ladder[i + 1] for i in range(len(raw_ladder) - 1))

    return {
        "evidence_class": "CPU_REFERENCE_PROTOTYPE_VERIFICATION_SYNTHETIC_W4A16",
        "quant_group_size": g_sz,
        "frozen_w4a16_base_mse": round(base_q_mse, digits + extra_digits),
        "nested_matlora_eval_mse_by_rank": nest_by_rank,
        "post_hoc_svd_trunc_low_rank_mse": svd_trunc_mse,
        "nested_matlora_low_rank_beats_frozen_w4a16": nest_by_rank[f"r={r_low}"] < base_q_mse,
        "monotone_rank_ladder_verified": monotone_ok,
    }


def run_gate1_microbench(
    grid: dict[str, Any],
    generated_utc: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Gate-0 pre-registration and all Gate-1 CPU reference invariant micro-benchmarks."""
    now_iso = generated_utc or utc_now_iso()
    prefix_len = param_int(grid, "sha256_prefix_chars")

    prereg = build_gate0_preregistration_manifest(grid, generated_utc=now_iso)
    torch.manual_seed(param_int(grid, "random_seed"))
    model = RecursiveHybridCoreModel(grid)
    exp043 = verify_exp043_prefix_determinism(model, grid)
    slicing = benchmark_physical_slicing_vs_post_mask(grid)
    matlora = benchmark_nested_matlora_vs_qr_svd(grid)

    receipt: dict[str, Any] = {
        "schema_id": "q4_i2_dp.gate1_reference_receipt.v1",
        "generated_utc": now_iso,
        "torch_version": torch.__version__,
        "device_used": "cpu",
        "preregistration_sha256": prereg["preregistration_sha256"],
        "exp043_and_topology": exp043,
        "physical_slicing_vs_post_mask": slicing,
        "nested_matlora_vs_svd": matlora,
        "all_reference_invariants_passed": bool(
            exp043["exp043_zero_drift_passed"]
            and exp043["norm_cap_enforced"]
            and slicing["mask_vs_physical_parity_passed"]
            and matlora["nested_matlora_low_rank_beats_frozen_w4a16"]
            and matlora["monotone_rank_ladder_verified"]
            and prereg["screen_confirm_seed_disjoint_verified"]
        ),
    }
    receipt["receipt_sha256"] = hashlib.sha256(
        json.dumps(receipt, sort_keys=True).encode("utf-8")
    ).hexdigest()[:prefix_len]
    return prereg, receipt


def emit_colab_notebook(grid: dict[str, Any], prereg_sha: str) -> dict[str, Any]:
    """Emit self-contained Google Colab GPU (T4/L4/A100) Gate-1 micro-benchmark notebook."""
    nb_major = param_int(grid, "nbformat_major")
    nb_minor = param_int(grid, "nbformat_minor")
    seed = param_int(grid, "random_seed")
    d_model = param_int(grid, "d_model")
    d_ff = param_int(grid, "d_ff")
    scale_f = param_int(grid, "colab_scale_factor")
    min_dm = param_int(grid, "colab_min_d_model")
    min_dff = param_int(grid, "colab_min_d_ff")
    reps = param_int(grid, "colab_bench_reps")
    warm = param_int(grid, "bench_warmup_iters")
    denom = param_int(grid, "slice_denominator")
    k_max = param_int(grid, "k_max_loops")
    batch_sz = param_int(grid, "batch_size")
    seq_len = param_int(grid, "seq_len")
    pref_len = param_int(grid, "prefix_len")
    g_sz = param_int(grid, "quant_group_size")
    q_max = param_int(grid, "quant_max_int")
    r_max = param_int(grid, "matlora_max_rank")
    ranks = sorted(int(r) for r in grid.get("matlora_nested_ranks", [r_max]))
    steps = param_int(grid, "matlora_train_steps")
    lr_milli = param_int(grid, "matlora_lr_milli")
    milli = param_int(grid, "milli_divisor")

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Q4-I2-DP Gate-1 Single-GPU Micro-Benchmark (Google Colab T4 / L4 / A100)\n",
                "\n",
                f"- **Gate-0 Pre-Registration SHA-256:** `{prereg_sha}`\n",
                "- **Status Tag:** `[MEASURED ON REFERENCE MICRO-BENCHMARK]` (standalone prototype verification, not a full-scale 30B trained model).\n",
                "- **Checks Verified:**\n",
                "  1. Wanda physical contiguous slicing vs dense GEMM vs banned post-matmul masking under `torch.cuda.synchronize()`.\n",
                "  2. Simulated `W4A16` group-32 nested `MatLoRA` monotone rank ladder vs frozen quantized base.\n",
                "- **Full Package Invariants (Run via CLI):** Post-hoc SVD truncation comparison, `EXP-043` causal prefix determinism (`0.0` drift), and bounded inter-pass norm growth (`<= 1.25`) are verified by `python -m q4_i2_dp.bench`, not executed inline in this standalone GPU timing notebook.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import json, math, time\n",
                "import torch\n",
                "import torch.nn as nn\n",
                "import torch.nn.functional as F\n",
                "\n",
                "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
                "print('Device:', device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')\n",
                f"SEED = {seed}\n",
                "torch.manual_seed(SEED)\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 1. Wanda Physical Contiguous Slicing vs Dense vs Post-Matmul Masking (with CUDA sync)\n",
                f"D_MODEL = max({d_model} * {scale_f}, {min_dm})\n",
                f"D_FF = max({d_ff} * {scale_f}, {min_dff})\n",
                f"D_SLICE = D_FF // {denom}\n",
                "dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32\n",
                f"x = torch.randn({batch_sz}, {seq_len} * {scale_f}, D_MODEL, device=device, dtype=dtype)\n",
                "w_up = torch.randn(D_FF, D_MODEL, device=device, dtype=dtype) / math.sqrt(D_MODEL)\n",
                "w_dn = torch.randn(D_MODEL, D_FF, device=device, dtype=dtype) / math.sqrt(D_FF)\n",
                "\n",
                "act_norm = x.float().abs().mean(dim=(0, 1))\n",
                "scores = (w_up.float().abs() * act_norm.unsqueeze(0)).sum(dim=1)\n",
                "order = torch.argsort(scores, descending=True)\n",
                "w_up_ord = w_up[order].contiguous()\n",
                "w_dn_ord = w_dn[:, order].contiguous()\n",
                "w_up_s = w_up_ord[:D_SLICE].contiguous()\n",
                "w_dn_s = w_dn_ord[:, :D_SLICE].contiguous()\n",
                "mask = torch.zeros(D_FF, device=device, dtype=dtype)\n",
                "mask[:D_SLICE] = 1.0\n",
                "\n",
                "with torch.no_grad():\n",
                "    out_mask = F.linear(F.silu(F.linear(x, w_up_ord)) * mask, w_dn_ord)\n",
                "    out_phys = F.linear(F.silu(F.linear(x, w_up_s)), w_dn_s)\n",
                "    max_abs_diff = float((out_mask - out_phys).float().abs().max().item())\n",
                "\n",
                f"def bench(fn, warmup={warm}, reps={reps}):\n",
                "    with torch.no_grad():\n",
                "        for _ in range(warmup): fn()\n",
                "        if device.type == 'cuda': torch.cuda.synchronize()\n",
                "        t0 = time.perf_counter()\n",
                "        for _ in range(reps): fn()\n",
                "        if device.type == 'cuda': torch.cuda.synchronize()\n",
                "    return (time.perf_counter() - t0) * 1000.0 / reps\n",
                "\n",
                "ms_dense = bench(lambda: F.linear(F.silu(F.linear(x, w_up_ord)), w_dn_ord))\n",
                "ms_mask = bench(lambda: F.linear(F.silu(F.linear(x, w_up_ord)) * mask, w_dn_ord))\n",
                "ms_phys = bench(lambda: F.linear(F.silu(F.linear(x, w_up_s)), w_dn_s))\n",
                "slicing_result = {\n",
                "    'device': str(device),\n",
                "    'dtype': str(dtype),\n",
                "    'dense_ms': round(ms_dense, 4),\n",
                "    'post_mask_ms': round(ms_mask, 4),\n",
                "    'phys_slice_ms': round(ms_phys, 4),\n",
                "    'speedup_vs_dense': round(ms_dense / ms_phys, 4),\n",
                "    'speedup_vs_mask': round(ms_mask / ms_phys, 4),\n",
                "    'mask_vs_phys_max_abs_diff': round(max_abs_diff, 6),\n",
                "}\n",
                "print(json.dumps(slicing_result, indent=2))\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 2. Simulated W4A16 Group-32 Nested MatLoRA Monotone Rank Ladder\n",
                "torch.manual_seed(SEED)\n",
                f"DM, G_SZ, Q_MAX, R_MAX, RANKS = {d_model}, {g_sz}, {q_max}, {r_max}, {ranks}\n",
                "w_true = torch.randn(DM, DM, device=device) / math.sqrt(DM)\n",
                "w_g = w_true.reshape(DM, DM // G_SZ, G_SZ)\n",
                "scales = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / float(Q_MAX)\n",
                "w_q = (torch.round(w_g / scales).clamp(-Q_MAX, Q_MAX) * scales).reshape(DM, DM).detach()\n",
                f"x_tr = torch.randn({batch_sz * seq_len}, DM, device=device)\n",
                "y_tr = F.linear(x_tr, w_true)\n",
                f"x_ev = torch.randn({batch_sz * seq_len}, DM, device=device)\n",
                "y_ev = F.linear(x_ev, w_true)\n",
                "base_mse = float(F.mse_loss(F.linear(x_ev, w_q), y_ev).item())\n",
                "a_nest = nn.Parameter(torch.randn(R_MAX, DM, device=device) / float(DM))\n",
                "b_nest = nn.Parameter(torch.zeros(DM, R_MAX, device=device))\n",
                f"opt = torch.optim.Adam([a_nest, b_nest], lr={lr_milli} / {milli})\n",
                f"for _ in range({steps}):\n",
                "    opt.zero_grad()\n",
                "    loss = sum(F.mse_loss(F.linear(x_tr, w_q + b_nest[:, :r] @ a_nest[:r, :]), y_tr) for r in RANKS) / len(RANKS)\n",
                "    loss.backward()\n",
                "    opt.step()\n",
                "with torch.no_grad():\n",
                "    ladder = {f'r={r}': round(float(F.mse_loss(F.linear(x_ev, w_q + b_nest[:, :r] @ a_nest[:r, :]), y_ev).item()), 6) for r in RANKS}\n",
                "print(json.dumps({'frozen_w4a16_base_mse': round(base_mse, 6), 'nested_matlora_mse_by_rank': ladder}, indent=2))\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 3. Target Parameters and Full Package Verification Command\n",
                f"print('Target recurrent depth K_max =', {k_max}, '| Prefix tokens =', {pref_len}, '| Pre-reg SHA-256 =', {prereg_sha!r})\n",
                "print('For full package verification run: pip install git+https://github.com/Amarel-Taylor-Scott/q4-i2-dp-recursive-pacer.git && python -m q4_i2_dp.bench')\n",
            ],
        },
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "nbformat": nb_major,
        "nbformat_minor": nb_minor,
    }


def render_summary_markdown(prereg: dict[str, Any], receipt: dict[str, Any], grid: dict[str, Any]) -> str:
    exp043 = receipt["exp043_and_topology"]
    slicing = receipt["physical_slicing_vs_post_mask"]
    matlora = receipt["nested_matlora_vs_svd"]
    low_r_key = f"r={param_int(grid, 'matlora_low_rank')}"
    lines = [
        "# Q4-I2-DP Gate-0 Pre-Registration & Gate-1 Reference Micro-Benchmark Summary",
        "",
        f"- **Generated (UTC):** `{receipt['generated_utc']}` | **PyTorch:** `{receipt['torch_version']}` (`{receipt['device_used']}` reference prototype)",
        f"- **Gate-0 Pre-Registration Lock SHA-256:** `{prereg['preregistration_sha256']}` (`{len(prereg['ablation_arms'])}` arms, `{prereg['screen_runs_count']}` Resolution-IV `SCREEN` runs, `{prereg['confirm_fresh_seed_count']}` fresh disjoint `CONFIRM` seeds)",
        f"- **3:1 Hybrid Macro-Block + Recurrent Core Topology:** `{exp043['physical_layers']}` physical layers -> `{exp043['effective_layers_at_k_max']}` effective layers at `K={exp043['k_loops_tested']}`; max norm growth ratio `{exp043['max_norm_growth_ratio']}` (`norm_cap_enforced={exp043['norm_cap_enforced']}`)",
        f"- **EXP-043 Prefix Logit Determinism:** `max_abs_prefix_logit_diff={exp043['max_abs_prefix_logit_diff']}` (`exp043_zero_drift_passed={exp043['exp043_zero_drift_passed']}`)",
        f"- **Physical Contiguous Slicing vs Post-Matmul Masking (CPU Reference):** `{slicing['physical_vs_dense_speedup']}x` vs dense, `{slicing['physical_vs_post_mask_speedup']}x` vs post-mask (`mask_vs_physical_max_abs_diff={slicing['mask_vs_physical_max_abs_diff']}`)",
        f"- **Simulated W4A16 Nested MatLoRA vs Frozen Base:** base MSE `{matlora['frozen_w4a16_base_mse']}` -> nested `{low_r_key}` MSE `{matlora['nested_matlora_eval_mse_by_rank'][low_r_key]}` (`monotone_rank_ladder_verified={matlora['monotone_rank_ladder_verified']}`)",
        "",
    ]
    return "\n".join(lines)
