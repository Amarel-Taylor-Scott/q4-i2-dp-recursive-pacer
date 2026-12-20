"""Unit tests for Q4-I2-DP Recursive Hybrid PACER reference micro-benchmark and pre-registration."""
from __future__ import annotations

import ast
import copy
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from q4_i2_dp import (
    RecursiveHybridCoreModel,
    benchmark_nested_matlora_vs_qr_svd,
    benchmark_physical_slicing_vs_post_mask,
    build_gate0_preregistration_manifest,
    load_grid,
    param_int,
    run_gate1_microbench,
    validate_grid_bounds,
    verify_exp043_prefix_determinism,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _cli_env() -> dict[str, str]:
    env = dict(os.environ)
    src_path = str(REPO_ROOT / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing}" if existing else src_path
    return env


def test_recursive_depth_topology_and_norm_clamp() -> None:
    """Verify 20 -> 56 effective layer depth recurrence (K=4) with bounded norm growth (<= 1.25)."""
    grid = load_grid()
    torch.manual_seed(param_int(grid, "random_seed"))
    model = RecursiveHybridCoreModel(grid)
    res = verify_exp043_prefix_determinism(model, grid)

    assert res["physical_layers"] == 20
    assert res["effective_layers_at_k_max"] == 56
    assert res["k_loops_tested"] == 4
    assert res["norm_cap_enforced"] is True
    assert res["max_norm_growth_ratio"] <= 1.25 + 1e-6


def test_exp043_exact_zero_prefix_drift() -> None:
    """Verify EXP-043 exact 0.0 prefix logit drift invariant under K=4 recurrence."""
    grid = load_grid()
    torch.manual_seed(param_int(grid, "random_seed"))
    model = RecursiveHybridCoreModel(grid)
    res = verify_exp043_prefix_determinism(model, grid)

    assert res["prefix_tokens_checked"] == 16
    assert res["max_abs_prefix_logit_diff"] == 0.0
    assert res["exp043_zero_drift_passed"] is True


def test_wanda_physical_slicing_speedup_and_zero_diff() -> None:
    """Verify Wanda physical contiguous slicing beats dense/post-mask (>1.1x) within FP32 GEMM parity (<= 1e-5; 0.0 on AVX2)."""
    grid = load_grid()
    res = benchmark_physical_slicing_vs_post_mask(grid)

    assert res["d_ff_full"] == 512
    assert res["d_ff_physical_slice"] == 256
    assert res["mask_vs_physical_parity_passed"] is True
    assert res["mask_vs_physical_raw_max_abs_diff"] <= 1e-5
    assert res["physical_vs_dense_speedup"] > 1.1
    assert res["physical_vs_post_mask_speedup"] > 1.1


def test_monotone_nested_w4a16_matlora_rank_ladder() -> None:
    """Verify monotone nested W4A16 MatLoRA eval MSE ladder (base > r=2 > r=4 > r=8 > r=16)."""
    grid = load_grid()
    res = benchmark_nested_matlora_vs_qr_svd(grid)

    assert res["quant_group_size"] == 32
    assert res["nested_matlora_low_rank_beats_frozen_w4a16"] is True
    assert res["monotone_rank_ladder_verified"] is True

    by_rank = res["nested_matlora_eval_mse_by_rank"]
    assert res["frozen_w4a16_base_mse"] > by_rank["r=2"] > by_rank["r=4"] > by_rank["r=8"] > by_rank["r=16"]


def test_gate0_preregistration_deterministic_and_disjoint_seeds() -> None:
    """Verify deterministic Gate-0 pre-registration digest and disjoint SCREEN vs CONFIRM seeds."""
    grid = load_grid()
    m1 = build_gate0_preregistration_manifest(grid, generated_utc="2026-01-01T00:00:00Z")
    m2 = build_gate0_preregistration_manifest(grid, generated_utc="2026-12-31T23:59:59Z")

    assert m1["preregistration_sha256"] == m2["preregistration_sha256"]
    assert len(m1["preregistration_sha256"]) == param_int(grid, "sha256_prefix_chars")
    assert m1["screen_runs_count"] == 16
    assert m1["confirm_fresh_seed_count"] == 3
    assert len(m1["ablation_arms"]) == 5
    assert m1["screen_confirm_seed_disjoint_verified"] is True


def test_grid_parameter_bounds_fail_closed() -> None:
    """Verify ParameterBounds rejects out-of-range configuration values."""
    bad = copy.deepcopy(load_grid())
    bad["parameters"]["norm_growth_cap_x100"]["value"] = 999
    with pytest.raises(ValueError, match="upper bound"):
        validate_grid_bounds(bad)


def test_bundled_and_repo_grid_in_sync() -> None:
    """Verify config/microbench_grid.json matches packaged default data resource."""
    repo_cfg = (REPO_ROOT / "config" / "microbench_grid.json").read_text(encoding="utf-8")
    pkg_cfg = (REPO_ROOT / "src" / "q4_i2_dp" / "data" / "microbench_grid.json").read_text(encoding="utf-8")
    assert json.loads(repo_cfg) == json.loads(pkg_cfg)


def test_colab_notebook_valid_nbformat() -> None:
    """Verify notebooks/q4_i2_dp_gate1_colab.ipynb is valid nbformat 4.x JSON with zero private strings."""
    nb_path = REPO_ROOT / "notebooks" / "q4_i2_dp_gate1_colab.ipynb"
    raw = nb_path.read_text(encoding="utf-8")
    nb = json.loads(raw)
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 3
    for forbidden in ("/home/", "/Users/", "rclone", "AWS_PROFILE"):
        assert forbidden not in raw


def test_zero_hardcoded_magic_literals_ast_gate() -> None:
    """Enforce zero hardcoded operational numeric literals in src/q4_i2_dp operational modules."""
    allowed = {0, 1, -1, 0.0, 1.0}
    src_dir = REPO_ROOT / "src" / "q4_i2_dp"
    violations: list[str] = []

    for py_file in sorted(src_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                if node.value not in allowed:
                    violations.append(f"{py_file.name}:{getattr(node, 'lineno', 0)} literal={node.value!r}")
    assert violations == [], f"Unexpected magic numeric literals: {violations}"


def test_preprint_latex_sanitized_and_well_formed() -> None:
    """Verify preprint/pacer_q4_i2_dp_preprint.tex is present, well-formed, and free of local paths/PII/dashes."""
    tex_path = REPO_ROOT / "preprint" / "pacer_q4_i2_dp_preprint.tex"
    assert tex_path.is_file()
    raw = tex_path.read_text(encoding="utf-8")
    assert "\\documentclass" in raw
    assert "\\begin{document}" in raw
    assert "\\end{document}" in raw
    assert "\u2014" not in raw
    assert "\u2013" not in raw
    for forbidden in ("/home/", "/Users/", "rclone", "AWS_PROFILE", "baltor"):
        assert forbidden not in raw
    assert re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", raw) == []


def test_cli_end_to_end_and_receipt_output(tmp_path: Path) -> None:
    """Verify python -m q4_i2_dp.bench runs cleanly with zero warnings and writes valid receipts."""
    proc = subprocess.run(
        [sys.executable, "-m", "q4_i2_dp.bench", "--output-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        env=_cli_env(),
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "RuntimeWarning" not in proc.stderr
    receipt = json.loads(proc.stdout)
    assert receipt["all_reference_invariants_passed"] is True
    assert (tmp_path / "q4_i2_dp_gate0_preregistration_manifest.json").is_file()
    assert (tmp_path / "q4_i2_dp_gate1_reference_receipt.json").is_file()
    assert (tmp_path / "q4_i2_dp_gate1_summary.md").is_file()

    prereg, direct_receipt = run_gate1_microbench(load_grid())
    assert direct_receipt["preregistration_sha256"] == prereg["preregistration_sha256"]
    assert direct_receipt["all_reference_invariants_passed"] is True
