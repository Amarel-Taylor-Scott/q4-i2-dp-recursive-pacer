"""Q4-I2-DP Recursive Hybrid Dual-PACER Gate-0 pre-registration and Gate-1 reference micro-benchmark."""
from __future__ import annotations

from q4_i2_dp.grid import load_grid, param_bool, param_int, param_str, validate_grid_bounds
from q4_i2_dp.microbench import (
    benchmark_nested_matlora_vs_qr_svd,
    benchmark_physical_slicing_vs_post_mask,
    emit_colab_notebook,
    run_gate1_microbench,
)
from q4_i2_dp.model import (
    GatedLinearStateLayer,
    HybridMacroBlock,
    RecursiveHybridCoreModel,
    SparseWindowAttentionLayer,
    quantize_w4a16_group,
    verify_exp043_prefix_determinism,
)
from q4_i2_dp.prereg import build_gate0_preregistration_manifest

__all__ = [
    "GatedLinearStateLayer",
    "HybridMacroBlock",
    "RecursiveHybridCoreModel",
    "SparseWindowAttentionLayer",
    "benchmark_nested_matlora_vs_qr_svd",
    "benchmark_physical_slicing_vs_post_mask",
    "build_gate0_preregistration_manifest",
    "emit_colab_notebook",
    "load_grid",
    "param_bool",
    "param_int",
    "param_str",
    "quantize_w4a16_group",
    "run_gate1_microbench",
    "validate_grid_bounds",
    "verify_exp043_prefix_determinism",
]
