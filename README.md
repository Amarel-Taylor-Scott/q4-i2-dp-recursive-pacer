# q4-i2-dp-recursive-pacer

Grid-governed PyTorch reference micro-benchmark, Gate-0 pre-registration harness, and Colab GPU notebook for the proposed **Q4-I2-DP** (3:1 Linear-Sparse Hybrid + Weight-Shared Depth Recurrence + Dual PACER) research architecture.

> **Strict Epistemic Notice:** This repository strictly separates **`[MEASURED ON REFERENCE MICRO-BENCHMARK]`** results (directly reproduced by running `python -m q4_i2_dp.bench` on the lightweight PyTorch reference prototype) from **`[PROPOSED ARCHITECTURE]`** designs (the full-scale 30B `Q4-I2-DP` synthesis, memory projections, and `H0..H4` training ablation plan in [docs/ARCHITECTURE_SPEC.md](docs/ARCHITECTURE_SPEC.md)). **No full-scale 30B trained `Q4-I2-DP` checkpoint or benchmark score is claimed here.**

---

## Measured Invariants `[MEASURED ON REFERENCE MICRO-BENCHMARK]`

Running `python -m q4_i2_dp.bench` with the bundled `config/microbench_grid.json` (`PyTorch 2.12.0+cpu`, deterministic seed `20261220`) verifies five concrete invariants:

| Invariant / Micro-Benchmark | Measured Reference Result | Pass Criterion |
| :--- | :--- | :--- |
| **3:1 Hybrid Macro-Block Depth Recurrence** | `20` physical layers -> `56` effective layers at `K=4` (`max_norm_growth_ratio = 1.0831`) | Exact `20 -> 56` depth scaling and bounded norm growth `<= 1.25` |
| **EXP-043 Causal Prefix Determinism** | `max_abs_prefix_logit_diff = 0.0` across `16` prefix tokens at `K=4` | Exact `0.0` logit drift when suffixes vary |
| **Wanda Physical Contiguous Slicing vs Dense / Post-Mask** | `1.7783x` vs dense, `1.8299x` vs post-mask (`1.669x` single-pass baseline); `mask_vs_physical_max_abs_diff = 0.0` locally (`<= 1e-5` FP32 BLAS/SIMD tolerance across CI runners) | Real wall-clock speedup (`> 1.1x` on CI runners) and FP32 GEMM numerical parity (`<= 1e-5`; exact `0.0` on identical tiling) vs post-masking |
| **Simulated `W4A16` Group-32 Nested `MatLoRA` Ladder** | Frozen base MSE `0.00954` -> `r=2: 0.009204` -> `r=4: 0.008936` -> `r=8: 0.008359` -> `r=16: 0.007236` | Strictly monotone decreasing MSE ladder (`base > r=2 > r=4 > r=8 > r=16`) |
| **Gate-0 Pre-Registration Lock** | Deterministic SHA-256 `01a8474a44cb9f43` (`5` arms `H0..H4`, `16` Resolution-IV `SCREEN` runs, `3` disjoint `CONFIRM` 5-component seeds) | Reproducible digest independent of timestamp and verified disjoint `SCREEN`/`CONFIRM` seeds |

*Note: Wall-clock timing ratios (`1.7783x` / `1.8299x` local CPU median across 5 interleaved rounds of 48 iterations; `1.669x` original 16-iter CPU baseline) are CPU reference prototype measurements (`CPU_REFERENCE_PROTOTYPE_VERIFICATION_NOT_GPU_FINAL_TIMING`), not GPU final timings. Use `notebooks/q4_i2_dp_gate1_colab.ipynb` to measure synchronized `bfloat16` GEMM timings on Colab T4, L4, or A100 GPUs.*

---

## Proposed Architecture Overview `[PROPOSED ARCHITECTURE]`

The full research blueprint in [docs/ARCHITECTURE_SPEC.md](docs/ARCHITECTURE_SPEC.md) proposes combining:

1. **3:1 Linear-Sparse Macro-Blocks (`[PUBLISHED EXTERNAL SPEC]` Qwen 4 pattern):** `3` gated linear recurrent memory layers plus `1` causal sparse attention layer per macro-block.
2. **Weight-Shared Depth Recurrence (`[PUBLISHED EXTERNAL SPEC]` Inkling 2 pattern):** Prelude, a looped weight-shared Recurrent Core with a gated inter-pass message bridge and differentiable norm-growth clamp, and Coda.
3. **Dual PACER (In-Model Way A + In-Harness Way B):**
   - **PACER-in-Model (`R0..R3`):** Replaces uniform fixed-`K` looping with adaptive per-token recursion depth, Wanda physical contiguous channel slicing on fast-exit tokens (`R0`), nested `W4A16` `MatLoRA` adapters, and forced structured `<audit_trace>` externalization on high-conflict or OOD tokens (`R3`).
   - **PACER-in-Harness (`H-R0..H-R3`):** Deterministic outer claim/contradiction verification, typed tool envelopes, loop-breaking, and unified Cost per Accepted Task budgeting.
4. **Configuration Settings Grid (`config/microbench_grid.json`):** Zero hardcoded operational magic literals in `src/q4_i2_dp/*.py`, enforced mechanically by an AST conformance test (`test_zero_hardcoded_magic_literals_ast_gate`).

---

## Quickstart

### 1. Install (CPU PyTorch)

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -e ".[dev]"
```

### 2. Run the Gate-0 + Gate-1 Reference Micro-Benchmark CLI

```bash
python -m q4_i2_dp.bench
```

Optionally write the Gate-0 pre-registration manifest, Gate-1 receipt JSON, and Markdown summary to a directory:

```bash
python -m q4_i2_dp.bench --output-dir ./outputs/gate1
```

Or regenerate the Google Colab GPU notebook directly from your grid:

```bash
python -m q4_i2_dp.bench --emit-notebook notebooks/q4_i2_dp_gate1_colab.ipynb
```

### 3. Run the Test Suite

```bash
pytest -v
```

### 4. Run on Google Colab GPU (T4 / L4 / A100)

Open [`notebooks/q4_i2_dp_gate1_colab.ipynb`](notebooks/q4_i2_dp_gate1_colab.ipynb) in Google Colab with a GPU runtime to measure `torch.cuda.synchronize()` timings for Wanda physical contiguous slicing vs dense GEMM and post-matmul masking, alongside the `W4A16` nested `MatLoRA` ladder.

---

## Repository Layout

```text
q4-i2-dp-recursive-pacer/
├── config/
│   └── microbench_grid.json          # Declarative NodeGrid & ParameterBounds config
├── docs/
│   └── ARCHITECTURE_SPEC.md          # Full [PROPOSED ARCHITECTURE] blueprint & H0..H4 matrix
├── notebooks/
│   └── q4_i2_dp_gate1_colab.ipynb    # Standalone Google Colab GPU Gate-1 micro-benchmark
├── src/q4_i2_dp/
│   ├── grid.py                       # NodeGrid loader & ParameterBounds validator
│   ├── model.py                      # 3:1 hybrid macro-block, recurrent core, norm clamp, EXP-043
│   ├── prereg.py                     # Deterministic Gate-0 Resolution-IV SCREEN + seedplan lock
│   ├── microbench.py                 # Wanda slicing, W4A16 nested MatLoRA, Colab emitter
│   └── bench.py                      # CLI entry point (python -m q4_i2_dp.bench)
├── tests/
│   └── test_q4_i2_dp.py              # Full invariant, bounds, notebook & AST test suite
├── .github/workflows/ci.yml          # Fast CPU-wheel GitHub Actions CI (<60s)
├── pyproject.toml
└── LICENSE                           # MIT
```

---

## License

MIT License. See [LICENSE](LICENSE).
