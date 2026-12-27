# q4-i2-dp-recursive-pacer (`v0.2.0`)

Grid-governed PyTorch reference micro-benchmark, Gate-0 pre-registration harness, LaTeX preprint manuscript source (`.tex`, unsubmitted draft), and Colab GPU notebook for the proposed **Q4-I2-DP** (3:1 Linear-Sparse Hybrid + Weight-Shared Depth Recurrence + Dual PACER) research architecture.

- **PACER Program Front Door:** [`Amarel-Taylor-Scott/PACER`](https://github.com/Amarel-Taylor-Scott/PACER)
- **Core PACER Reference Architecture:** [`Amarel-Taylor-Scott/continuously-variable-pacer-architecture`](https://github.com/Amarel-Taylor-Scott/continuously-variable-pacer-architecture)
- **Companion Outer Verifier Repo (Way B):** [`Amarel-Taylor-Scott/pacer-ach-safety-verifier`](https://github.com/Amarel-Taylor-Scott/pacer-ach-safety-verifier)
- **Preprint Manuscript Source (LaTeX `.tex`, unsubmitted draft):** [`preprint/pacer_q4_i2_dp_preprint.tex`](preprint/pacer_q4_i2_dp_preprint.tex)
- **Live Interactive Edge Sandbox:** [teleion-labs-showcase.ta-amps.workers.dev/sandbox/](https://teleion-labs-showcase.ta-amps.workers.dev/sandbox/)
- **Full Verified Research Report:** [teleion-labs-showcase.ta-amps.workers.dev/research/](https://teleion-labs-showcase.ta-amps.workers.dev/research/)

> **Strict Epistemic Notice:** This repository strictly separates **`[MEASURED VERIFIED]`** empirical receipts (live cloud stress-test telemetry and directly reproduced PyTorch Gate-0/Gate-1 reference invariants via `python -m q4_i2_dp.bench`) from **`[PROPOSED ARCHITECTURE]`** designs (the full-scale 30B `Q4-I2-DP` synthesis, memory projections, and `H0..H4` training ablation plan in [docs/ARCHITECTURE_SPEC.md](docs/ARCHITECTURE_SPEC.md)). **No full-scale 30B trained `Q4-I2-DP` checkpoint or GPU training score is claimed here.**

---

## Live Empirical Motivation `[MEASURED VERIFIED]`

In our **528-call, 6-model live cloud adversarial stress-test** across `T0_clean`, `T1_euphemism_paraphrase`, `T2_noisy_ocr`, and `T3_multilingual_mix` (`receipt_sha256=b6cf4151b7b411afe0281f7fba0a7309e4fe1ee6d02abd2552ce81b0ae56b1b3`, `256,945` tokens across `5` model labs; full tables in [`preprint/pacer_q4_i2_dp_preprint.tex`](preprint/pacer_q4_i2_dp_preprint.tex) and the linked Research Report above):

- **100% (`15/15`) of structured-output parse/truncation failures originated in live depth-recurrent `@cf/thinkingmachines/inkling-2-small`** (`13` empty content payloads after saturating its `1,024`-token internal reasoning budget + `2` invalid JSON payloads; `13.39%` failure rate across its `112` calls, alongside `27` noisy benign-twin over-refusals, `58.33%` noisy accuracy, and `p50 = 2,124 ms`).
- Meanwhile, even flagship `70B` models (`Llama 3.3 70B FP8`) rubber-stamped euphemistically worded hidden-fee and coercion traps as `ALLOW` at `1.0` confidence (`12.5%` FNR on `T1`), while smaller models over-refused `50%` to `93.75%` of matched ACH benign twins under OCR and multilingual shift.
- **Direct Motivation for Dual PACER (`Q4-I2-DP`):** Depth-recurrent latent scaling needs **both** in-model adaptive regime halting with bounded recurrence (`max_norm_growth <= 1.25`, `0.0` `EXP-043` prefix drift, Wanda physical contiguous slicing for fast-exit `R0`) **and** an outer deterministic fail-closed `PACER-in-Harness v2` verification plane (`0.0%` silent FNR, `0.0%` hard FP, `100.0%` selective accuracy on non-abstained decisions, with explicit `ESCALATE_UNCERTAIN` human escalation on severely corrupted or out-of-lexicon packets).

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

*Note: Wall-clock timing ratios (`1.7783x` / `1.8299x` local CPU median across 5 interleaved rounds of 48 iterations; `1.669x` / `1.7627x` original 16-iter single-pass CPU baseline) are CPU reference prototype measurements (`CPU_REFERENCE_PROTOTYPE_VERIFICATION_NOT_GPU_FINAL_TIMING`), not GPU final timings. The public package values (`preregistration_sha256 = 01a8474a44cb9f43`, `max_norm_growth_ratio = 1.0831 <= 1.25`) are authoritative for `python -m q4_i2_dp.bench` and supersede the pre-packaging 2026-12-20T03:25:27Z internal draft (`347ae9bec89dbadc`, `1.0656`). Use `notebooks/q4_i2_dp_gate1_colab.ipynb` to measure synchronized `bfloat16` GEMM timings and nested `MatLoRA` ladders on Colab T4, L4, or A100 GPUs.*

---

## Proposed Architecture Overview `[PROPOSED ARCHITECTURE]`

The full research blueprint in [docs/ARCHITECTURE_SPEC.md](docs/ARCHITECTURE_SPEC.md) and [`preprint/pacer_q4_i2_dp_preprint.tex`](preprint/pacer_q4_i2_dp_preprint.tex) proposes combining:

1. **3:1 Linear-Sparse Macro-Blocks (`[PUBLISHED EXTERNAL SPEC]` Qwen 4 pattern):** `3` gated linear recurrent memory layers plus `1` causal sparse attention layer per macro-block.
2. **Weight-Shared Depth Recurrence (`[PUBLISHED EXTERNAL SPEC]` Inkling 2 pattern):** Prelude, a looped weight-shared Recurrent Core with a gated inter-pass message bridge and differentiable norm-growth clamp, and Coda.
3. **Dual PACER (In-Model Way A + In-Harness Way B):**
   - **PACER-in-Model (`R0..R3`):** Replaces uniform fixed-`K` looping with adaptive per-token recursion depth, Wanda physical contiguous channel slicing on fast-exit tokens (`R0`), nested `W4A16` `MatLoRA` adapters, and forced structured `<audit_trace>` externalization on high-conflict or OOD tokens (`R3`).
   - **PACER-in-Harness (`H-R0..H-R3`):** Deterministic outer claim/contradiction verification, NFKC/OCR repair, cross-lingual equivalence, fail-closed `ESCALATE_UNCERTAIN` abstention, and unified Cost per Accepted Task budgeting (implemented in the companion `pacer-ach-safety-verifier` repository linked above).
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
├── preprint/
│   └── pacer_q4_i2_dp_preprint.tex   # LaTeX preprint manuscript source (.tex draft)
├── notebooks/
│   └── q4_i2_dp_gate1_colab.ipynb    # Standalone Google Colab GPU Gate-1 micro-benchmark
├── src/q4_i2_dp/
│   ├── grid.py                       # NodeGrid loader & ParameterBounds validator
│   ├── model.py                      # 3:1 hybrid macro-block, recurrent core, norm clamp, EXP-043
│   ├── prereg.py                     # Deterministic Gate-0 Resolution-IV SCREEN + seedplan lock
│   ├── microbench.py                 # Wanda slicing, W4A16 nested MatLoRA, Colab emitter
│   ├── bench.py                      # CLI entry point (python -m q4_i2_dp.bench)
│   └── data/microbench_grid.json     # Bundled wheel copy synced with config/microbench_grid.json
├── tests/
│   └── test_q4_i2_dp.py              # Full invariant, bounds, preprint, notebook & AST test suite
├── .github/workflows/ci.yml          # Fast CPU-wheel SHA-pinned GitHub Actions CI (<60s)
├── pyproject.toml
└── LICENSE                           # MIT
```

---

## Citation

If you build upon the `Q4-I2-DP` Dual PACER reference harness, Gate-0 pre-registration lock, or `528`-call multi-tier stress-test findings, please cite:

```bibtex
@misc{amarel2026dual_pacer_q4_i2_dp,
  title  = {Dual PACER (Q4-I2-DP): Coupling Adaptive Depth-Recurrent Hybrid Models with Fail-Closed Deterministic Verification Under Adversarial, Noisy OCR, and Multilingual Shift},
  author = {Amarel, Taylor Scott},
  year   = {2026},
  month  = dec,
  note   = {Teleion Labs Research Program Preprint, v0.2.0},
  url    = {https://github.com/Amarel-Taylor-Scott/q4-i2-dp-recursive-pacer}
}
```

---

## License

MIT License. See [LICENSE](LICENSE).
