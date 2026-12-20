# Q4-I2-DP: Recursive Hybrid Dual-PACER Frontier Architecture Specification

- **Status:** Open-Source Research Blueprint + Reference Micro-Benchmark
- **License:** MIT
- **Architectural Discipline:** Domain- and industry-agnostic universal computational primitives governed by a declarative Configuration Settings Grid (`NodeGrid` + `ParameterBounds`) with zero hardcoded operational magic literals.

---

## 0. Epistemic Boundary Declaration

To maintain strict scientific integrity across grant applications, peer review, and open-source reproduction, every claim in this specification carries an explicit status tag:

1. **`[PUBLISHED EXTERNAL SPEC]`**: Publicly documented architectural characteristics of Qwen 4 (`3:1` Gated DeltaNet + Qwen Sparse Attention hybrid macro-blocks, sparse MoE, host-RAM-offloadable Per-Layer N-gram Embeddings) and Inkling 2 Mini (Prelude / Weight-Shared Recurrent Core / Coda depth-recurrent MoE with gated inter-pass message bridge).
2. **`[MEASURED ON REFERENCE MICRO-BENCHMARK]`**: Directly executable PyTorch reference measurements produced by `python -m q4_i2_dp.bench` in this repository (small synthetic CPU/Colab GPU prototype verifying invariants, NOT full-scale trained 30B model scores).
3. **`[PROPOSED ARCHITECTURE]`**: The unified `Q4-I2-DP` 30B synthesis, formal dual-axis recurrence equations, analytical memory/throughput projections, and 5-arm pre-registered falsifiable ablation protocol (`H0..H4`). **Zero end-to-end trained `Q4-I2-DP` 30B model benchmarks exist yet; no analytical target is presented as an observed measurement.**

---

## 1. Executive Thesis `[PROPOSED ARCHITECTURE]`

Dual-PACER unifies two adaptive compute planes under a single shared task profile and compute/cost budget:

1. **PACER-in-Model (Way A):** A compact weight-shared recurrent core runs for an adaptive number of passes `K(x_t) in {1..K_max}` conditioned on a live task profile, using Wanda-calibrated physical contiguous channel slicing on fast-exit tokens (`R0`) and forced structured trace externalization on high-conflict or out-of-distribution tokens (`R3`).
2. **PACER-in-Harness (Way B):** An outer deterministic verifier graph, budget firewall, and loop-breaker wraps multi-turn agent trajectories, validating every tool envelope, checking cross-record claims and contradictions, and triggering brief resets or fail-closed abstention on drift.
3. **Dual PACER + Slow `+1` Loop (Hybrid):** Both planes share one task profile and one economic objective (**Cost per Accepted Task**), with an off-policy `+1` loop promoting only grid-verified configuration cells and nested adapters.

### Why Fuse `3:1` Linear-Sparse Hybrids with Weight-Shared Depth Recurrence?

- **`[PUBLISHED EXTERNAL SPEC]` Long-Context Memory Efficiency (Qwen 4 style):** A `3:1` macro-block combining `3` fixed-size linear recurrent memory layers (Gated DeltaNet style) with `1` sparse attention layer (QSA style) shrinks KV-cache scaling by `4x` while keeping constant-size linear state across long contexts.
- **`[PUBLISHED EXTERNAL SPEC]` Depth-Recurrent Latent Scaling (Inkling 2 style):** Separating a model into Prelude, a weight-shared Recurrent Core looped `K` times through a gated inter-pass bridge, and Coda multiplies effective layer depth without multiplying checkpoint storage.
- **`[PROPOSED ARCHITECTURE]` Addressing Known Bottlenecks:**
  1. Replace uniform fixed-`K` looping with per-token adaptive regimes (`R0..R3`) using physical contiguous tensor slicing (never slow post-matmul binary masking).
  2. Address silent latent reasoning monitorability gaps by forcing explicit `<audit_trace>` externalization whenever inter-pass divergence or conflict-head energy crosses grid-configured bounds (`R3`).
  3. Address agentic repetition loops and tool-call errors via deterministic outer-harness verification (`PACER-in-Harness`).

---

## 2. Unified System Architecture `[PROPOSED ARCHITECTURE]`

```mermaid
flowchart TD
    IN["Input Context + Pinned Task Brief"] --> PRE["Prelude Block: 3:1 Linear-Sparse Macro-Blocks"]
    PRE --> PROF["Unified Task Profiler (Prefill Sketch + OOD Energy)"]
    PROF --> GRID["Configuration Settings Grid (NodeGrid + ParameterBounds)"]

    subgraph INMODEL["PACER-in-Model (Way A): Adaptive Weight-Shared Recurrent Core"]
        direction TB
        GATE["Regime Router & Halting Head (R0..R3)"]
        R0["R0 Fast Exit (K=1): Wanda Physical Slice + MatLoRA r_low"]
        R1["R1 Standard (K=2): Full Active Width + MatLoRA r_mid"]
        R2["R2 Deep Ponder (K=3..4): Inter-Pass Bridge + Optional Host PLE"]
        R3["R3 Audit & Abstain (K=4): Forced Structured Trace Externalization"]
        BRIDGE["Gated Inter-Pass Bridge + Norm-Growth Clamp"]
        GATE --> R0
        GATE --> R1
        GATE --> R2
        GATE --> R3
        R1 --> BRIDGE
        R2 --> BRIDGE
        R3 --> BRIDGE
        BRIDGE -->|"Loop k -> k+1 if not halted"| GATE
    end

    PROF --> GATE
    GRID --> GATE
    R0 --> CODA["Coda Block: 3:1 Macro-Block + LM & Audit Heads"]
    R1 --> CODA
    R2 --> CODA
    R3 --> CODA

    subgraph INHARNESS["PACER-in-Harness (Way B): Deterministic Verifier & Budget Firewall"]
        direction TB
        GRAPH["Deterministic Claim & Contradiction Verifier"]
        SHIELD["Loop-Breaker, Typed Tool Envelopes & Budget Caps"]
        GOV["4-Regime Harness Governor (H-R0..H-R3)"]
        GRAPH --> GOV
        SHIELD --> GOV
    end

    CODA --> SHIELD
    SHIELD --> GRAPH
    GOV -->|"Reset / Re-Read Brief on Drift"| PROF
    GOV --> OUT["Verified Output or Fail-Closed Abstention Packet"]
```

---

## 3. Core Mathematical Formulation `[PROPOSED ARCHITECTURE]`

### 3.1 Dual-Axis Recurrence and Norm-Growth Clamp

Hidden states evolve across sequence position `t` and recursion depth `k in {1..K_max}`:

1. **Sequence-Axis Gated Linear State (Reference Prototype in `src/q4_i2_dp/model.py`):** Fixed-size gated linear recurrent state layers maintain bounded per-token memory across long contexts, paired every `N+1` layers with a causal local/sparse attention layer.
2. **Depth-Axis Gated Inter-Pass Bridge with Differentiable Norm-Growth Clamp:**
   Let `h_prev` be the hidden state entering pass `k` and `h_core` be the output of the weight-shared core. With learned bridge gate `alpha = sigmoid(W_g h_core)` and grid-bounded norm cap `gamma_max` (default `1.25`):

   ```text
   h_mix = h_prev + alpha * (h_core - h_prev)
   ratio = ||h_mix||_2 / max(||h_prev||_2, eps)
   scale = min(1.0, gamma_max / ratio)
   h_next = h_mix * scale
   ```

   This enforces strict per-pass hidden-state norm stability across arbitrary loop depth `K`.

### 3.2 Physical Contiguous Slicing vs. Post-Matmul Masking

Rather than computing full dense projections and zeroing pruned channels with a post-matmul binary mask (which pays 100% of dense FLOPs and memory bandwidth plus masking overhead), weights are permuted offline once by Wanda activation-weighted channel importance:

```text
score[m] = sum_j |W_up[m, j]| * mean(|X[:, :, j]|)
```

At runtime, regime `R0` slices the top `d_slice` contiguous rows of `W_up` and columns of `W_down`, launching strictly smaller GEMM kernels with exact numerical equivalence (`0.0` max absolute difference) to post-matmul masking.

### 3.3 End-to-End Nested `W4A16` `MatLoRA`

Quantizing base weights to symmetric group-32 `W4A16` introduces block-wise quantization noise. Training a single nested low-rank adapter `(A, B)` jointly across all nested ranks `r in {2, 4, 8, 16}` directly against frozen `W4A16` weights produces a smooth, monotone accuracy-vs-rank ladder without post-hoc SVD subspace rotation collapse.

---

## 4. Analytical Memory & Throughput Sizing `[PROPOSED ARCHITECTURE]`

> **Epistemic Warning:** All 30B memory and throughput estimates below are **analytical sizing targets (`[PROPOSED ARCHITECTURE]`)**, not measured end-to-end 30B runs.

| Candidate Target (`[PROPOSED ARCHITECTURE]`) | Physical Split (`3:1` Macro-Blocks) | Physical Layers | Effective Depth (`K=1 / 2 / 3 / 4`) | Analytical W4A16 Weight Footprint (`~30B` MoE) |
| :--- | :--- | :---: | :---: | :---: |
| **`Q4-I2-Aligned` (30B Target)** | `2` Prelude / `3` Core / `1` Coda (`8 / 12 / 4`) | `24` | `24 / 36 / 48 / 60` | `~16.8 GiB` (group-32 W4A16) + host-RAM PLE |
| **Gate-1 Reference Prototype (`[MEASURED ON REFERENCE MICRO-BENCHMARK]`)** | `1` Prelude / `3` Core / `1` Coda (`4 / 12 / 4`) | `20` | `20 / 32 / 44 / 56` | Lightweight CPU/Colab verification (`d_model=128`, `d_ff=512`) |

---

## 5. Pre-Registered 5-Arm Falsifiable Ablation Matrix (`H0..H4`) `[PROPOSED ARCHITECTURE]`

Generated deterministically by `src/q4_i2_dp/prereg.py` with `16` Resolution-IV `SCREEN` runs and `3` disjoint `CONFIRM` 5-component (`init`, `data`, `order`, `eval`, `noise`) seed tuples:

| Arm | Configuration | Primary Hypothesis | Falsification Criterion |
| :---: | :--- | :--- | :--- |
| **`H0`** | Static hybrid baseline (`K=1`, matched active params) | Iso-compute floor | If tuned static `H0` matches or beats `H1..H4` at equal total compute, depth recurrence is refuted at that scale. |
| **`H1`** | Uniform recurrent core (`K=3`, no slicing, raw harness) | Depth-recurrence value vs uniform decode tax | Refuted if `H1` fails to beat `H0` across `>=3` fresh seeds or adds `>1.8x` latency without meaningful accuracy gain. |
| **`H2`** | PACER-in-Model only (`R0..R3` + Wanda physical slicing + nested `MatLoRA`) | Adaptive compute recovery and speedup | Refuted if `H2` fails to beat both `H1` and post-masking in real wall-clock latency or fails to beat non-learned lookup stopping at equal MACs. |
| **`H3`** | PACER-in-Harness only (deterministic verifier + budget firewall) | Outer-harness safety and reliability isolation | Refuted if `H3` fails to cut multi-hop omissions or lower Cost per Accepted Task once verifier overhead is charged. |
| **`H4`** | Full Dual PACER (`H2` + `H3` + shared profile/budget + `+1` loop) | Joint inner-outer synergy | Strict synergy gate: refuted if `H4` fails to Pareto-dominate BOTH `H2` and `H3` on paired multi-seed contrasts at equal total compute/spend. |

---

## 6. Reference Micro-Benchmark Verification `[MEASURED ON REFERENCE MICRO-BENCHMARK]`

Execute locally via:

```bash
python -m q4_i2_dp.bench
```

This verifies five concrete invariants on the reference PyTorch prototype:
1. `20 -> 56` effective layer depth recurrence (`K=4`) with enforced norm growth cap (`<= 1.25`).
2. `EXP-043` exact `0.0` causal prefix logit drift when suffixes vary under `K=4` recurrence.
3. Wanda physical contiguous slicing wall-clock speedup over dense GEMM and post-matmul masking with `0.0` max absolute output difference vs post-masking.
4. Monotone nested `W4A16` group-32 `MatLoRA` evaluation MSE ladder (`base > r=2 > r=4 > r=8 > r=16`).
5. Deterministic Gate-0 SHA-256 pre-registration lock with verified disjoint `SCREEN` vs `CONFIRM` 5-component seed tuples.
