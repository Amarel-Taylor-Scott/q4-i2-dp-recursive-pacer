"""Gate-0 deterministic pre-registration manifest generator (Resolution-IV SCREEN + disjoint CONFIRM seeds)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from typing import Any

from q4_i2_dp.grid import param_int


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_gate0_preregistration_manifest(
    grid: dict[str, Any],
    generated_utc: str | None = None,
) -> dict[str, Any]:
    """Emit Gate-0 pre-registration lock: H0..H4 arms, Resolution-IV SCREEN table, and 5-component seedplan.

    The SHA-256 pre-registration digest is computed strictly over the deterministic contract
    fields (excluding wall-clock generation timestamps) so independent runs reproduce the
    exact same digest for a given Configuration Settings Grid.
    """
    prefix_len = param_int(grid, "sha256_prefix_chars")
    n_runs = param_int(grid, "screen_runs_count")
    n_confirm = param_int(grid, "confirm_fresh_seeds")
    base_seed = param_int(grid, "random_seed")
    bit_mod = param_int(grid, "orthogonal_bit_modulus")
    hex_div = param_int(grid, "seed_hex_divisor")
    hex_radix = param_int(grid, "hex_radix")
    factors = list(grid.get("screen_factors", []))
    components = [str(c) for c in grid.get("seed_components", [])]
    exp_id = str(grid.get("experiment_id", "Q4-I2-DP-GATE0-V1"))

    def derive_seed(stage: str, slot_idx: int, comp: str) -> int:
        digest = hashlib.sha256(f"{exp_id}|{base_seed}|{stage}|{slot_idx}|{comp}".encode("utf-8")).hexdigest()
        return int(digest[: prefix_len // hex_div], hex_radix)

    screen_table: list[dict[str, Any]] = []
    screen_seed_values: set[int] = set()
    for run_i in range(n_runs):
        assignments: dict[str, str] = {}
        for f_i, fac in enumerate(factors):
            bit = ((run_i >> (f_i % bit_mod)) ^ (run_i >> ((f_i + 1) % bit_mod))) & 1
            assignments[str(fac["factor_id"])] = str(fac["high"] if bit == 1 else fac["low"])
        seed_tuple = {c: derive_seed("SCREEN", run_i + 1, c) for c in components}
        screen_seed_values.update(seed_tuple.values())
        screen_table.append(
            {
                "run_id": f"SCREEN_{run_i + 1}",
                "factor_levels": assignments,
                "seed_tuple": seed_tuple,
            }
        )

    confirm_seeds: list[dict[str, Any]] = []
    confirm_seed_values: set[int] = set()
    for s_i in range(n_confirm):
        seed_tuple = {c: derive_seed("CONFIRM", s_i + 1, c) for c in components}
        confirm_seed_values.update(seed_tuple.values())
        confirm_seeds.append(
            {
                "confirm_seed_slot": f"CONFIRM_SEED_{s_i + 1}",
                "seed_tuple": seed_tuple,
            }
        )

    disjoint_ok = len(screen_seed_values & confirm_seed_values) == 0

    deterministic_contract: dict[str, Any] = {
        "schema_id": "q4_i2_dp.gate0_preregistration_manifest.v1",
        "experiment_id": exp_id,
        "evidence_class": "PREREGISTRATION_CONTRACT_BEFORE_TRAINING",
        "ablation_arms": grid.get("ablation_arms", []),
        "screen_runs_count": len(screen_table),
        "screen_design_table": screen_table,
        "confirm_fresh_seed_count": len(confirm_seeds),
        "confirm_seed_tuples": confirm_seeds,
        "screen_confirm_seed_disjoint_verified": disjoint_ok,
    }
    prereg_sha = hashlib.sha256(
        json.dumps(deterministic_contract, sort_keys=True).encode("utf-8")
    ).hexdigest()[:prefix_len]

    manifest = {
        **deterministic_contract,
        "preregistration_sha256": prereg_sha,
        "generated_utc": generated_utc or utc_now_iso(),
    }
    return manifest
