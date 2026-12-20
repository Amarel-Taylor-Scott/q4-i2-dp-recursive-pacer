"""Configuration Settings Grid loader and ParameterBounds validator for Q4-I2-DP."""
from __future__ import annotations

import json
from importlib import resources
from pathlib import Path
from typing import Any


def _repo_default_grid_path() -> Path | None:
    candidate = Path(__file__).resolve().parent.parent.parent / "config" / "microbench_grid.json"
    if candidate.is_file():
        return candidate
    cwd_candidate = Path.cwd() / "config" / "microbench_grid.json"
    if cwd_candidate.is_file():
        return cwd_candidate
    return None


def validate_grid_bounds(grid: dict[str, Any]) -> None:
    """Validate every declared axis value against ParameterBounds constraints."""
    params = grid.get("parameters")
    if not isinstance(params, dict) or not params:
        raise ValueError("Grid JSON must declare a non-empty 'parameters' mapping.")

    for name, spec in params.items():
        if not isinstance(spec, dict) or "value" not in spec:
            raise ValueError(f"Parameter '{name}' must be a mapping containing 'value'.")
        ptype = spec.get("type")
        val = spec["value"]
        if ptype == "integer_range":
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}.")
            low = spec.get("low")
            high = spec.get("high")
            if low is not None and val < int(low):
                raise ValueError(f"Parameter '{name}'={val} violates lower bound {low}.")
            if high is not None and val > int(high):
                raise ValueError(f"Parameter '{name}'={val} violates upper bound {high}.")
        elif ptype == "boolean":
            if not isinstance(val, bool):
                raise ValueError(f"Parameter '{name}' must be a boolean.")
        elif ptype == "choice":
            allowed = spec.get("values", [])
            if val not in allowed:
                raise ValueError(f"Parameter '{name}'={val!r} not in allowed choices {allowed!r}.")


def load_grid(path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate a Configuration Settings Grid JSON file or bundled default."""
    if path is not None:
        raw = Path(path).read_text(encoding="utf-8")
    else:
        repo_path = _repo_default_grid_path()
        if repo_path is not None:
            raw = repo_path.read_text(encoding="utf-8")
        else:
            raw = resources.files("q4_i2_dp.data").joinpath("microbench_grid.json").read_text(encoding="utf-8")
    grid = json.loads(raw)
    validate_grid_bounds(grid)
    return grid


def param_int(grid: dict[str, Any], name: str) -> int:
    return int(grid["parameters"][name]["value"])


def param_bool(grid: dict[str, Any], name: str) -> bool:
    return bool(grid["parameters"][name]["value"])


def param_str(grid: dict[str, Any], name: str) -> str:
    return str(grid["parameters"][name]["value"])
