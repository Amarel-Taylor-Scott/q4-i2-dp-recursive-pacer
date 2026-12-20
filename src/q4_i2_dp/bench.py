"""CLI entry point for Q4-I2-DP Gate-0 pre-registration and Gate-1 reference micro-benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from q4_i2_dp.grid import load_grid, param_int
from q4_i2_dp.microbench import (
    benchmark_nested_matlora_vs_qr_svd,
    benchmark_physical_slicing_vs_post_mask,
    emit_colab_notebook,
    render_summary_markdown,
    run_gate1_microbench,
)

__all__ = [
    "benchmark_nested_matlora_vs_qr_svd",
    "benchmark_physical_slicing_vs_post_mask",
    "emit_colab_notebook",
    "main",
    "run_gate1_microbench",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Execute Q4-I2-DP Gate-0 pre-registration and Gate-1 PyTorch reference micro-benchmark."
    )
    parser.add_argument("--grid", default=None, help="Optional path to custom microbench_grid.json.")
    parser.add_argument("--output-dir", default=None, help="Optional directory to write JSON/Markdown receipts.")
    parser.add_argument("--emit-notebook", default=None, help="Optional path to emit Google Colab .ipynb notebook.")
    args = parser.parse_args(argv)

    grid = load_grid(args.grid)
    indent_val = param_int(grid, "json_indent")
    prereg, receipt = run_gate1_microbench(grid)

    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fnames = grid.get("artifact_filenames", {})
        (out_dir / str(fnames.get("prereg_json", "preregistration_manifest.json"))).write_text(
            json.dumps(prereg, indent=indent_val, sort_keys=True) + "\n", encoding="utf-8"
        )
        (out_dir / str(fnames.get("bench_receipt_json", "gate1_reference_receipt.json"))).write_text(
            json.dumps(receipt, indent=indent_val, sort_keys=True) + "\n", encoding="utf-8"
        )
        (out_dir / str(fnames.get("summary_md", "gate1_summary.md"))).write_text(
            render_summary_markdown(prereg, receipt, grid), encoding="utf-8"
        )

    if args.emit_notebook:
        nb = emit_colab_notebook(grid, prereg["preregistration_sha256"])
        nb_path = Path(args.emit_notebook)
        nb_path.parent.mkdir(parents=True, exist_ok=True)
        nb_path.write_text(json.dumps(nb, indent=indent_val, sort_keys=True) + "\n", encoding="utf-8")

    print(json.dumps(receipt, indent=indent_val, sort_keys=True))
    return 0 if receipt["all_reference_invariants_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
