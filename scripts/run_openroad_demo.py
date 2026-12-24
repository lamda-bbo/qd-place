#!/usr/bin/env python3
"""OpenROAD demo: run QD-Place on a macro-level DEF/LEF design and export K legal macro DEFs.

By default, runs on the bundled ``examples/openroad_sample/sample.{def,lef}``.
Pass ``--def`` and ``--lef`` to run on another macro-level DEF/LEF design and
export the resulting legal macro DEFs for downstream OpenROAD evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from qd_place import (
    QDPlaceConfig,
    export_openroad_def,
    load_openroad_design,
    make_openroad_backbone,
    run_qd_place,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--def", dest="def_path", default=str(ROOT / "examples/openroad_sample/sample.def"))
    parser.add_argument("--lef", dest="lef_paths", nargs="+", default=[str(ROOT / "examples/openroad_sample/sample.lef")])
    parser.add_argument("--macro-cells", nargs="*", default=None, help="Optional explicit list of macro cell names to place.")
    parser.add_argument("--all-lef-macros", action="store_true", help="Include non-CLASS-BLOCK LEF macros when --macro-cells is omitted.")
    parser.add_argument("--config", default=str(ROOT / "configs/demo.yaml"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--grid-x", type=int, default=20)
    parser.add_argument("--grid-y", type=int, default=20)
    parser.add_argument(
        "--manufacturing-grid-dbu",
        type=int,
        default=1,
        help="Manufacturing grid pitch in DBU for exported macro origins (e.g. 10 for Nangate45 at 2000 DBU/um).",
    )
    parser.add_argument("--output-dir", default=str(ROOT / "outputs/openroad_demo"))
    args = parser.parse_args()
    if args.manufacturing_grid_dbu <= 0:
        raise ValueError(f"--manufacturing-grid-dbu must be positive, got {args.manufacturing_grid_dbu}")

    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"config file must contain a YAML mapping: {args.config}")
    raw_grid = raw.get("behavior_grid", [64, 64])
    if not isinstance(raw_grid, list) or len(raw_grid) != 2:
        raise ValueError(f"behavior_grid must be a 2-element list, got {raw_grid!r}")
    bgrid = (int(raw_grid[0]), int(raw_grid[1]))

    cfg = QDPlaceConfig(
        seed=int(args.seed if args.seed is not None else raw.get("seed", 1)),
        budget=int(args.budget if args.budget is not None else raw.get("budget", 120)),
        warmup_size=int(raw.get("warmup_size", 40)),
        batch_size=int(raw.get("batch_size", 20)),
        bins_x=int(raw.get("bins_x", 6)),
        bins_y=int(raw.get("bins_y", 6)),
        parent_top_fraction=raw.get("parent_top_fraction", 0.25),
        output_k=int(raw.get("output_k", 8)),
        kmeans_n_init=int(raw.get("kmeans_n_init", 20)),
        clearance_fractions=tuple(
            float(v) for v in raw.get("clearance_fractions", [0.005, 0.01, 0.02, 0.04, 0.08])
        ),
    )
    if cfg.budget <= cfg.warmup_size:
        warnings.warn(
            f"budget ({cfg.budget}) <= warmup_size ({cfg.warmup_size}); "
            "no post-warmup search iterations will run.",
            UserWarning,
            stacklevel=1,
        )

    design = load_openroad_design(
        args.def_path,
        args.lef_paths,
        macro_cell_names=args.macro_cells,
        block_only=not args.all_lef_macros,
    )
    backbone = make_openroad_backbone(
        design,
        grid_x=args.grid_x,
        grid_y=args.grid_y,
        behavior_grid=bgrid,
        seed=cfg.seed,
    )
    result = run_qd_place(backbone, cfg)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("candidate_*.def"):
        stale.unlink()

    if len(result.selected) < cfg.output_k:
        warnings.warn(
            f"only {result.archive.occupied_cells} archive cells were occupied (< output_k={cfg.output_k}); "
            "no Cluster-K candidates were exported. Increase --budget or check archive bins.",
            UserWarning,
            stacklevel=1,
        )

    exported = []
    for rank, elite in enumerate(result.selected, start=1):
        def_out = out_dir / f"candidate_{rank:02d}.def"
        export_openroad_def(
            design,
            elite.placement,
            def_out,
            status="FIXED",
            manufacturing_grid_dbu=args.manufacturing_grid_dbu,
        )
        exported.append(
            {
                "rank": rank,
                "candidate_id": elite.candidate_id,
                "mp_hpwl_um": round(elite.hpwl, 3),
                "whitespace_width": round(elite.behavior[0], 6),
                "whitespace_connectivity": round(elite.behavior[1], 6),
                "cell": list(elite.cell),
                "def_file": def_out.name,
            }
        )

    manifest = {
        "design": design.name,
        "seed": cfg.seed,
        "parent_top_fraction": cfg.parent_top_fraction,
        "grid_x": args.grid_x,
        "grid_y": args.grid_y,
        "manufacturing_grid_dbu": args.manufacturing_grid_dbu,
        "macros": len(design.macro_sizes_um),
        "nets": len(design.nets),
        "die_um": [design.die_width_um, design.die_height_um],
        "evaluations": result.evaluations_used,
        "feasible_count": result.feasible_count,
        "output_k": cfg.output_k,
        "archive_occupied_cells": result.archive.occupied_cells,
        "archive_total_cells": result.archive.total_cells,
        "exported_candidates": exported,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"\nExported {len(exported)} legal OpenROAD DEF files to: {out_dir}")
    print("Next: evaluate candidate_*.def with scripts/eval_openroad_chipbench.sh (OpenROAD / ChiPBench).")


if __name__ == "__main__":
    main()
