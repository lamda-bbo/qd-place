#!/usr/bin/env python3
"""Minimal standalone demo: run QD-Place (and U-ME) on the built-in synthetic benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from qd_place import QDPlaceConfig, make_synthetic_backbone, run_qd_place


def _load_qd_config(
    path: Path,
    seed: int | None,
    budget: int | None,
    parent_top_fraction: float | None,
) -> tuple[QDPlaceConfig, tuple[int, int]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"config file must contain a YAML mapping: {path}")
    raw_grid = raw.get("behavior_grid", [64, 64])
    if not isinstance(raw_grid, list) or len(raw_grid) != 2:
        raise ValueError(f"behavior_grid must be a 2-element list, got {raw_grid!r}")
    grid = (int(raw_grid[0]), int(raw_grid[1]))
    cfg = QDPlaceConfig(
        seed=int(seed if seed is not None else raw.get("seed", 1)),
        budget=int(budget if budget is not None else raw.get("budget", 120)),
        warmup_size=int(raw.get("warmup_size", 40)),
        batch_size=int(raw.get("batch_size", 20)),
        bins_x=int(raw.get("bins_x", 6)),
        bins_y=int(raw.get("bins_y", 6)),
        parent_top_fraction=(
            parent_top_fraction
            if parent_top_fraction is not None
            else raw.get("parent_top_fraction", 0.25)
        ),
        output_k=int(raw.get("output_k", 8)),
        kmeans_n_init=int(raw.get("kmeans_n_init", 20)),
        clearance_fractions=tuple(
            float(v) for v in raw.get("clearance_fractions", [0.005, 0.01, 0.02, 0.04, 0.08])
        ),
    )
    return cfg, grid


def _save_outputs(out_dir: Path, result) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "archive.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cell_x", "cell_y", "candidate_id", "mp_hpwl", "width", "connectivity"])
        for (cx, cy), elite in sorted(result.archive.elites.items()):
            w.writerow(
                [
                    cx,
                    cy,
                    elite.candidate_id,
                    f"{elite.hpwl:.3f}",
                    f"{elite.behavior[0]:.6f}",
                    f"{elite.behavior[1]:.6f}",
                ]
            )

    selected_payload = [
        {
            "rank": idx,
            "candidate_id": elite.candidate_id,
            "mp_hpwl": elite.hpwl,
            "whitespace_width": elite.behavior[0],
            "whitespace_connectivity": elite.behavior[1],
            "cell": list(elite.cell),
            "placement": {k: list(v) for k, v in sorted(elite.placement.items())},
        }
        for idx, elite in enumerate(result.selected, start=1)
    ]
    (out_dir / "cluster_k_placements.json").write_text(
        json.dumps(selected_payload, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/demo.yaml"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--output-dir", default=str(ROOT / "outputs/synthetic_demo"))
    args = parser.parse_args()

    qd_cfg, bgrid = _load_qd_config(Path(args.config), args.seed, args.budget, None)
    if qd_cfg.budget <= qd_cfg.warmup_size:
        warnings.warn(
            f"budget ({qd_cfg.budget}) <= warmup_size ({qd_cfg.warmup_size}); "
            "no post-warmup search iterations will run.",
            UserWarning,
            stacklevel=1,
        )
    ume_cfg = QDPlaceConfig(**{**qd_cfg.__dict__, "parent_top_fraction": None})

    # Share identical warmup across QD-Place and uniform-parent MAP-Elites (U-ME).
    warmup_backbone = make_synthetic_backbone(seed=qd_cfg.seed, behavior_grid=bgrid)
    warmup_x = warmup_backbone.sample(min(qd_cfg.budget, qd_cfg.warmup_size))
    warmup_evals = list(warmup_backbone.evaluate(warmup_x))

    qd_res = run_qd_place(
        make_synthetic_backbone(seed=qd_cfg.seed, behavior_grid=bgrid),
        qd_cfg,
        warmup_candidates=warmup_x,
        warmup_evaluations=warmup_evals,
    )
    ume_res = run_qd_place(
        make_synthetic_backbone(seed=ume_cfg.seed, behavior_grid=bgrid),
        ume_cfg,
        warmup_candidates=warmup_x,
        warmup_evaluations=warmup_evals,
    )

    qd_best = qd_res.archive.best_hpwl()
    ume_best = ume_res.archive.best_hpwl()
    if qd_best is None or ume_best is None:
        raise RuntimeError("archive is unexpectedly empty after run_qd_place")
    ref_hpwl = min(qd_best, ume_best)
    out_root = Path(args.output_dir)
    _save_outputs(out_root / "qd_place", qd_res)
    _save_outputs(out_root / "u_me", ume_res)

    if qd_cfg.parent_top_fraction is not None and qd_cfg.parent_top_fraction < 1.0:
        qd_label = f"QD-Place (top-{qd_cfg.parent_top_fraction * 100:.0f}%)"
    else:
        qd_label = "QD-Place (uniform)"

    summary = {}
    for label, res in ((qd_label, qd_res), ("U-ME (uniform)", ume_res)):
        summary[label] = {
            "evaluations": res.evaluations_used,
            "occupied_cells": f"{res.archive.occupied_cells}/{res.archive.total_cells}",
            "coverage_pct": round(res.archive.coverage() * 100.0, 2),
            "hqd5_pct": round(res.archive.hqd(ref_hpwl, tau=0.05) * 100.0, 2),
            "nqd10_pct": round(res.archive.nqd(ref_hpwl, gamma=0.10) * 100.0, 2),
            "best_hpwl": round(float(res.archive.best_hpwl() or 0.0), 2),
            "cluster_k_selected": len(res.selected),
        }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved archive and Cluster-{qd_cfg.output_k} placements to: {out_root}")


if __name__ == "__main__":
    main()
