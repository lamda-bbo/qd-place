#!/usr/bin/env python3
"""Unit, edge-case, and end-to-end checks for QD-Place and OpenROAD DEF export."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

from qd_place import (
    ClusterCandidate,
    Elite,
    GridGuideBackbone,
    MacroSpec,
    NetSpec,
    PlacementEvaluation,
    QDPlaceConfig,
    WhitespaceArchive,
    export_openroad_def,
    load_openroad_design,
    make_openroad_backbone,
    make_synthetic_backbone,
    normalize_behavior,
    occupancy_from_rectangles,
    run_qd_place,
    select_cluster_k,
    whitespace_descriptor,
)
from qd_place.openroad_io import parse_lef_macro_sizes

ROOT = Path(__file__).resolve().parents[1]


def _expect_error(exc_type: type[BaseException], fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"expected {exc_type.__name__} from {fn.__name__}")


def test_whitespace_descriptor_equal_area_separation() -> None:
    """Equal free-area layouts with different channel width and connectivity must separate."""
    open_mask = np.zeros((40, 40), dtype=bool)
    open_mask[:, :10] = True  # single wide 40x30 free block (1200 free cells)

    split_mask = np.zeros((40, 40), dtype=bool)
    split_mask[:, 15:25] = True  # two disconnected 40x15 free pockets (1200 free cells)

    corridor_mask = np.zeros((40, 40), dtype=bool)
    for col in (4, 8, 12, 16, 20, 24, 28, 32, 36, 39):
        corridor_mask[:, col] = True  # narrow channels (1200 free cells)

    assert int((~open_mask).sum()) == int((~split_mask).sum()) == int((~corridor_mask).sum()) == 1200

    d_open = whitespace_descriptor(open_mask)
    d_split = whitespace_descriptor(split_mask)
    d_corr = whitespace_descriptor(corridor_mask)

    assert d_open.width > d_corr.width
    assert d_open.connectivity > d_split.connectivity
    assert 0.0 <= d_open.width <= 1.0 and 0.0 <= d_open.connectivity <= 1.0

    # Scale invariance across die sizes.
    d_scaled = whitespace_descriptor(open_mask, die_width=10_000.0, die_height=10_000.0)
    assert abs(d_open.width - d_scaled.width) < 1e-12
    assert abs(d_open.connectivity - d_scaled.connectivity) < 1e-12

    # Grid-aligned rectangles must not spill into adjacent cells, and NaN must be rejected.
    occ = occupancy_from_rectangles([(0.0, 0.0, 10.0, 10.0)], 100.0, 100.0, grid_shape=(10, 10))
    assert int(occ.sum()) == 1 and bool(occ[0, 0])
    _expect_error(ValueError, occupancy_from_rectangles, [(float("nan"), 0.0, 10.0, 10.0)], 100.0, 100.0)


def test_cluster_k_determinism_and_label_order() -> None:
    """Cluster-K must be deterministic, order-invariant, and align labels to caller input order."""
    pts = [
        ClusterCandidate(f"c{i:02d}", mp_hpwl=100.0 + i * 3.0, behavior=(0.05 * (i % 5), 0.2 * (i // 5)))
        for i in range(20)
    ]
    rev_pts = list(reversed(pts))
    sel1 = select_cluster_k(pts, root_seed=1, n_clusters=8, n_init=20)
    sel2 = select_cluster_k(rev_pts, root_seed=1, n_clusters=8, n_init=20)

    ids1 = [pts[i].candidate_id for i in sel1.selected_indices]
    ids2 = [rev_pts[i].candidate_id for i in sel2.selected_indices]
    assert len(ids1) == 8 and len(set(ids1)) == 8
    assert ids1[0] == "c00"  # global best HPWL retained first
    assert ids1 == ids2

    # Labels must index into the caller's original candidates sequence.
    assert len(sel1.labels) == len(pts)
    assert sel2.labels == tuple(reversed(sel1.labels))
    for idx in sel2.selected_indices:
        assert 0 <= sel2.labels[idx] < 8
    assert len({sel2.labels[idx] for idx in sel2.selected_indices}) == 8

    # Guard invalid arguments.
    _expect_error(ValueError, select_cluster_k, pts, root_seed=1, n_clusters=8, n_init=0)
    _expect_error(ValueError, select_cluster_k, pts, root_seed=1, n_clusters=8, quality_pool_size=0)
    bad_pts = list(pts)
    bad_pts[0] = ClusterCandidate("c00", mp_hpwl=float("nan"), behavior=(0.0, 0.0))
    _expect_error(ValueError, select_cluster_k, bad_pts, root_seed=1, n_clusters=8)


def test_archive_validation_guards() -> None:
    """Archive metrics and sampling must reject invalid parameters cleanly."""
    archive = WhitespaceArchive(4, 4)
    elite = Elite("cand_00001", 50.0, (0.2, 0.8), (0, 0), np.array([1, 2], dtype=np.int64), {"M0": (0.0, 0.0)})
    assert archive.insert(elite)
    assert not archive.insert(Elite("cand_00002", float("nan"), (0.2, 0.8), (0, 0), np.array([1, 2]), {}))
    _expect_error(ValueError, archive.insert, Elite("bad_cell", 10.0, (0.2, 0.8), (4, 0), np.array([1, 2]), {}))

    rng = np.random.default_rng(1)
    _expect_error(ValueError, archive.sample_parent_pairs, 2, rng, top_fraction=1.5)
    _expect_error(ValueError, archive.sample_parent_pairs, 2, rng, top_fraction=float("nan"))
    _expect_error(ValueError, archive.sample_parent_pairs, 2, rng, top_fraction=0.0)
    _expect_error(ValueError, archive.hqd, 0.0)
    _expect_error(ValueError, archive.nqd, 0.0)
    _expect_error(ValueError, archive.nqd, 50.0, gamma=0.0)
    assert archive.hqd(50.0) == 1.0 / 16.0
    assert archive.nqd(50.0) == 1.0 / 16.0


def test_qd_place_algorithm_budget_and_edge_guards() -> None:
    """Algorithm 1 must respect exact budget, shared warmup, and reject non-finite/mismatched inputs."""
    cfg_qd = QDPlaceConfig(seed=1, budget=100, warmup_size=40, batch_size=20, bins_x=6, bins_y=6, output_k=8, kmeans_n_init=10)
    cfg_ume = QDPlaceConfig(**{**cfg_qd.__dict__, "parent_top_fraction": None})

    wb = make_synthetic_backbone(seed=1, behavior_grid=(48, 48))
    wx = wb.sample(cfg_qd.warmup_size)
    we = list(wb.evaluate(wx))

    r_qd = run_qd_place(make_synthetic_backbone(seed=1, behavior_grid=(48, 48)), cfg_qd, warmup_candidates=wx, warmup_evaluations=we)
    r_ume = run_qd_place(make_synthetic_backbone(seed=1, behavior_grid=(48, 48)), cfg_ume, warmup_candidates=wx, warmup_evaluations=we)

    assert r_qd.evaluations_used == 100
    assert r_ume.evaluations_used == 100
    assert r_qd.warmup_hash == r_ume.warmup_hash
    assert len(r_qd.selected) == 8
    assert r_qd.archive.best_hpwl() is not None
    norm = normalize_behavior(r_qd.selected[0].behavior, r_qd.binner.lower, r_qd.binner.upper)
    assert all(0.0 <= v <= 1.0 for v in norm)

    # Non-finite HPWL in warmup must be skipped cleanly rather than poisoning archive/feasible_count.
    bad_we = list(we)
    bad_we[0] = PlacementEvaluation(hpwl=float("nan"), feasible=True, placement={}, occupancy=we[0].occupancy)
    r_clean = run_qd_place(
        make_synthetic_backbone(seed=1, behavior_grid=(48, 48)),
        QDPlaceConfig(seed=1, budget=40, warmup_size=40, batch_size=20, bins_x=4, bins_y=4, output_k=2, kmeans_n_init=5),
        warmup_candidates=wx,
        warmup_evaluations=bad_we,
    )
    assert r_clean.feasible_count == len(we) - 1

    # Reject mismatched warmup arguments and float genotypes.
    _expect_error(ValueError, run_qd_place, wb, cfg_qd, warmup_evaluations=we)
    _expect_error(ValueError, run_qd_place, wb, cfg_qd, warmup_candidates=wx.astype(float))
    _expect_error(ValueError, run_qd_place, wb, cfg_qd, warmup_candidates=wx, warmup_evaluations=we[:-1])


def test_openroad_def_roundtrip_and_edge_cases() -> None:
    """OpenROAD DEF/LEF parser/exporter must handle comments, CLASS BLOCK, rotation, UNPLACED, and grid snap."""
    sample_def = ROOT / "examples/openroad_sample/sample.def"
    sample_lef = ROOT / "examples/openroad_sample/sample.lef"
    design = load_openroad_design(sample_def, [sample_lef])
    assert len(design.macro_sizes_um) == 12
    assert len(design.nets) == 14

    backbone = make_openroad_backbone(design, grid_x=20, grid_y=20, behavior_grid=(48, 48), seed=1)
    cfg = QDPlaceConfig(seed=1, budget=80, warmup_size=40, batch_size=20, bins_x=6, bins_y=6, output_k=8, kmeans_n_init=10)
    res = run_qd_place(backbone, cfg)
    assert len(res.selected) == 8

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        for rank, elite in enumerate(res.selected, start=1):
            exported = export_openroad_def(design, elite.placement, out_dir / f"cand_{rank:02d}.def")
            assert exported.is_file()
            text = exported.read_text(encoding="utf-8")
            assert "+ FIXED (" in text
            reloaded = load_openroad_design(exported, [sample_lef])
            assert len(reloaded.macro_sizes_um) == 12

        # Edge-case LEF/DEF: comments, no-space semicolons, CLASS CORE & COVER filtering, E-rotation, UNPLACED, negative origin, grid snap.
        edge_lef = out_dir / "edge.lef"
        edge_lef.write_text(
            "# comment header\n"
            "MACRO INV_X1\n  CLASS CORE;\n  SIZE 0.5 BY 1.0 ;\nEND INV_X1\n"
            "MACRO MEM_RECT\n  CLASS BLOCK;\n  SIZE 30.0 BY 10.0 ;\nEND MEM_RECT\n"
            "END LIBRARY\n",
            encoding="utf-8",
        )
        assert parse_lef_macro_sizes([edge_lef], block_only=True) == {"MEM_RECT": (30.0, 10.0)}
        assert set(parse_lef_macro_sizes([edge_lef], block_only=False)) == {"INV_X1", "MEM_RECT"}

        edge_def = out_dir / "edge.def"
        edge_def.write_text(
            "# comment in DEF\n"
            "VERSION 5.8 ;\nDESIGN edge_case;\nUNITS DISTANCE MICRONS 1000 ;\n"
            "DIEAREA ( -10000 -10000 ) ( 90000 90000 ) ;\n"
            "COMPONENTS 4 ;\n"
            "# - fake_inst MEM_RECT + PLACED ( 0 0 ) N ;\n"
            "- u_std INV_X1 + PLACED ( 0 0 ) N ;\n"
            "- u_cov MEM_RECT + COVER ( 0 0 ) N ;\n"
            "- u_rot MEM_RECT + PLACED ( 0 0 ) E ;\n"
            "- u_unp MEM_RECT + UNPLACED ;\n"
            "END COMPONENTS\n"
            "NETS 1 ;\n"
            "- n0 ( u_rot P0 ) ( u_unp P0 ) ;\n"
            "END NETS\n"
            "END DESIGN\n",
            encoding="utf-8",
        )
        edge_design = load_openroad_design(edge_def, [edge_lef])
        assert edge_design.name == "edge_case"
        assert set(edge_design.macro_sizes_um) == {"u_rot", "u_unp"}
        # Rotated E swaps 30x10 -> 10x30.
        assert edge_design.macro_sizes_um["u_rot"] == (10.0, 30.0)
        assert edge_design.macro_sizes_um["u_unp"] == (30.0, 10.0)

        out_edge = export_openroad_def(
            edge_design,
            {"u_rot": (1.004, 2.006), "u_unp": (40.0, 40.0)},
            out_dir / "edge_out.def",
            manufacturing_grid_dbu=10,
        )
        out_text = out_edge.read_text(encoding="utf-8")
        assert "+ UNPLACED" not in out_text
        assert "- u_cov MEM_RECT + COVER ( 0 0 ) N ;" in out_text
        assert "# - fake_inst MEM_RECT + PLACED ( 0 0 ) N ;" in out_text
        # -10000 + 1004 -> -8996 -> snapped to -9000 (divisible by 10); -10000 + 2006 -> -7994 -> -7990
        assert "- u_rot MEM_RECT + FIXED ( -9000 -7990 ) E ;" in out_text
        assert "- u_unp MEM_RECT + FIXED ( 30000 30000 ) N ;" in out_text

        # Overlap and out-of-bounds must be rejected.
        _expect_error(
            ValueError,
            export_openroad_def,
            edge_design,
            {"u_rot": (0.0, 0.0), "u_unp": (5.0, 5.0)},
            out_dir / "overlap.def",
        )
        _expect_error(
            ValueError,
            export_openroad_def,
            edge_design,
            {"u_rot": (95.0, 0.0), "u_unp": (40.0, 40.0)},
            out_dir / "oob.def",
        )
        _expect_error(
            ValueError,
            export_openroad_def,
            edge_design,
            {"u_rot": (0.0, 0.0), "u_unp": (40.0, 40.0)},
            out_dir / "bad_grid.def",
            manufacturing_grid_dbu=0,
        )


def test_scale_invariant_synthetic_backbone() -> None:
    """GridGuideBackbone decoding must be invariant to uniform scaling of die and macro sizes."""
    m_small = [MacroSpec("A", 2, 2, 20.0, 20.0), MacroSpec("B", 2, 2, 20.0, 20.0)]
    m_large = [MacroSpec("A", 2, 2, 2000.0, 2000.0), MacroSpec("B", 2, 2, 2000.0, 2000.0)]
    nets = [NetSpec("n0", (0, 1), 1.0)]
    bb_small = GridGuideBackbone(m_small, nets, die_width=100.0, die_height=100.0, grid_x=10, grid_y=10, behavior_grid=(32, 32), seed=1)
    bb_large = GridGuideBackbone(m_large, nets, die_width=10000.0, die_height=10000.0, grid_x=10, grid_y=10, behavior_grid=(32, 32), seed=1)
    cand = bb_small.sample(4)
    ev_small = bb_small.evaluate(cand)
    ev_large = bb_large.evaluate(cand)
    for es, el in zip(ev_small, ev_large):
        assert es.feasible and el.feasible
        assert es.hpwl is not None and el.hpwl is not None
        assert abs(el.hpwl - 100.0 * es.hpwl) < 1e-6


def test_demo_scripts_cli() -> None:
    """Demo scripts and OpenROAD evaluation dry-run must execute cleanly from fresh output dirs."""
    with tempfile.TemporaryDirectory() as tmp:
        syn_out = Path(tmp) / "syn"
        or_out = Path(tmp) / "openroad"
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/run_demo.py"), "--budget", "80", "--output-dir", str(syn_out)],
            check=True,
        )
        assert (syn_out / "summary.json").is_file()
        assert (syn_out / "qd_place/cluster_k_placements.json").is_file()
        assert (syn_out / "u_me/cluster_k_placements.json").is_file()

        subprocess.run(
            [sys.executable, str(ROOT / "scripts/run_openroad_demo.py"), "--budget", "80", "--output-dir", str(or_out)],
            check=True,
        )
        manifest = json.loads((or_out / "manifest.json").read_text(encoding="utf-8"))
        assert len(manifest["exported_candidates"]) == 8
        assert manifest["seed"] == 1
        assert manifest["manufacturing_grid_dbu"] == 1
        for item in manifest["exported_candidates"]:
            assert (or_out / item["def_file"]).is_file()

        dry = subprocess.run(
            [
                "bash",
                str(ROOT / "scripts/eval_openroad_chipbench.sh"),
                "--chipbench-root",
                "/tmp/chipbench",
                "--design-config",
                "flow/designs/nangate45/ariane133/config.mk",
                "--def-dir",
                str(or_out),
                "--tag",
                "smoke_test",
                "--dry-run",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "smoke_test_candidate_01" in dry.stdout
        assert "smoke_test_candidate_08" in dry.stdout


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        test_whitespace_descriptor_equal_area_separation()
        test_cluster_k_determinism_and_label_order()
        test_archive_validation_guards()
        test_qd_place_algorithm_budget_and_edge_guards()
        test_openroad_def_roundtrip_and_edge_cases()
        test_scale_invariant_synthetic_backbone()
        test_demo_scripts_cli()
    print("All QD-Place tests passed.")
