"""Algorithm 1 (QD-Place): Quality-conditioned MAP-Elites with Cluster-K output."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Mapping, Optional, Protocol, Sequence

import numpy as np

from .archive import Elite, WarmupRangeBinner, WhitespaceArchive
from .descriptor import DEFAULT_CLEARANCE_FRACTIONS, whitespace_descriptor
from .selector import ClusterCandidate, normalize_behavior, select_cluster_k


@dataclass(frozen=True)
class PlacementEvaluation:
    """Result of decoding and evaluating one macro-placement candidate."""

    hpwl: Optional[float]
    feasible: bool
    placement: Mapping[str, tuple[float, float]]
    occupancy: Optional[np.ndarray] = None
    failure_reason: Optional[str] = None


class PlacementBackbone(Protocol):
    """Minimal search backbone interface (WireMask-EA / synthetic / OpenROAD).

    Genotypes are 2D ``int64`` arrays of shape ``(n_candidates, dim)``.
    """

    die_width: float
    die_height: float

    def sample(self, n_candidates: int) -> np.ndarray:
        """Sample ``n_candidates`` initial ``int64`` grid-guide genotypes."""

    def evaluate(self, candidates: np.ndarray) -> Sequence[PlacementEvaluation]:
        """Decode each genotype to a legal macro layout and compute raw MP-HPWL."""

    def vary(self, parent_pairs: np.ndarray) -> np.ndarray:
        """Apply crossover and mutation to ``(k, 2, dim)`` ``int64`` parent pairs."""


@dataclass(frozen=True)
class QDPlaceConfig:
    """Hyperparameters for QD-Place."""

    seed: int = 1
    budget: int = 1000
    warmup_size: int = 250
    batch_size: int = 50
    bins_x: int = 8
    bins_y: int = 8
    parent_top_fraction: Optional[float] = 0.25  # Set None or 1.0 for uniform MAP-Elites (U-ME)
    output_k: int = 8
    kmeans_n_init: int = 50
    clearance_fractions: tuple[float, ...] = DEFAULT_CLEARANCE_FRACTIONS


@dataclass
class QDPlaceResult:
    """Complete output of one QD-Place run."""

    archive: WhitespaceArchive
    binner: WarmupRangeBinner
    selected: list[Elite]
    evaluations_used: int
    feasible_count: int
    warmup_hash: str


def _as_int64_genotypes(candidates: np.ndarray, *, name: str) -> np.ndarray:
    arr = np.asarray(candidates)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must have an integer dtype, got {arr.dtype}")
    return np.ascontiguousarray(arr, dtype=np.int64)


def _batch_hash(candidates: np.ndarray) -> str:
    arr = _as_int64_genotypes(candidates, name="warmup_candidates")
    digest = hashlib.sha256()
    digest.update(repr(arr.shape).encode("ascii"))
    digest.update(b":")
    digest.update(arr.tobytes())
    return digest.hexdigest()


def _is_valid_evaluation(ev: PlacementEvaluation) -> bool:
    return (
        ev.feasible
        and ev.hpwl is not None
        and math.isfinite(float(ev.hpwl))
        and float(ev.hpwl) >= 0.0
        and ev.occupancy is not None
    )


def run_qd_place(
    backbone: PlacementBackbone,
    config: QDPlaceConfig,
    *,
    warmup_candidates: Optional[np.ndarray] = None,
    warmup_evaluations: Optional[Sequence[PlacementEvaluation]] = None,
) -> QDPlaceResult:
    """Execute Algorithm 1: warmup initialization, quality-conditioned reproduction, and Cluster-K readout."""
    if config.budget <= 0 or config.warmup_size <= 0 or config.batch_size <= 0:
        raise ValueError("budget, warmup_size, and batch_size must be positive")
    if config.bins_x <= 0 or config.bins_y <= 0:
        raise ValueError("bins_x and bins_y must be positive")
    if config.output_k <= 0 or config.kmeans_n_init <= 0:
        raise ValueError("output_k and kmeans_n_init must be positive")
    if warmup_candidates is None and warmup_evaluations is not None:
        raise ValueError("warmup_evaluations requires warmup_candidates")

    warmup_n = min(config.budget, config.warmup_size)
    id_width = max(5, len(str(config.budget)))
    rng = np.random.default_rng(config.seed)

    # 1. Warmup: evaluate initial candidates and calibrate warmup-range bin edges.
    if warmup_candidates is None:
        warmup_x = _as_int64_genotypes(backbone.sample(warmup_n), name="warmup_candidates")
    else:
        warmup_x = _as_int64_genotypes(warmup_candidates, name="warmup_candidates")
    if len(warmup_x) == 0 or len(warmup_x) > config.budget:
        raise ValueError(
            f"warmup_candidates length must be in [1, budget={config.budget}], got {len(warmup_x)}"
        )
    w_hash = _batch_hash(warmup_x)

    if warmup_evaluations is None:
        warmup_evals = list(backbone.evaluate(warmup_x))
    else:
        warmup_evals = list(warmup_evaluations)
    if len(warmup_evals) != len(warmup_x):
        raise ValueError(
            f"warmup_evaluations length ({len(warmup_evals)}) must match warmup_candidates ({len(warmup_x)})"
        )

    warmup_behaviors: list[tuple[float, float]] = []
    warmup_items: list[tuple[int, np.ndarray, PlacementEvaluation, tuple[float, float]]] = []
    for idx, (geno, ev) in enumerate(zip(warmup_x, warmup_evals), start=1):
        if _is_valid_evaluation(ev):
            assert ev.occupancy is not None
            desc = whitespace_descriptor(
                ev.occupancy,
                die_width=backbone.die_width,
                die_height=backbone.die_height,
                clearance_fractions=config.clearance_fractions,
            ).vector
            warmup_behaviors.append(desc)
            warmup_items.append((idx, geno, ev, desc))

    if not warmup_behaviors:
        raise RuntimeError("no feasible placements found during warmup")

    binner = WarmupRangeBinner.fit(warmup_behaviors, config.bins_x, config.bins_y)
    archive = WhitespaceArchive(config.bins_x, config.bins_y)
    for idx, geno, ev, desc in warmup_items:
        assert ev.hpwl is not None
        archive.insert(
            Elite(
                candidate_id=f"cand_{idx:0{id_width}d}",
                hpwl=float(ev.hpwl),
                behavior=desc,
                cell=binner.cell(desc),
                genotype=geno.copy(),
                placement=dict(ev.placement),
            )
        )

    evaluated = len(warmup_evals)
    feasible_count = len(warmup_items)

    # 2. Quality-conditioned MAP-Elites search loop.
    while evaluated < config.budget:
        batch_n = min(config.batch_size, config.budget - evaluated)
        n_pairs = (batch_n + 1) // 2
        parent_pairs = archive.sample_parent_pairs(
            n_pairs, rng, top_fraction=config.parent_top_fraction
        )
        pair_array = np.asarray(
            [[p1.genotype, p2.genotype] for p1, p2 in parent_pairs], dtype=np.int64
        )
        offspring = _as_int64_genotypes(backbone.vary(pair_array), name="offspring")[:batch_n]
        if len(offspring) == 0:
            raise RuntimeError("backbone.vary returned zero offspring")
        off_evals = list(backbone.evaluate(offspring))
        if len(off_evals) != len(offspring):
            raise RuntimeError(
                f"backbone.evaluate returned {len(off_evals)} results for {len(offspring)} offspring"
            )

        for geno, ev in zip(offspring, off_evals):
            evaluated += 1
            if not _is_valid_evaluation(ev):
                continue
            assert ev.hpwl is not None and ev.occupancy is not None
            feasible_count += 1
            desc = whitespace_descriptor(
                ev.occupancy,
                die_width=backbone.die_width,
                die_height=backbone.die_height,
                clearance_fractions=config.clearance_fractions,
            ).vector
            archive.insert(
                Elite(
                    candidate_id=f"cand_{evaluated:0{id_width}d}",
                    hpwl=float(ev.hpwl),
                    behavior=desc,
                    cell=binner.cell(desc),
                    genotype=geno.copy(),
                    placement=dict(ev.placement),
                )
            )

    # 3. Cluster-K output selection in warmup-normalized behavior space.
    elites = sorted(archive.elites.values(), key=lambda e: (e.hpwl, e.candidate_id))
    selected: list[Elite] = []
    if len(elites) >= config.output_k:
        cluster_inputs = [
            ClusterCandidate(
                candidate_id=e.candidate_id,
                mp_hpwl=e.hpwl,
                behavior=normalize_behavior(e.behavior, binner.lower, binner.upper),
            )
            for e in elites
        ]
        sel = select_cluster_k(
            cluster_inputs,
            root_seed=config.seed,
            n_clusters=config.output_k,
            n_init=config.kmeans_n_init,
        )
        selected = [elites[i] for i in sel.selected_indices]

    return QDPlaceResult(
        archive=archive,
        binner=binner,
        selected=selected,
        evaluations_used=evaluated,
        feasible_count=feasible_count,
        warmup_hash=w_hash,
    )
