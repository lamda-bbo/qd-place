"""Behavior-indexed MP-HPWL MAP-Elites archive with warmup-range discretization."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

Cell = Tuple[int, int]


@dataclass(frozen=True)
class Elite:
    """One legal archive elite stored per occupied whitespace niche."""

    candidate_id: str
    hpwl: float
    behavior: tuple[float, float]
    cell: Cell
    genotype: np.ndarray
    placement: Mapping[str, tuple[float, float]]


@dataclass(frozen=True)
class WarmupRangeBinner:
    """Equal-width bin edges calibrated once from warmup descriptors."""

    edges_x: np.ndarray
    edges_y: np.ndarray

    @classmethod
    def fit(cls, behaviors: Sequence[tuple[float, float]], bins_x: int, bins_y: int) -> "WarmupRangeBinner":
        if int(bins_x) <= 0 or int(bins_y) <= 0:
            raise ValueError("bins_x and bins_y must be positive")
        arr = np.asarray(behaviors, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] == 0 or not np.all(np.isfinite(arr)):
            raise ValueError("behaviors must be a non-empty finite (N, 2) array")
        low = arr.min(axis=0)
        high = arr.max(axis=0)
        high = np.where(high <= low, low + 1e-9, high)
        return cls(
            edges_x=np.linspace(float(low[0]), float(high[0]), int(bins_x) + 1),
            edges_y=np.linspace(float(low[1]), float(high[1]), int(bins_y) + 1),
        )

    @property
    def lower(self) -> tuple[float, float]:
        return (float(self.edges_x[0]), float(self.edges_y[0]))

    @property
    def upper(self) -> tuple[float, float]:
        return (float(self.edges_x[-1]), float(self.edges_y[-1]))

    def cell(self, behavior: tuple[float, float]) -> Cell:
        bx, by = float(behavior[0]), float(behavior[1])
        cx = int(np.clip(np.searchsorted(self.edges_x[1:-1], bx, side="right"), 0, len(self.edges_x) - 2))
        cy = int(np.clip(np.searchsorted(self.edges_y[1:-1], by, side="right"), 0, len(self.edges_y) - 2))
        return (cx, cy)


class WhitespaceArchive:
    """2D one-elite-per-cell archive minimizing raw MP-HPWL."""

    def __init__(self, bins_x: int = 8, bins_y: int = 8) -> None:
        if int(bins_x) <= 0 or int(bins_y) <= 0:
            raise ValueError("archive dimensions must be positive")
        self.bins_x = int(bins_x)
        self.bins_y = int(bins_y)
        self.elites: Dict[Cell, Elite] = {}

    @property
    def total_cells(self) -> int:
        return self.bins_x * self.bins_y

    @property
    def occupied_cells(self) -> int:
        return len(self.elites)

    def insert(self, elite: Elite) -> bool:
        """Retain the strictly lowest-HPWL elite in ``elite.cell``."""
        cx, cy = int(elite.cell[0]), int(elite.cell[1])
        if not (0 <= cx < self.bins_x and 0 <= cy < self.bins_y):
            raise ValueError(f"cell {(cx, cy)} out of bounds for {self.bins_x}x{self.bins_y} archive")
        if not isfinite(elite.hpwl) or elite.hpwl < 0.0:
            return False
        incumbent = self.elites.get((cx, cy))
        if incumbent is None or elite.hpwl < incumbent.hpwl:
            self.elites[(cx, cy)] = elite
            return True
        return False

    def sample_parent_pairs(
        self,
        n_pairs: int,
        rng: np.random.Generator,
        *,
        top_fraction: Optional[float] = 0.25,
    ) -> list[tuple[Elite, Elite]]:
        """Sample parent pairs uniformly from the best-HPWL ``top_fraction`` of occupied cells."""
        if int(n_pairs) < 0:
            raise ValueError("n_pairs must be non-negative")
        if not self.elites:
            raise RuntimeError("cannot sample parents from an empty archive")
        ranked = sorted(self.elites.values(), key=lambda e: (e.hpwl, e.candidate_id))
        if top_fraction is not None:
            frac = float(top_fraction)
            if not isfinite(frac) or not (0.0 < frac <= 1.0):
                raise ValueError("top_fraction must be finite and in (0, 1]")
            pool_size = max(1, ceil(frac * len(ranked))) if frac < 1.0 else len(ranked)
            pool = ranked[:pool_size]
        else:
            pool = ranked

        pairs: list[tuple[Elite, Elite]] = []
        for _ in range(int(n_pairs)):
            i = int(rng.integers(len(pool)))
            j = int(rng.integers(len(pool)))
            pairs.append((pool[i], pool[j]))
        return pairs

    def coverage(self) -> float:
        return self.occupied_cells / self.total_cells

    def best_hpwl(self) -> Optional[float]:
        if not self.elites:
            return None
        return min(e.hpwl for e in self.elites.values())

    def hqd(self, reference_hpwl: float, tau: float = 0.05) -> float:
        """Fraction of all archive cells whose elite is within ``(1 + tau) * reference_hpwl``."""
        ref = float(reference_hpwl)
        tau_val = float(tau)
        if not isfinite(ref) or ref <= 0.0:
            raise ValueError("reference_hpwl must be positive and finite")
        if not isfinite(tau_val) or tau_val < 0.0:
            raise ValueError("tau must be finite and non-negative")
        threshold = ref * (1.0 + tau_val)
        count = sum(1 for e in self.elites.values() if e.hpwl <= threshold)
        return count / self.total_cells

    def nqd(self, reference_hpwl: float, gamma: float = 0.10) -> float:
        """Quality-weighted archive score linearly decaying to 0 at ``(1 + gamma) * reference_hpwl``."""
        ref = float(reference_hpwl)
        gamma_val = float(gamma)
        if not isfinite(ref) or ref <= 0.0:
            raise ValueError("reference_hpwl must be positive and finite")
        if not isfinite(gamma_val) or gamma_val <= 0.0:
            raise ValueError("gamma must be positive and finite")
        denom = gamma_val * ref
        total = 0.0
        for e in self.elites.values():
            q = ((1.0 + gamma_val) * ref - e.hpwl) / denom
            total += min(1.0, max(0.0, q))
        return total / self.total_cells
