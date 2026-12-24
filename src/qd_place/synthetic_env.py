"""Self-contained synthetic grid-guide macro-placement environment for demos and tests."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .algorithm import PlacementEvaluation
from .descriptor import occupancy_from_rectangles


@dataclass(frozen=True)
class MacroSpec:
    name: str
    grid_w: int
    grid_h: int
    width: float
    height: float


@dataclass(frozen=True)
class NetSpec:
    name: str
    macros: tuple[int, ...]
    weight: float = 1.0


class GridGuideBackbone:
    """Sequential grid-guide legal macro-placement backbone with WireMask-style variation."""

    def __init__(
        self,
        macros: Sequence[MacroSpec],
        nets: Sequence[NetSpec],
        *,
        die_width: float,
        die_height: float,
        grid_x: int = 20,
        grid_y: int = 20,
        behavior_grid: tuple[int, int] = (64, 64),
        seed: int = 1,
        mutation_macros: int = 4,
    ) -> None:
        self.die_width = float(die_width)
        self.die_height = float(die_height)
        self.grid_x = int(grid_x)
        self.grid_y = int(grid_y)
        if not (math.isfinite(self.die_width) and self.die_width > 0.0 and math.isfinite(self.die_height) and self.die_height > 0.0):
            raise ValueError("die_width and die_height must be positive and finite")
        if self.grid_x <= 0 or self.grid_y <= 0:
            raise ValueError("grid_x and grid_y must be positive")
        if int(behavior_grid[0]) <= 0 or int(behavior_grid[1]) <= 0:
            raise ValueError("behavior_grid dimensions must be positive")
        if not macros:
            raise ValueError("macros must be non-empty")
        if len({m.name for m in macros}) != len(macros):
            raise ValueError("macro names must be distinct")
        for m in macros:
            if m.grid_w <= 0 or m.grid_h <= 0 or not (math.isfinite(m.width) and m.width > 0.0 and math.isfinite(m.height) and m.height > 0.0):
                raise ValueError(f"invalid macro dimensions for {m.name!r}")

        self.cell_w = self.die_width / self.grid_x
        self.cell_h = self.die_height / self.grid_y
        self._cell_scale = 0.5 * (self.cell_w + self.cell_h)
        self.behavior_grid = (int(behavior_grid[0]), int(behavior_grid[1]))
        self.mutation_macros = int(mutation_macros)
        self._sample_rng = np.random.default_rng(int(seed) + 10_007)
        self._vary_rng = np.random.default_rng(int(seed) + 20_011)

        # Area-ranked macro order (largest first) matches WireMask sequential decoding.
        order = sorted(range(len(macros)), key=lambda i: (-macros[i].width * macros[i].height, macros[i].name))
        old_to_new = {old: new for new, old in enumerate(order)}
        self.macros: tuple[MacroSpec, ...] = tuple(macros[i] for i in order)
        self.node_cnt = len(self.macros)
        self.n_dim = 2 * self.node_cnt
        self.nets: tuple[NetSpec, ...] = tuple(
            NetSpec(n.name, tuple(old_to_new[m] for m in n.macros), n.weight) for n in nets
        )
        self._macro_nets: tuple[tuple[int, ...], ...] = tuple(
            tuple(ni for ni, net in enumerate(self.nets) if mi in net.macros)
            for mi in range(self.node_cnt)
        )

    def sample(self, n_candidates: int) -> np.ndarray:
        n = int(n_candidates)
        if n <= 0:
            raise ValueError("n_candidates must be positive")
        xs = np.empty((n, self.node_cnt), dtype=np.int64)
        ys = np.empty((n, self.node_cnt), dtype=np.int64)
        for i, macro in enumerate(self.macros):
            xs[:, i] = self._sample_rng.integers(0, max(1, self.grid_x - macro.grid_w + 1), size=n, dtype=np.int64)
            ys[:, i] = self._sample_rng.integers(0, max(1, self.grid_y - macro.grid_h + 1), size=n, dtype=np.int64)
        return np.hstack([xs, ys])

    def vary(self, parent_pairs: np.ndarray) -> np.ndarray:
        """Uniform crossover + shuffle mutation (controlled by ``mutation_macros``)."""
        pairs = np.asarray(parent_pairs, dtype=np.int64)
        offspring = np.empty((pairs.shape[0] * 2, self.n_dim), dtype=np.int64)
        for idx in range(pairs.shape[0]):
            p1, p2 = pairs[idx, 0], pairs[idx, 1]
            mask = self._vary_rng.random(self.n_dim) < 0.5
            c1 = np.where(mask, p1, p2).copy()
            c2 = np.where(mask, p2, p1).copy()
            offspring[2 * idx] = self._shuffle_mutate(c1)
            offspring[2 * idx + 1] = self._shuffle_mutate(c2)
        return offspring

    def _shuffle_mutate(self, genotype: np.ndarray) -> np.ndarray:
        k = min(self.mutation_macros, self.node_cnt)
        if k < 2:
            return genotype
        chosen = self._vary_rng.choice(self.node_cnt, size=k, replace=False)
        perm = self._vary_rng.permutation(chosen)
        out = genotype.copy()
        out[chosen] = genotype[perm]
        out[chosen + self.node_cnt] = genotype[perm + self.node_cnt]
        return out

    def evaluate(self, candidates: np.ndarray) -> Sequence[PlacementEvaluation]:
        matrix = np.asarray(candidates, dtype=np.int64)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        return [self._decode_one(row) for row in matrix]

    def _decode_one(self, genotype: np.ndarray) -> PlacementEvaluation:
        occupied = np.zeros((self.grid_y, self.grid_x), dtype=bool)
        placed_centers: dict[int, tuple[float, float]] = {}
        placement: dict[str, tuple[float, float]] = {}
        rects: list[tuple[float, float, float, float]] = []

        for idx, macro in enumerate(self.macros):
            max_x = self.grid_x - macro.grid_w
            max_y = self.grid_y - macro.grid_h
            if max_x < 0 or max_y < 0:
                return PlacementEvaluation(None, False, placement, None, "macro_exceeds_die")
            gx = int(np.clip(genotype[idx], 0, max_x))
            gy = int(np.clip(genotype[idx + self.node_cnt], 0, max_y))
            best_origin: tuple[int, int] | None = None
            best_score: tuple[float, float, int, int] | None = None

            for cx in range(max_x + 1):
                for cy in range(max_y + 1):
                    if occupied[cy : cy + macro.grid_h, cx : cx + macro.grid_w].any():
                        continue
                    center_x = (cx + 0.5 * macro.grid_w) * self.cell_w
                    center_y = (cy + 0.5 * macro.grid_h) * self.cell_h
                    wire_inc = 0.0
                    for net_i in self._macro_nets[idx]:
                        net = self.nets[net_i]
                        for other in net.macros:
                            if other in placed_centers:
                                ox, oy = placed_centers[other]
                                wire_inc += net.weight * (abs(center_x - ox) + abs(center_y - oy))
                    guide_dist = abs(cx - gx) + abs(cy - gy)
                    # Normalize wire increment by mean grid pitch so scoring is invariant to die scale.
                    wire_steps = wire_inc / self._cell_scale
                    score = (2.0 * wire_steps + 2.5 * guide_dist, guide_dist, cx, cy)
                    if best_score is None or score < best_score:
                        best_score = score
                        best_origin = (cx, cy)

            if best_origin is None:
                return PlacementEvaluation(None, False, placement, None, "no_legal_origin")
            ox, oy = best_origin
            occupied[oy : oy + macro.grid_h, ox : ox + macro.grid_w] = True
            px = min(ox * self.cell_w, self.die_width - macro.width)
            py = min(oy * self.cell_h, self.die_height - macro.height)
            placement[macro.name] = (px, py)
            placed_centers[idx] = (px + 0.5 * macro.width, py + 0.5 * macro.height)
            rects.append((px, py, macro.width, macro.height))

        hpwl = 0.0
        for net in self.nets:
            xs = [placed_centers[m][0] for m in net.macros]
            ys = [placed_centers[m][1] for m in net.macros]
            hpwl += net.weight * ((max(xs) - min(xs)) + (max(ys) - min(ys)))

        occ = occupancy_from_rectangles(rects, self.die_width, self.die_height, grid_shape=self.behavior_grid)
        return PlacementEvaluation(hpwl=float(hpwl), feasible=True, placement=placement, occupancy=occ)


def make_synthetic_backbone(
    *,
    seed: int = 1,
    n_macros: int = 16,
    grid_size: int = 16,
    die_size: float = 100.0,
    behavior_grid: tuple[int, int] = (64, 64),
) -> GridGuideBackbone:
    """Create a reproducible synthetic macro-placement problem with clustered connectivity."""
    rng = np.random.default_rng(2027)
    size_choices = ((2, 2), (2, 3), (3, 2), (3, 3), (4, 2), (2, 4))
    cell = float(die_size) / int(grid_size)
    macros = []
    for idx in range(int(n_macros)):
        gw, gh = size_choices[int(rng.integers(len(size_choices)))]
        macros.append(MacroSpec(f"M{idx:02d}", gw, gh, gw * cell, gh * cell))

    nets: list[NetSpec] = []
    n_clusters = 3
    c_size = max(2, int(n_macros) // n_clusters)
    nid = 0
    for c in range(n_clusters):
        members = list(range(c * c_size, min(int(n_macros), (c + 1) * c_size)))
        for i in range(len(members)):
            for j in range(i + 1, min(len(members), i + 3)):
                nets.append(NetSpec(f"N{nid:03d}", (members[i], members[j]), weight=2.0))
                nid += 1
    for i in range(int(n_macros)):
        partner = (i + c_size) % int(n_macros)
        if partner != i:
            nets.append(NetSpec(f"N{nid:03d}", (i, partner), weight=0.6))
            nid += 1

    return GridGuideBackbone(
        macros,
        nets,
        die_width=die_size,
        die_height=die_size,
        grid_x=grid_size,
        grid_y=grid_size,
        behavior_grid=behavior_grid,
        seed=seed,
    )
