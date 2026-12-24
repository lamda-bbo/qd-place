"""Multi-scale whitespace width and connectivity behavior descriptor for QD-Place."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

DEFAULT_CLEARANCE_FRACTIONS: tuple[float, ...] = (0.005, 0.01, 0.02, 0.04, 0.08)


@dataclass(frozen=True)
class WhitespaceDescriptor:
    """Multi-scale summary of the free-space field of one legal macro placement."""

    width: float
    connectivity: float
    clearance_fractions: tuple[float, ...]
    width_survival: tuple[float, ...]
    largest_component_fraction: tuple[float, ...]

    @property
    def vector(self) -> tuple[float, float]:
        return (self.width, self.connectivity)


def occupancy_from_rectangles(
    rectangles: Iterable[Sequence[float]],
    die_width: float,
    die_height: float,
    grid_shape: tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Rasterize ``(x, y, width, height)`` macro rectangles onto a 2D boolean grid."""
    rows, cols = int(grid_shape[0]), int(grid_shape[1])
    if rows <= 0 or cols <= 0:
        raise ValueError("grid_shape dimensions must be positive")
    width, height = _positive_finite(die_width, "die_width"), _positive_finite(die_height, "die_height")
    cell_w, cell_h = width / cols, height / rows
    occupancy = np.zeros((rows, cols), dtype=bool)

    for rect in rectangles:
        x, y, rw, rh = (float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3]))
        if not all(math.isfinite(v) for v in (x, y, rw, rh)):
            raise ValueError("rectangle coordinates and dimensions must be finite")
        if rw < 0.0 or rh < 0.0:
            raise ValueError("rectangle dimensions must be non-negative")
        if rw == 0.0 or rh == 0.0:
            continue
        left, bottom = max(0.0, x), max(0.0, y)
        right, top = min(width, x + rw), min(height, y + rh)
        if right <= left or top <= bottom:
            continue
        c0 = min(cols - 1, max(0, int(math.floor(left / cell_w + 1e-12))))
        c1 = min(cols, max(c0 + 1, int(math.ceil(right / cell_w - 1e-12))))
        r0 = min(rows - 1, max(0, int(math.floor(bottom / cell_h + 1e-12))))
        r1 = min(rows, max(r0 + 1, int(math.ceil(top / cell_h - 1e-12))))
        occupancy[r0:r1, c0:c1] = True
    return occupancy


def occupancy_from_placement(
    macro_sizes: Mapping[str, tuple[float, float]],
    placement: Mapping[str, tuple[float, float]],
    die_width: float,
    die_height: float,
    grid_shape: tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Build a 2D occupancy grid from macro sizes ``{name: (w, h)}`` and origins ``{name: (x, y)}``."""
    rects = [
        (float(placement[name][0]), float(placement[name][1]), float(w), float(h))
        for name, (w, h) in sorted(macro_sizes.items())
        if name in placement
    ]
    return occupancy_from_rectangles(rects, die_width, die_height, grid_shape)


def free_space_distance_field(
    occupancy: np.ndarray,
    *,
    die_width: float = 1.0,
    die_height: float = 1.0,
) -> np.ndarray:
    """Exact Euclidean clearance from each free cell center to nearest occupied cell center or die boundary."""
    occupied = np.asarray(occupancy, dtype=bool)
    if occupied.ndim != 2 or occupied.size == 0:
        raise ValueError("occupancy must be a non-empty 2D boolean array")
    rows, cols = occupied.shape
    width, height = _positive_finite(die_width, "die_width"), _positive_finite(die_height, "die_height")
    cell_w, cell_h = width / cols, height / rows

    obstacle_dist = _euclidean_distance_to_true(occupied, cell_w, cell_h)
    x_bound = np.minimum(
        (np.arange(cols, dtype=float) + 0.5) * cell_w,
        (cols - np.arange(cols, dtype=float) - 0.5) * cell_w,
    )
    y_bound = np.minimum(
        (np.arange(rows, dtype=float) + 0.5) * cell_h,
        (rows - np.arange(rows, dtype=float) - 0.5) * cell_h,
    )
    dist = np.minimum(obstacle_dist, np.minimum(y_bound[:, None], x_bound[None, :]))
    dist[occupied] = 0.0
    return dist


def whitespace_descriptor(
    occupancy: np.ndarray,
    *,
    die_width: float = 1.0,
    die_height: float = 1.0,
    clearance_fractions: Sequence[float] = DEFAULT_CLEARANCE_FRACTIONS,
) -> WhitespaceDescriptor:
    """Compute whitespace width and 4-neighbor connectivity AUCs over normalized clearance."""
    occupied = np.asarray(occupancy, dtype=bool)
    width, height = _positive_finite(die_width, "die_width"), _positive_finite(die_height, "die_height")
    fractions = tuple(sorted(set([0.0, *(float(v) for v in clearance_fractions)])))
    if fractions[-1] <= 0.0 or any(v < 0.0 or not math.isfinite(v) for v in fractions):
        raise ValueError("clearance_fractions must contain finite non-negative values with a positive max")

    distance = free_space_distance_field(occupied, die_width=width, die_height=height)
    free = ~occupied
    free_count = int(np.count_nonzero(free))
    scale = min(width, height)
    norm_dist = distance / scale

    width_curve: list[float] = []
    conn_curve: list[float] = []
    for frac in fractions:
        surviving = free & (norm_dist + 1e-12 >= frac)
        surv_count = int(np.count_nonzero(surviving))
        width_curve.append(surv_count / free_count if free_count else 0.0)
        conn_curve.append(_largest_component_size_4(surviving) / surv_count if surv_count else 0.0)

    width_auc = _normalized_trapezoid(fractions, width_curve)
    conn_auc = _normalized_trapezoid(fractions, conn_curve)
    return WhitespaceDescriptor(
        width=min(1.0, max(0.0, width_auc)),
        connectivity=min(1.0, max(0.0, conn_auc)),
        clearance_fractions=fractions,
        width_survival=tuple(width_curve),
        largest_component_fraction=tuple(conn_curve),
    )


def _positive_finite(value: float, name: str) -> float:
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return val


def _largest_component_size_4(mask: np.ndarray) -> int:
    rows, cols = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    largest = 0
    for row, col in np.argwhere(mask):
        r, c = int(row), int(col)
        if visited[r, c]:
            continue
        visited[r, c] = True
        queue = deque([(r, c)])
        size = 0
        while queue:
            cr, cc = queue.popleft()
            size += 1
            for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                if 0 <= nr < rows and 0 <= nc < cols and mask[nr, nc] and not visited[nr, nc]:
                    visited[nr, nc] = True
                    queue.append((nr, nc))
        largest = max(largest, size)
    return largest


def _euclidean_distance_to_true(mask: np.ndarray, x_spacing: float, y_spacing: float) -> np.ndarray:
    if not np.any(mask):
        return np.full(mask.shape, np.inf, dtype=float)
    squared = np.where(mask, 0.0, np.inf)
    for row in range(squared.shape[0]):
        squared[row, :] = _squared_distance_transform_1d(squared[row, :], x_spacing)
    for col in range(squared.shape[1]):
        squared[:, col] = _squared_distance_transform_1d(squared[:, col], y_spacing)
    return np.sqrt(squared)


def _squared_distance_transform_1d(values: np.ndarray, spacing: float) -> np.ndarray:
    """Felzenszwalb-Huttenlocher exact 1D squared Euclidean distance transform."""
    finite_sites = np.flatnonzero(np.isfinite(values))
    if finite_sites.size == 0:
        return np.full(values.shape, np.inf, dtype=float)
    coeff = float(spacing) ** 2
    sites = np.empty(finite_sites.size, dtype=int)
    bounds = np.empty(finite_sites.size + 1, dtype=float)
    k = 0
    sites[0] = int(finite_sites[0])
    bounds[0], bounds[1] = -np.inf, np.inf

    for raw_site in finite_sites[1:]:
        site = int(raw_site)
        while True:
            prev = sites[k]
            inter = (
                (float(values[site]) + coeff * site * site)
                - (float(values[prev]) + coeff * prev * prev)
            ) / (2.0 * coeff * (site - prev))
            if inter > bounds[k] or k == 0:
                break
            k -= 1
        if inter <= bounds[k] and k == 0:
            sites[0] = site
            bounds[1] = np.inf
            continue
        k += 1
        sites[k] = site
        bounds[k] = inter
        bounds[k + 1] = np.inf

    result = np.empty(values.shape, dtype=float)
    active = 0
    for idx in range(values.size):
        while active < k and bounds[active + 1] < idx:
            active += 1
        delta = idx - sites[active]
        result[idx] = coeff * delta * delta + float(values[sites[active]])
    return result


def _normalized_trapezoid(xs: Sequence[float], ys: Sequence[float]) -> float:
    area = sum(
        0.5 * (float(xs[i + 1]) - float(xs[i])) * (float(ys[i]) + float(ys[i + 1]))
        for i in range(len(xs) - 1)
    )
    return area / float(xs[-1])
