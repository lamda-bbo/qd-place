"""Deterministic Cluster-K output selection in normalized behavior space."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

SELECTOR_SEED_OFFSET = 10_000


@dataclass(frozen=True)
class ClusterCandidate:
    """Archive elite passed to Cluster-K selection."""

    candidate_id: str
    mp_hpwl: float
    behavior: tuple[float, ...]


@dataclass(frozen=True)
class ClusterSelection:
    """Output of deterministic Cluster-K selection."""

    selected_indices: tuple[int, ...]
    labels: tuple[int, ...]
    centers: tuple[tuple[float, ...], ...]
    inertia: float
    selector_seed: int


def derive_selector_seed(root_seed: int) -> int:
    value = int(root_seed)
    if value < 0:
        raise ValueError("root_seed must be non-negative")
    return SELECTOR_SEED_OFFSET + value


def normalize_behavior(
    behavior: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
) -> tuple[float, ...]:
    """Normalize behavior coordinates by the warmup range and clip to ``[0, 1]``."""
    point = np.asarray(behavior, dtype=float)
    low = np.asarray(lower, dtype=float)
    high = np.asarray(upper, dtype=float)
    if point.ndim != 1 or point.size == 0 or low.shape != point.shape or high.shape != point.shape:
        raise ValueError("behavior and bounds must have matching non-empty 1D shape")
    if not (np.all(np.isfinite(point)) and np.all(np.isfinite(low)) and np.all(np.isfinite(high))):
        raise ValueError("behavior and bounds must be finite")
    if np.any(high <= low):
        raise ValueError("each upper bound must exceed its lower bound")
    return tuple(float(v) for v in np.clip((point - low) / (high - low), 0.0, 1.0))


def _assign_nonempty(points: np.ndarray, centers: np.ndarray) -> np.ndarray:
    squared = np.sum((points[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    labels = np.argmin(squared, axis=1)
    counts = np.bincount(labels, minlength=centers.shape[0])
    for empty in np.flatnonzero(counts == 0):
        donor_mask = counts[labels] > 1
        if not np.any(donor_mask):
            raise RuntimeError("cannot repair empty K-means cluster")
        assigned_dist = squared[np.arange(points.shape[0]), labels]
        eligible = np.flatnonzero(donor_mask)
        moved = int(eligible[np.argmax(assigned_dist[eligible])])
        counts[labels[moved]] -= 1
        labels[moved] = int(empty)
        counts[empty] += 1
    return labels.astype(int, copy=False)


def _kmeans_plus_plus(points: np.ndarray, n_clusters: int, rng: np.random.Generator) -> np.ndarray:
    centers = np.empty((n_clusters, points.shape[1]), dtype=float)
    first = int(rng.integers(points.shape[0]))
    centers[0] = points[first]
    chosen = {first}
    closest = np.sum((points - centers[0]) ** 2, axis=1)
    for idx in range(1, n_clusters):
        total = float(np.sum(closest))
        if total > 0.0 and np.isfinite(total):
            nxt = int(rng.choice(points.shape[0], p=closest / total))
        else:
            nxt = next(i for i in range(points.shape[0]) if i not in chosen)
        if nxt in chosen:
            remaining = [i for i in range(points.shape[0]) if i not in chosen]
            nxt = max(remaining, key=lambda i: (closest[i], -i))
        centers[idx] = points[nxt]
        chosen.add(nxt)
        closest = np.minimum(closest, np.sum((points - centers[idx]) ** 2, axis=1))
    return centers


def deterministic_kmeans(
    points: np.ndarray,
    *,
    n_clusters: int,
    seed: int,
    n_init: int = 50,
    max_iter: int = 300,
    tolerance: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Deterministic NumPy K-means++ across ``n_init`` independent initializations."""
    values = np.asarray(points, dtype=float)
    if values.ndim != 2 or values.shape[1] == 0 or not np.all(np.isfinite(values)):
        raise ValueError("points must be a non-empty finite 2D array")
    if not 1 <= int(n_clusters) <= values.shape[0]:
        raise ValueError("n_clusters must be in [1, len(points)]")
    if int(n_init) < 1:
        raise ValueError("n_init must be >= 1")
    if int(max_iter) < 1:
        raise ValueError("max_iter must be >= 1")
    if not math.isfinite(float(tolerance)) or float(tolerance) < 0.0:
        raise ValueError("tolerance must be finite and non-negative")

    master = np.random.default_rng(int(seed))
    best: tuple[tuple[float, tuple[float, ...], tuple[int, ...]], np.ndarray, np.ndarray] | None = None
    for _ in range(int(n_init)):
        init_seed = int(master.integers(0, 2**63, dtype=np.int64))
        rng = np.random.default_rng(init_seed)
        centers = _kmeans_plus_plus(values, int(n_clusters), rng)
        prev_labels: np.ndarray | None = None
        for _ in range(int(max_iter)):
            labels = _assign_nonempty(values, centers)
            updated = np.vstack([values[labels == c].mean(axis=0) for c in range(int(n_clusters))])
            shift = float(np.max(np.sum((updated - centers) ** 2, axis=1)))
            centers = updated
            if prev_labels is not None and np.array_equal(labels, prev_labels):
                break
            prev_labels = labels.copy()
            if shift <= float(tolerance):
                break
        labels = _assign_nonempty(values, centers)
        centers = np.vstack([values[labels == c].mean(axis=0) for c in range(int(n_clusters))])
        inertia = float(np.sum((values - centers[labels]) ** 2))
        key = (inertia, tuple(float(v) for v in centers.reshape(-1)), tuple(int(v) for v in labels))
        if best is None or key < best[0]:
            best = (key, labels.copy(), centers.copy())
    assert best is not None
    return best[1], best[2], float(best[0][0])


def select_cluster_k(
    candidates: Sequence[ClusterCandidate],
    *,
    root_seed: int,
    n_clusters: int = 8,
    n_init: int = 50,
    quality_pool_size: int = 2,
) -> ClusterSelection:
    """Cluster-K selection: retain global best HPWL plus one seeded top-2 elite per other cluster."""
    if int(n_clusters) < 1:
        raise ValueError("n_clusters must be >= 1")
    if int(quality_pool_size) < 1:
        raise ValueError("quality_pool_size must be >= 1")
    if len(candidates) < int(n_clusters):
        raise ValueError(f"need at least {n_clusters} archive elites, got {len(candidates)}")
    if len({c.candidate_id for c in candidates}) != len(candidates):
        raise ValueError("candidate IDs must be distinct")
    if any(not math.isfinite(float(c.mp_hpwl)) or float(c.mp_hpwl) < 0.0 for c in candidates):
        raise ValueError("candidate mp_hpwl must be finite and non-negative")

    order = sorted(range(len(candidates)), key=lambda i: (float(candidates[i].mp_hpwl), str(candidates[i].candidate_id)))
    canonical = [candidates[i] for i in order]
    points = np.asarray([c.behavior for c in canonical], dtype=float)
    derived_seed = derive_selector_seed(root_seed)
    labels, centers, inertia = deterministic_kmeans(
        points,
        n_clusters=int(n_clusters),
        seed=derived_seed,
        n_init=int(n_init),
    )

    global_best = 0
    best_cluster = int(labels[global_best])
    other_clusters = sorted(
        (c for c in range(int(n_clusters)) if c != best_cluster),
        key=lambda c: (tuple(float(v) for v in centers[c]), c),
    )
    # 0x45444F43 ("EDOC" in ASCII) separates the representative RNG stream from K-means init.
    rep_rng = np.random.default_rng(np.random.SeedSequence([derived_seed, 0x45444F43]))
    selected = [global_best]
    for cluster in other_clusters:
        members = [i for i, lbl in enumerate(labels) if int(lbl) == cluster]
        members.sort(key=lambda i: (float(canonical[i].mp_hpwl), str(canonical[i].candidate_id)))
        pool = members[: int(quality_pool_size)]
        chosen = pool[0] if len(pool) == 1 else pool[int(rep_rng.integers(len(pool)))]
        selected.append(chosen)

    # Map canonical-order labels back to the caller's input candidate order.
    orig_labels = [0] * len(candidates)
    for canon_idx, orig_idx in enumerate(order):
        orig_labels[orig_idx] = int(labels[canon_idx])

    return ClusterSelection(
        selected_indices=tuple(order[i] for i in selected),
        labels=tuple(orig_labels),
        centers=tuple(tuple(float(v) for v in row) for row in centers),
        inertia=inertia,
        selector_seed=derived_seed,
    )
