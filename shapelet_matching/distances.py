"""Raw Euclidean distances and deterministic greedy Shapelet Matching."""

import heapq

import numpy as np
from scipy.spatial.distance import cdist


def validate_shapelets(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not all(values.shape) or not np.isfinite(values).all():
        raise ValueError("Shapelets must be a nonempty finite (candidates, length) array")
    return values


def compute_distance_matrix(source_shapelets, target_shapelets):
    source = validate_shapelets(source_shapelets)
    target = validate_shapelets(target_shapelets)
    if source.shape[1] != target.shape[1]:
        raise ValueError("Source and target shapelet lengths differ")
    distances = cdist(source, target, metric="euclidean")
    if not np.isfinite(distances).all():
        raise ValueError("Euclidean distance overflow; check shapelet amplitudes")
    return distances


def apply_source_duplication(source_shapelets, target_length):
    """Repeat the entire list ceil(n / m) times, retaining every copy (Alg. 2)."""
    source = validate_shapelets(source_shapelets)
    if not isinstance(target_length, (int, np.integer)) or target_length < 1:
        raise ValueError("target_length must be a positive integer")
    repeats = (target_length + len(source) - 1) // len(source)
    return source if repeats == 1 else np.tile(source, (repeats, 1))


def find_shapelet_matches(distance_matrix):
    """Greedily pair active rows/columns; ties use (source index, target index).

    This is not an optimal assignment solver. The non-duplicated variant makes
    min(m, n) pairs. Algorithm 2 first expands sources so that all n targets match.
    """
    distances = validate_shapelets(distance_matrix)
    if np.any(distances < 0):
        raise ValueError("Distances must be nonnegative")
    queue = [(float(d), i, j) for (i, j), d in np.ndenumerate(distances)]
    heapq.heapify(queue)
    used_source, used_target, matched = set(), set(), []
    while len(matched) < min(distances.shape):
        distance, i, j = heapq.heappop(queue)
        if i not in used_source and j not in used_target:
            matched.append(distance)
            used_source.add(i)
            used_target.add(j)
    return matched


def shapelet_distance(source, target, metric="shapelet_matching", source_duplication=False):
    """Reduce pairwise distances; lower values indicate closer datasets."""
    if metric not in {"minimum", "average", "shapelet_matching"}:
        raise ValueError(f"Unknown distance metric: {metric}")
    if source_duplication and metric != "shapelet_matching":
        raise ValueError("Source duplication applies only to shapelet_matching")
    if source_duplication:
        source = apply_source_duplication(source, len(target))
    distances = compute_distance_matrix(source, target)
    if metric == "minimum":
        return float(distances.min())
    if metric == "average":
        return float(distances.mean())
    return float(np.mean(find_shapelet_matches(distances)))
