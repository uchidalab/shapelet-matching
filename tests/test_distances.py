import itertools
import math

import numpy as np
import pytest

from shapelet_matching.distances import (
    apply_source_duplication,
    compute_distance_matrix,
    find_shapelet_matches,
    shapelet_distance,
)


def greedy_oracle(source, target):
    # Literal repeated active-set search from Algorithm 2; no heap or cdist.
    pairs, sources, targets = [], list(range(len(source))), list(range(len(target)))
    while sources and targets:
        distance, i, j = min(
            (math.sqrt(sum((a - b) ** 2 for a, b in zip(source[i], target[j]))), i, j)
            for i in sources
            for j in targets
        )
        pairs.append(distance)
        sources.remove(i)
        targets.remove(j)
    return pairs


def test_raw_euclidean_distance():
    np.testing.assert_allclose(compute_distance_matrix([[0, 0], [3, 4]], [[0, 4]]), [[4], [3]])
    assert shapelet_distance([[0, 0], [3, 4]], [[0, 4]], "minimum") == 3
    assert shapelet_distance([[0, 0], [3, 4]], [[0, 4]], "average") == 3.5


@pytest.mark.parametrize("source_size,target_size", [(2, 5), (5, 2), (3, 3), (1, 4)])
def test_matches_paper_for_unequal_sets(source_size, target_size):
    rng = np.random.default_rng(8)
    source = rng.normal(size=(source_size, 4))
    target = rng.normal(size=(target_size, 4))
    expanded = [list(row) for _ in range(math.ceil(target_size / source_size)) for row in source]
    expected = greedy_oracle(expanded, target)
    assert len(expected) == target_size
    assert shapelet_distance(source, target, source_duplication=True) == pytest.approx(
        np.mean(expected)
    )


def test_repeat_whole_list_without_random_truncation():
    source = np.array([[0.0], [10.0]])
    np.testing.assert_array_equal(apply_source_duplication(source, 3), [[0], [10], [0], [10]])
    assert shapelet_distance(source, [[0], [10], [10]], source_duplication=True) == 0


def test_greedy_is_not_optimal_assignment():
    distances = np.array([[1.0, 2.0], [2.0, 100.0]])
    assert find_shapelet_matches(distances) == [1.0, 100.0]
    optimum = min(
        sum(distances[i, j] for i, j in enumerate(p)) for p in itertools.permutations(range(2))
    )
    assert optimum == 4


@pytest.mark.parametrize("bad", [[], [[np.nan]], [[np.inf]], [1, 2]])
def test_invalid_values_fail_instead_of_fabricating_distances(bad):
    with pytest.raises(ValueError):
        compute_distance_matrix(bad, [[1]])
