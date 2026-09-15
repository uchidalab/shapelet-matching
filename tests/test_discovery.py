import math

import numpy as np
import pytest

from shapelet_matching.discovery import (
    concatenate_with_boundaries,
    discover_shapelets,
    profile_difference,
    select_candidates,
)


def test_profile_sign_and_invalid_scores():
    actual = profile_difference([1, 5, np.inf, 4, np.nan], [7, 1, 2, np.inf, 9])
    np.testing.assert_array_equal(actual, [6, -4, -np.inf, -np.inf, -np.inf])


def test_negative_valid_candidates_outrank_invalid_boundaries():
    series = concatenate_with_boundaries([[1, 2, 3], [4, 5, 6]])
    # Even finite profile values must not let a separator-containing window win.
    own = [2, 0, 0, 0, 3, np.inf]
    other = [1, 100, 100, 100, 1, np.inf]
    with pytest.warns(UserWarning, match="only 2 valid"):
        values, indices, scores = select_candidates(series, own, other, 3, 10)
    np.testing.assert_array_equal(values, [[1, 2, 3], [4, 5, 6]])
    np.testing.assert_array_equal(indices, [0, 4])
    np.testing.assert_array_equal(scores, [-1, -2])


def test_stable_ties_and_empty_candidate_error():
    values, indices, _ = select_candidates(np.arange(6), [0] * 4, [1] * 4, 3, 2)
    np.testing.assert_array_equal(indices, [0, 1])
    np.testing.assert_array_equal(values[0], [0, 1, 2])
    with pytest.raises(ValueError, match="No valid shapelets"):
        select_candidates(np.arange(6), [np.inf] * 4, [1] * 4, 3, 2)


def normalized_distance(a, b):
    """Independent scalar oracle, including STUMPY's constant-window convention."""
    constant_a = all(v == a[0] for v in a)
    constant_b = all(v == b[0] for v in b)
    if constant_a and constant_b:
        return 0.0
    if constant_a or constant_b:
        return math.sqrt(len(a))
    mean_a, mean_b = sum(a) / len(a), sum(b) / len(b)
    std_a = math.sqrt(sum((v - mean_a) ** 2 for v in a) / len(a))
    std_b = math.sqrt(sum((v - mean_b) ** 2 for v in b) / len(b))
    return math.sqrt(sum(((x - mean_a) / std_a - (y - mean_b) / std_b) ** 2 for x, y in zip(a, b)))


@pytest.mark.parametrize(
    "a,b,expected",
    [
        ([0.1] * 3, [0.3] * 3, 0.0),
        ([0.1] * 3, [1, 2, 3], math.sqrt(3)),
        ([1, 2, 3], [0.3] * 3, math.sqrt(3)),
    ],
)
def test_analytic_decimal_constant_oracle(a, b, expected):
    assert normalized_distance(a, b) == pytest.approx(expected)


def test_stumpy_decimal_constants_match_analytic_zero_score():
    x = np.array([[0.1] * 3, [0.1] * 3, [0.3] * 3, [0.3] * 3])
    arrays, records = discover_shapelets(x, [0, 0, 1, 1], length=3, count=1)
    for label, value in [(0, 0.1), (1, 0.3)]:
        assert records[label]["indices"] == [0]
        np.testing.assert_allclose(records[label]["scores"], [0], atol=1e-8)
        np.testing.assert_array_equal(arrays[label], [[value] * 3])


def brute_profile(a, b, length, self_join=False):
    result = []
    for i in range(len(a) - length + 1):
        candidates = []
        for j in range(len(b) - length + 1):
            if self_join and abs(i - j) <= math.ceil(length / 4):
                continue
            x, y = a[i : i + length], b[j : j + length]
            if all(math.isfinite(v) for v in [*x, *y]):
                candidates.append(normalized_distance(x, y))
        result.append(min(candidates, default=math.inf))
    return result


def test_real_stumpy_discovery_against_independent_brute_force():
    x = np.random.default_rng(481).normal(size=(6, 8))
    y = np.array([0, 0, 1, 1, 2, 2])
    arrays, records = discover_shapelets(x, y, length=4, count=3)
    for label in [0, 1, 2]:
        own = [v for row in x[y == label] for v in [*row, math.nan]]
        other = [v for row in x[y != label] for v in [*row, math.nan]]
        within = brute_profile(own, own, 4, self_join=True)
        across = brute_profile(own, other, 4)
        ranked = sorted(
            (
                (b - a, i)
                for i, (a, b) in enumerate(zip(within, across))
                if math.isfinite(a) and math.isfinite(b)
            ),
            key=lambda p: (-p[0], p[1]),
        )[:3]
        expected_indices = [i for _, i in ranked]
        assert records[label]["indices"] == expected_indices
        np.testing.assert_allclose(records[label]["scores"], [s for s, _ in ranked], atol=1e-6)
        np.testing.assert_array_equal(arrays[label], [own[i : i + 4] for i in expected_indices])


@pytest.mark.parametrize("length,count", [(2, 1), (9, 1), (4, 0)])
def test_reject_invalid_parameters(length, count):
    with pytest.raises(ValueError):
        discover_shapelets(np.ones((4, 8)), [0, 0, 1, 1], length, count)


def test_requires_opponent_class():
    with pytest.raises(ValueError, match="two classes"):
        discover_shapelets(np.ones((2, 8)), [0, 0], 4, 1)
