"""One-versus-all matrix-profile discovery from the submitted manuscript."""

import warnings

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

EXTRACTION_METHOD = "opponent_minus_self_v1"


def concatenate_with_boundaries(series):
    """Insert NaN after each row so a window cannot cross sample boundaries."""
    series = np.asarray(series, dtype=np.float64)
    if series.ndim != 2 or not all(series.shape):
        raise ValueError("Expected a nonempty (samples, time) array")
    return np.column_stack((series, np.full(len(series), np.nan))).ravel()


def profile_difference(self_profile, opponent_profile):
    """Score = distance to other classes minus distance within the same class.

    Only windows with two finite nearest-neighbor distances can be candidates.
    Invalid windows receive -inf, including when all valid scores are negative.
    """
    own = np.asarray(self_profile, dtype=np.float64)
    other = np.asarray(opponent_profile, dtype=np.float64)
    if own.ndim != 1 or own.shape != other.shape:
        raise ValueError("Profiles must be one-dimensional and have equal shapes")
    score = np.full(own.shape, -np.inf)
    valid = np.isfinite(own) & np.isfinite(other)
    score[valid] = other[valid] - own[valid]
    return score


def select_candidates(series, self_profile, opponent_profile, length, count):
    """Return shapelets, start indices and scores in descending score order.

    Ties retain the earliest concatenated index. If fewer than ``count`` valid
    windows exist, return all of them with a warning; never pad with invalid data.
    """
    series = np.asarray(series, dtype=np.float64)
    if (
        series.ndim != 1
        or not isinstance(length, (int, np.integer))
        or not 3 <= length <= len(series)
    ):
        raise ValueError("length must be an integer between 3 and the series length")
    if not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("count must be a positive integer")
    windows = sliding_window_view(series, length)
    score = profile_difference(self_profile, opponent_profile)
    if len(score) != len(windows):
        raise ValueError("Profile length does not match the candidate windows")
    valid = np.flatnonzero(np.isfinite(score) & np.isfinite(windows).all(axis=1))
    if not len(valid):
        raise ValueError("No valid shapelets: no finite within-class and opponent matches")
    selected = valid[np.argsort(-score[valid], kind="stable")[:count]]
    if len(selected) < count:
        warnings.warn(
            f"Requested {count} candidates, but only {len(selected)} valid windows exist",
            UserWarning,
            stacklevel=2,
        )
    return windows[selected].copy(), selected, score[selected]


def discover_shapelets(features, labels, length=15, count=10):
    """Discover candidates per observed class, using STUMPY's normalized joins.

    The saved subsequences retain the input amplitude; normalization is internal
    to STUMPY's matrix-profile computation, as in the original implementation.
    The caller supplies training data only. Returns (class arrays, provenance).
    """
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels)
    if features.ndim != 2 or not all(features.shape) or labels.shape != (len(features),):
        raise ValueError("Expected features (samples, time) and one label per sample")
    if not np.isfinite(features).all():
        raise ValueError("Features must be finite; impute missing values before discovery")
    if not isinstance(length, (int, np.integer)) or not 3 <= length <= features.shape[1]:
        raise ValueError("Shapelet length must be between 3 and the original series length")
    if not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("Candidate count must be a positive integer")
    classes = np.unique(labels)
    if len(classes) < 2:
        raise ValueError("One-versus-all discovery requires at least two classes")

    import stumpy

    shapelets, provenance = {}, {}
    for class_id in classes:
        own = concatenate_with_boundaries(features[labels == class_id])
        other = concatenate_with_boundaries(features[labels != class_id])
        self_profile = stumpy.stump(own, length)[:, 0].astype(np.float64)
        opponent_profile = stumpy.stump(own, length, T_B=other, ignore_trivial=False)[:, 0].astype(
            np.float64
        )
        candidates, indices, scores = select_candidates(
            own, self_profile, opponent_profile, length, count
        )
        key = class_id.item() if hasattr(class_id, "item") else class_id
        shapelets[key] = candidates
        provenance[key] = {"indices": indices.tolist(), "scores": scores.tolist()}
    return shapelets, provenance
