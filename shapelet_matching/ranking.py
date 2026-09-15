"""Read labelled distances and select finite, non-target sources."""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from utils.constants import UCR_list


def select_source_datasets(target, metric, num_sources, score_dir="score"):
    if not isinstance(num_sources, (int, np.integer)) or num_sources < 1:
        raise ValueError("num_sources must be a positive integer")
    base = Path(score_dir) / metric
    # Respect an existing exact filename before falling back to the new default.
    if metric == "Minimum_Shapelet" and not any(
        base.with_suffix(suffix).is_file() for suffix in (".csv", ".npy")
    ):
        base = Path(score_dir) / "shapelet_minimum_len15_nb10"
    csv_path, npy_path = base.with_suffix(".csv"), base.with_suffix(".npy")
    if csv_path.is_file():
        scores = pd.read_csv(csv_path, index_col=0)
        if scores.index.has_duplicates or scores.columns.has_duplicates:
            raise ValueError(f"Duplicate dataset names in {csv_path}")
        if scores.shape[0] != scores.shape[1] or set(scores.index) != set(scores.columns):
            raise ValueError("Score CSV must be square with the same source and target names")
        scores = scores.astype(np.float64)
    elif npy_path.is_file():
        values = np.load(npy_path, allow_pickle=False)
        if values.shape != (len(UCR_list), len(UCR_list)):
            raise ValueError(
                "Unlabelled NPY scores require the full UCR order; use the labelled CSV for subsets"
            )
        warnings.warn(
            "Reading legacy NPY scores in UCR_list order; regenerate after extraction changes",
            UserWarning,
            stacklevel=2,
        )
        scores = pd.DataFrame(values, index=UCR_list, columns=UCR_list)
    else:
        raise FileNotFoundError(f"Metric scores not found: {csv_path} or {npy_path}")
    if target not in scores.columns:
        raise ValueError(f"Target {target!r} is absent from the score matrix")
    target_scores = scores[target].drop(index=target)
    target_scores = target_scores[np.isfinite(target_scores)]
    if (target_scores < 0).any():
        raise ValueError("Shapelet distances must be nonnegative")
    if len(target_scores) < num_sources:
        raise ValueError(
            f"Requested {num_sources} sources, but only {len(target_scores)} finite candidates exist"
        )
    return target_scores.sort_values(kind="stable").index.to_numpy()[:num_sources]
