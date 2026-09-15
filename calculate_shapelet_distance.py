"""Compute labelled source-row / target-column shapelet distance matrices."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd

from shapelet_matching.data import validate_dataset_name
from shapelet_matching.discovery import EXTRACTION_METHOD

# Re-export the original helper API for existing callers.
from shapelet_matching.distances import (
    apply_source_duplication,
    compute_distance_matrix,
    find_shapelet_matches,
    shapelet_distance,
    validate_shapelets,
)
from utils.constants import UCR_list

SHAPELET_LENGTH = 15
NB_CANDIDATES = 10


def load_shapelets(dataset, nb_len, shapelet_dir="shapelets"):
    """Load class arrays once, verifying provenance when available.

    Legacy arrays remain readable with a warning. Regenerate them before using
    paper-correct distances; their extraction sign cannot be inferred from values.
    """
    validate_dataset_name(dataset)
    if not re.fullmatch(r"len[1-9]\d*_nb[1-9]\d*", nb_len):
        raise ValueError("nb_len must have the form len15_nb10")
    directory = Path(shapelet_dir) / nb_len / dataset
    files = sorted(
        (p for p in directory.glob("*.npy") if p.stem.isdigit()), key=lambda p: int(p.stem)
    )
    if not files:
        raise FileNotFoundError(f"No class shapelets found in {directory}")
    metadata_path = directory / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf8"))
        if metadata.get("extraction_method") != EXTRACTION_METHOD:
            raise ValueError(
                f"Incompatible extraction metadata in {metadata_path}; regenerate shapelets"
            )
        hashes = metadata.get("array_sha256", {})
        if set(hashes) != {p.name for p in files}:
            raise ValueError(f"Class files do not match extraction metadata in {directory}")
        for path in files:
            if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path.name]:
                raise ValueError(f"Shapelet file changed since extraction: {path}")
    else:
        if dataset in UCR_list:
            from utils.datasets import nb_classes

            expected = {f"{i}.npy" for i in range(nb_classes(dataset))}
            actual = {p.name for p in files}
            if expected - actual:
                raise FileNotFoundError(
                    f"Missing legacy class shapelets in {directory}: {sorted(expected - actual)}"
                )
            if actual - expected:
                raise ValueError(
                    f"Unexpected legacy class shapelets in {directory}: {sorted(actual - expected)}"
                )
        warnings.warn(
            f"Legacy shapelets without extraction provenance: {directory}; regenerate them",
            UserWarning,
            stacklevel=2,
        )
    length = int(nb_len.split("_")[0][3:])
    arrays = [validate_shapelets(np.load(p, allow_pickle=False)) for p in files]
    if any(a.shape[1] != length for a in arrays):
        raise ValueError(f"Shapelet length does not match {nb_len} in {directory}")
    return np.vstack(arrays)


def compute_metric(
    dataset_names, nb_len, metric, source_duplication=False, shapelet_dir="shapelets"
):
    """Compute distances with actual candidate counts and deterministic matching."""
    names = list(dataset_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("dataset_names must be nonempty and unique")
    if metric not in {"minimum", "average", "shapelet_matching"}:
        raise ValueError(f"Unknown metric: {metric}")
    if source_duplication and metric != "shapelet_matching":
        raise ValueError("Source duplication applies only to shapelet_matching")
    cache = {name: load_shapelets(name, nb_len, shapelet_dir) for name in names}
    result = np.zeros((len(names), len(names)), dtype=np.float64)
    for i, source in enumerate(names):
        for j, target in enumerate(names):
            if i != j:
                result[i, j] = shapelet_distance(
                    cache[source], cache[target], metric, source_duplication
                )
    return pd.DataFrame(result, index=names, columns=names)


def compute_minimum_metric(dataset_names, nb_len, shapelet_dir="shapelets"):
    return compute_metric(dataset_names, nb_len, "minimum", shapelet_dir=shapelet_dir)


def compute_average_metric(dataset_names, nb_len, shapelet_dir="shapelets"):
    return compute_metric(dataset_names, nb_len, "average", shapelet_dir=shapelet_dir)


def compute_shapelet_matching_metric(
    dataset_names, nb_len, source_duplication=False, shapelet_dir="shapelets"
):
    return compute_metric(
        dataset_names, nb_len, "shapelet_matching", source_duplication, shapelet_dir
    )


def metric_name(metric, nb_len, source_duplication=False):
    if metric == "shapelet_matching":
        suffix = "_source_duplication" if source_duplication else ""
        return f"shapelet_matching_mean{suffix}_{nb_len}"
    return f"shapelet_{metric}_{nb_len}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metric", required=True, choices=["minimum", "average", "shapelet_matching"]
    )
    parser.add_argument(
        "--source-duplication",
        "--source_duplication",
        action="store_true",
        help="Repeat the whole source list ceil(n/m) times, as in Algorithm 2",
    )
    parser.add_argument("--datasets", nargs="+", default=UCR_list)
    parser.add_argument("--length-shapelet", type=int, default=SHAPELET_LENGTH)
    parser.add_argument("--nb-candidate", type=int, default=NB_CANDIDATES)
    parser.add_argument("--shapelet-dir", type=Path, default=Path("shapelets"))
    parser.add_argument("--score-dir", type=Path, default=Path("score"))
    args = parser.parse_args(argv)
    if args.source_duplication and args.metric != "shapelet_matching":
        parser.error("--source-duplication requires --metric shapelet_matching")
    if args.nb_candidate < 1 or args.length_shapelet < 3:
        parser.error("Candidate count must be positive and shapelet length at least 3")
    nb_len = f"len{args.length_shapelet}_nb{args.nb_candidate}"
    scores = compute_metric(
        args.datasets, nb_len, args.metric, args.source_duplication, args.shapelet_dir
    )
    args.score_dir.mkdir(parents=True, exist_ok=True)
    basename = args.score_dir / metric_name(args.metric, nb_len, args.source_duplication)
    scores.to_csv(basename.with_suffix(".csv"), index_label="source")
    np.save(basename.with_suffix(".npy"), scores.to_numpy(), allow_pickle=False)
    print(f"Saved source rows / target columns: {basename}.csv and {basename}.npy")


if __name__ == "__main__":
    main()
