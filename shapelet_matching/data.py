"""Read UCR TSV files without importing a neural-network framework."""

from pathlib import Path

import numpy as np


def validate_dataset_name(name):
    """Dataset names are single directory names, relative to the data root."""
    if not name or name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError(f"Invalid dataset name: {name!r}")
    return name


def read_ucr_split(dataset, split="TRAIN", data_dir="data"):
    """Return features and original labels; preserve all feature columns.

    Missing feature values are filled with zero, as in the original release.
    No additional normalization is applied to archive values.
    """
    validate_dataset_name(dataset)
    if split not in {"TRAIN", "TEST"}:
        raise ValueError("split must be TRAIN or TEST")
    path = Path(data_dir) / dataset / f"{dataset}_{split}.tsv"
    if not path.is_file():
        raise FileNotFoundError(f"UCR split not found: {path}")
    values = np.genfromtxt(path, delimiter="\t", dtype=np.float64, ndmin=2)
    if values.shape[0] == 0 or values.shape[1] < 2:
        raise ValueError(f"Expected labels followed by time samples in {path}")
    labels, features = values[:, 0], values[:, 1:]
    if not np.isfinite(labels).all() or np.isinf(features).any():
        raise ValueError(f"Non-finite labels or infinite feature values in {path}")
    return np.nan_to_num(features, nan=0.0), labels


def encode_labels(labels, classes):
    """Map labels through a vocabulary fitted on TRAIN only."""
    indices = np.searchsorted(classes, labels)
    if np.any(indices >= len(classes)) or not np.array_equal(classes[indices], labels):
        raise ValueError("TEST contains a class absent from TRAIN")
    return indices.astype(np.int64)


def load_training_data(dataset, data_dir="data"):
    """Return TRAIN features, contiguous labels, and their original vocabulary."""
    features, labels = read_ucr_split(dataset, "TRAIN", data_dir)
    classes, encoded = np.unique(labels, return_inverse=True)
    return features, encoded, classes


def load_data(dataset_name, categorical=False, data_dir="data"):
    """Return TRAIN/TEST arrays with a common TRAIN-fitted label mapping."""
    x_train, y_train, classes = load_training_data(dataset_name, data_dir)
    x_test, labels = read_ucr_split(dataset_name, "TEST", data_dir)
    if x_train.shape[1] != x_test.shape[1]:
        raise ValueError("TRAIN and TEST must have the same padded temporal length")
    y_test = encode_labels(labels, classes)
    if categorical:
        eye = np.eye(len(classes), dtype=np.float32)
        y_train, y_test = eye[y_train], eye[y_test]
    return x_train, y_train, x_test, y_test
