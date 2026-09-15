"""Extract training-set shapelets with the submitted paper's profile difference."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import numpy as np

from shapelet_matching.data import load_training_data
from shapelet_matching.discovery import EXTRACTION_METHOD, discover_shapelets
from utils.constants import UCR_list


def generate_shapelet(
    dataset,
    nb_shapelet,
    len_shapelet,
    *,
    data_dir="data",
    shapelet_dir="shapelets",
    overwrite=False,
):
    """Save one array per encoded class and return all class arrays.

    Existing output requires explicit overwrite, since the corrected extraction
    invalidates legacy shapelets and every distance matrix derived from them.
    """
    x_train, y_train, classes = load_training_data(dataset, data_dir)
    output = Path(shapelet_dir) / f"len{len_shapelet}_nb{nb_shapelet}" / dataset
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f"Output already exists: {output}; use --overwrite to regenerate")
    shapelets, provenance = discover_shapelets(x_train, y_train, len_shapelet, nb_shapelet)
    metadata = {
        "schema_version": 1,
        "extraction_method": EXTRACTION_METHOD,
        "profile_score": "opponent_minus_self",
        "matrix_profile_normalize": True,
        "shapelet_values": "original (no additional normalization)",
        "missing_values": "zero_imputation",
        "dataset": dataset,
        "split": "TRAIN",
        "length": len_shapelet,
        "requested_per_class": nb_shapelet,
        "classes": classes.tolist(),
        "candidates": {str(k): v for k, v in provenance.items()},
        "train_sha256": hashlib.sha256(
            (Path(data_dir) / dataset / f"{dataset}_TRAIN.tsv").read_bytes()
        ).hexdigest(),
        "versions": {p: importlib.metadata.version(p) for p in ("numpy", "stumpy", "numba")},
    }
    output.mkdir(parents=True, exist_ok=True)
    # Remove obsolete generated class arrays only when replacement was requested.
    if overwrite:
        for path in output.glob("*.npy"):
            if path.stem.isdigit() and int(path.stem) not in shapelets:
                path.unlink()
    metadata["array_sha256"] = {}
    for class_id, values in shapelets.items():
        path = output / f"{class_id}.npy"
        np.save(path, values, allow_pickle=False)
        metadata["array_sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf8")
    print(f"{dataset}: saved {sum(map(len, shapelets.values()))} shapelets to {output}")
    return shapelets


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=UCR_list,
        help="Dataset directory names (default: all 128 UCR datasets)",
    )
    parser.add_argument("--nb-candidate", type=int, default=10)
    parser.add_argument("--length-shapelet", type=int, default=15)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--shapelet-dir", type=Path, default=Path("shapelets"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.nb_candidate < 1 or args.length_shapelet < 3:
        parser.error("--nb-candidate must be positive and --length-shapelet must be at least 3")
    if len(set(args.datasets)) != len(args.datasets):
        parser.error("--datasets must contain unique names")
    # This CLI calls CPU stump(), not gpu_stump(). Avoid STUMPY's eager CUDA
    # compilation on hosts that expose a driver but lack a usable CUDA runtime.
    # TensorFlow's CUDA configuration is independent of this Numba-only setting.
    os.environ.setdefault("NUMBA_DISABLE_CUDA", "1")
    for dataset in args.datasets:
        generate_shapelet(
            dataset,
            args.nb_candidate,
            args.length_shapelet,
            data_dir=args.data_dir,
            shapelet_dir=args.shapelet_dir,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
