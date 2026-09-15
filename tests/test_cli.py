import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from calculate_shapelet_distance import compute_average_metric, load_shapelets
from generate_shapelet import generate_shapelet
from shapelet_matching.ranking import select_source_datasets

ROOT = Path(__file__).resolve().parents[1]


def run_script(script, *args, cwd):
    return subprocess.run(
        [sys.executable, str(ROOT / script), *map(str, args)],
        cwd=cwd,
        text=True,
        capture_output=True,
        check=True,
    )


@pytest.mark.parametrize(
    "script", ["generate_shapelet.py", "calculate_shapelet_distance.py", "main.py"]
)
def test_help_without_running_pipeline(script, tmp_path):
    assert "usage:" in run_script(script, "--help", cwd=tmp_path).stdout


def test_imports_do_not_initialize_tensorflow():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import generate_shapelet, calculate_shapelet_distance, main, sys; "
            "assert 'tensorflow' not in sys.modules; assert 'keras' not in sys.modules",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr


def test_train_only_cli_to_labelled_score_and_selection(write_dataset, tmp_path):
    rng = np.random.default_rng(381)
    names = ["SourceA", "SourceB", "Target"]
    for name in names:
        root = write_dataset(name, rng.normal(size=(4, 8)), [-1, -1, 1, 1])
    shapelets = tmp_path / "shapelets"
    run_script(
        "generate_shapelet.py",
        "--datasets",
        *names,
        "--data-dir",
        root,
        "--shapelet-dir",
        shapelets,
        "--length-shapelet",
        4,
        "--nb-candidate",
        2,
        cwd=tmp_path,
    )
    for name in names:
        meta = json.loads((shapelets / "len4_nb2" / name / "metadata.json").read_text())
        assert meta["split"] == "TRAIN" and meta["profile_score"] == "opponent_minus_self"
        assert meta["classes"] == [-1, 1]
    scores = tmp_path / "score"
    metric = "shapelet_matching_mean_source_duplication_len4_nb2"
    run_script(
        "calculate_shapelet_distance.py",
        "--datasets",
        *names,
        "--shapelet-dir",
        shapelets,
        "--score-dir",
        scores,
        "--length-shapelet",
        4,
        "--nb-candidate",
        2,
        "--metric",
        "shapelet_matching",
        "--source_duplication",
        cwd=tmp_path,
    )
    matrix = pd.read_csv(scores / f"{metric}.csv", index_col=0)
    assert matrix.index.tolist() == names and matrix.columns.tolist() == names
    np.testing.assert_allclose(matrix.values, np.load(scores / f"{metric}.npy"))
    chosen = select_source_datasets("Target", metric, 2, scores)
    assert set(chosen) == {"SourceA", "SourceB"}


def test_provenance_detects_modified_arrays_and_requires_overwrite(write_dataset, tmp_path):
    root = write_dataset("Tiny", np.random.default_rng(71).normal(size=(4, 8)), [0, 0, 1, 1])
    shapelets = tmp_path / "shapelets"
    generate_shapelet("Tiny", 2, 4, data_dir=root, shapelet_dir=shapelets)
    with pytest.raises(FileExistsError, match="overwrite"):
        generate_shapelet("Tiny", 2, 4, data_dir=root, shapelet_dir=shapelets)
    np.save(shapelets / "len4_nb2" / "Tiny" / "0.npy", np.zeros((2, 4)))
    with pytest.raises(ValueError, match="changed since extraction"):
        load_shapelets("Tiny", "len4_nb2", shapelets)


def test_average_uses_actual_candidate_counts(tmp_path):
    for name, values in {"A": [[0, 0, 0]], "B": [[1, 0, 0], [3, 0, 0]]}.items():
        directory = tmp_path / "len3_nb10" / name
        directory.mkdir(parents=True)
        np.save(directory / "0.npy", values)
    with pytest.warns(UserWarning, match="Legacy shapelets"):
        scores = compute_average_metric(["A", "B"], "len3_nb10", tmp_path)
    assert scores.loc["A", "B"] == 2


def test_missing_legacy_ucr_class_is_rejected(tmp_path):
    directory = tmp_path / "len3_nb10" / "Coffee"
    directory.mkdir(parents=True)
    np.save(directory / "0.npy", np.zeros((10, 3)))
    with pytest.raises(FileNotFoundError, match="1.npy"):
        load_shapelets("Coffee", "len3_nb10", tmp_path)
    np.save(directory / "1.npy", np.ones((10, 3)))
    with pytest.warns(UserWarning, match="Legacy shapelets"):
        assert load_shapelets("Coffee", "len3_nb10", tmp_path).shape == (20, 3)
