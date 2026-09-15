import numpy as np
import pandas as pd
import pytest

from shapelet_matching.data import load_data, load_training_data
from shapelet_matching.ranking import select_source_datasets


def test_train_only_loading_preserves_first_timepoint(write_dataset):
    root = write_dataset("Tiny", [[90, 2, 3], [50, np.nan, 4]], [7, -5])
    x, y, classes = load_training_data("Tiny", root)
    np.testing.assert_array_equal(x, [[90, 2, 3], [50, 0, 4]])
    np.testing.assert_array_equal(y, [1, 0])
    np.testing.assert_array_equal(classes, [-5, 7])


def test_one_sample_test_split_and_shared_label_mapping(write_dataset):
    root = write_dataset("Tiny", [[1, 2, 3], [4, 5, 6]], [7, -5], [[9, 8, 7]], [7])
    x, y, test, labels = load_data("Tiny", categorical=True, data_dir=root)
    assert x.shape == (2, 3) and test.shape == (1, 3)
    np.testing.assert_array_equal(y, [[0, 1], [1, 0]])
    np.testing.assert_array_equal(labels, [[0, 1]])


def test_test_labels_cannot_define_training_classes(write_dataset):
    root = write_dataset("Tiny", [[1, 2, 3]], [0], [[4, 5, 6]], [1])
    with pytest.raises(ValueError, match="absent from TRAIN"):
        load_data("Tiny", data_dir=root)


def test_source_rows_target_columns_and_explicit_target_exclusion(tmp_path):
    names = ["A", "B", "T", "C"]
    values = [[0, 8, 2, 3], [8, 0, 0, 4], [9, 1, 0, 5], [9, 9, np.inf, 0]]
    pd.DataFrame(values, index=names, columns=names).to_csv(tmp_path / "scores.csv")
    np.testing.assert_array_equal(select_source_datasets("T", "scores", 2, tmp_path), ["B", "A"])
    with pytest.raises(ValueError, match="only 2 finite"):
        select_source_datasets("T", "scores", 3, tmp_path)


def test_subset_npy_without_labels_is_rejected(tmp_path):
    np.save(tmp_path / "scores.npy", np.zeros((3, 3)))
    with pytest.raises(ValueError, match="full UCR order"):
        select_source_datasets("Coffee", "scores", 1, tmp_path)


def test_default_metric_alias(tmp_path):
    pd.DataFrame([[0, 1], [2, 0]], index=["S", "T"], columns=["S", "T"]).to_csv(
        tmp_path / "shapelet_minimum_len15_nb10.csv"
    )
    assert select_source_datasets("T", "Minimum_Shapelet", 1, tmp_path).tolist() == ["S"]


def test_existing_legacy_metric_filename_takes_precedence(tmp_path):
    from utils.constants import UCR_list

    legacy = np.ones((len(UCR_list), len(UCR_list)))
    np.fill_diagonal(legacy, 0)
    np.save(tmp_path / "Minimum_Shapelet.npy", legacy)
    pd.DataFrame([[0, 1], [1, 0]], index=["Coffee", "Beef"], columns=["Coffee", "Beef"]).to_csv(
        tmp_path / "shapelet_minimum_len15_nb10.csv"
    )
    with pytest.warns(UserWarning, match="legacy NPY"):
        assert select_source_datasets("Coffee", "Minimum_Shapelet", 1, tmp_path).tolist() == [
            UCR_list[0]
        ]
