"""Keep numerical tests small and avoid touching the research data tree."""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("NUMBA_NUM_THREADS", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pytest


@pytest.fixture
def write_dataset(tmp_path):
    def write(name, x_train, y_train, x_test=None, y_test=None):
        folder = tmp_path / "data" / name
        folder.mkdir(parents=True, exist_ok=True)
        np.savetxt(
            folder / f"{name}_TRAIN.tsv", np.column_stack((y_train, x_train)), delimiter="\t"
        )
        if x_test is not None:
            np.savetxt(
                folder / f"{name}_TEST.tsv", np.column_stack((y_test, x_test)), delimiter="\t"
            )
        return tmp_path / "data"

    return write
