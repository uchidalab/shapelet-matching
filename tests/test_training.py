import numpy as np
import pytest

tf = pytest.importorskip("tensorflow", reason="Install the train extra for training tests")
from tensorflow import keras  # noqa: E402 - optional dependency checked above

from utils.models import get_model  # noqa: E402
from utils.transfer_learning import (  # noqa: E402
    build_finetuning_model,
    fine_tuning,
    prepare_multi_source_data,
    train_for_iterations,
)

pytestmark = pytest.mark.training


def tiny_model(num_classes=3):
    inputs = keras.Input((8, 1))
    features = keras.layers.Dense(4, activation="relu")(keras.layers.Flatten()(inputs))
    return keras.Model(inputs, keras.layers.Dense(num_classes, activation="softmax")(features))


@pytest.mark.parametrize("samples,batch_size,iterations", [(2, 32, 3), (35, 32, 3), (5, 2, 4)])
def test_exact_optimizer_update_budget(samples, batch_size, iterations):
    keras.utils.set_random_seed(11)
    model = tiny_model()
    model.compile(optimizer=keras.optimizers.Adam(1e-4), loss="categorical_crossentropy")
    x = np.random.normal(size=(samples, 8, 1)).astype(np.float32)
    y = np.eye(3, dtype=np.float32)[np.arange(samples) % 3]
    before = [v.copy() for v in model.get_weights()]
    train_for_iterations(model, x, y, iterations, batch_size, verbose=0)
    assert int(model.optimizer.iterations.numpy()) == iterations
    assert any(not np.array_equal(a, b) for a, b in zip(before, model.get_weights()))
    assert all(np.isfinite(w).all() for w in model.get_weights())


@pytest.mark.parametrize("architecture", ["vgg", "lstm1", "resnet"])
def test_preserves_actual_backbone_and_changes_only_head(architecture):
    original = get_model(architecture, (16, 1), 3)
    adapted = build_finetuning_model(original, 2)
    assert adapted.output_shape == (None, 2)
    for old, new in zip(original.layers[:-1], adapted.layers[:-1]):
        assert type(old) is type(new)
        for a, b in zip(old.get_weights(), new.get_weights()):
            np.testing.assert_array_equal(a, b)
    assert adapted(np.zeros((2, 16, 1), np.float32)).shape == (2, 2)
    keras.backend.clear_session()


def test_finetuning_saves_target_model_and_does_not_mutate_checkpoint(write_dataset, tmp_path):
    rng = np.random.default_rng(74)
    root = write_dataset(
        "Target", rng.normal(size=(4, 8)), [0, 0, 1, 1], rng.normal(size=(2, 8)), [0, 1]
    )
    original = tiny_model(3)
    before = [w.copy() for w in original.get_weights()]
    checkpoint = tmp_path / "fine_tuned.keras"
    loss, accuracy = fine_tuning(
        "Target",
        original,
        nb_iterations=2,
        data_dir=root,
        save_model=True,
        save_path=checkpoint,
        verbose=0,
    )
    assert np.isfinite(loss) and 0 <= accuracy <= 1
    restored = keras.models.load_model(checkpoint)
    assert restored.output_shape == (None, 2)
    assert int(restored.optimizer.iterations.numpy()) == 2
    for a, b in zip(before, original.get_weights()):
        np.testing.assert_array_equal(a, b)


def test_balanced_sources_have_disjoint_labels_without_reading_test(write_dataset):
    root = write_dataset("A", np.full((2, 4), 3.0), [0, 1])
    write_dataset("B", np.full((4, 8), 9.0), [-1, -1, 3, 3])
    write_dataset("T", np.ones((2, 8)), [0, 1])
    x, y, classes = prepare_multi_source_data(["A", "B"], "T", data_dir=root)
    assert x.shape == (8, 8, 1) and classes == 4
    np.testing.assert_allclose(x[:4], 3)
    np.testing.assert_allclose(x[4:], 9)
    assert set(y[:4]) == {0, 1} and set(y[4:]) == {2, 3}


def test_invalid_model_name_is_actionable():
    with pytest.raises(ValueError, match="Unknown model name"):
        get_model("missing", (16, 1), 2)


def test_failed_experiment_preserves_finetuning_mode_and_returns_nonzero(monkeypatch, tmp_path):
    import main
    import pandas as pd

    monkeypatch.setattr(main, "UCR_list", ["A", "B"])
    status = main.main(
        [
            "--target",
            "experiment",
            "-dn",
            "1",
            "--fine-tuning-only",
            "--gpus",
            "-1",
            "--model-dir",
            str(tmp_path / "missing-models"),
            "--result-dir",
            str(tmp_path / "results"),
        ]
    )
    assert status == 1
    output = pd.read_csv(next((tmp_path / "results").glob("*.csv")))
    assert output["dataset"].tolist() == ["A", "B"]
    assert output["status"].tolist() == ["failed", "failed"]
    assert output["fine_tuning_only"].all()
    assert output["error"].str.contains("Pre-trained checkpoint not found", regex=False).all()


def test_different_targets_preserve_separate_result_files(monkeypatch, tmp_path):
    import main
    import pandas as pd

    monkeypatch.setattr(main, "run_transfer_learning", lambda *a, **kw: (0.5, 0.75, None))
    for target in ["Coffee", "Beef"]:
        main.run_experiment("metric", 2, targets=[target], seed=0, result_dir=tmp_path)
    outputs = sorted(tmp_path.glob("*.csv"))
    assert len(outputs) == 2
    assert {pd.read_csv(p).dataset.iloc[0] for p in outputs} == {"Coffee", "Beef"}


def test_divergent_finetuning_fails_before_saving(write_dataset, tmp_path):
    keras.utils.set_random_seed(8)
    values = np.full((4, 8), 1e30, dtype=np.float32)
    root = write_dataset("Target", values, [0, 0, 1, 1], values, [0, 0, 1, 1])
    checkpoint = tmp_path / "invalid.keras"
    with pytest.raises(FloatingPointError, match="Non-finite"):
        fine_tuning(
            "Target",
            tiny_model(3),
            nb_iterations=2,
            batch_size=4,
            data_dir=root,
            save_model=True,
            save_path=checkpoint,
            verbose=0,
        )
    assert not checkpoint.exists()


@pytest.mark.parametrize("loss,accuracy", [(np.nan, 0.5), (1.0, np.nan), (np.inf, 0.5)])
def test_nonfinite_results_cannot_be_marked_successful(monkeypatch, tmp_path, loss, accuracy):
    import main
    import pandas as pd

    monkeypatch.setattr(main, "run_transfer_learning", lambda *a, **kw: (loss, accuracy, None))
    status = main.main(["--target", "Coffee", "-dn", "2", "--result-dir", str(tmp_path)])
    assert status == 1
    result = pd.read_csv(next(tmp_path.glob("*.csv")))
    assert result.status.tolist() == ["failed"]
    assert "Non-finite" in result.error.iloc[0]
