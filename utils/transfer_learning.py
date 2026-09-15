"""Multi-source training utilities. TensorFlow is needed only for training."""

from pathlib import Path

import numpy as np

# Preserve the public data-loading import without making discovery depend on Keras.
from shapelet_matching.data import load_data, load_training_data


def resize_timeseries(data, target_length):
    """Resize a univariate series with the original skimage interpolation."""
    from skimage.transform import resize

    values = np.asarray(data, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[1] != 1 or target_length < 1:
        raise ValueError("Expected a univariate series and a positive target length")
    return resize(values, (target_length, 1), preserve_range=True)


def resize_dataset(dataset, target_length):
    return np.stack([resize_timeseries(row, target_length) for row in dataset])


def oversample_to_size(x_data, y_data, target_size):
    """Repeat all samples, then draw a random remainder (ratios in expectation)."""
    if len(x_data) == 0 or len(x_data) != len(y_data) or target_size < len(x_data):
        raise ValueError("Oversampling requires aligned nonempty arrays and target_size >= size")
    repetitions, remainder = divmod(target_size, len(x_data))
    indices = np.repeat(np.arange(len(x_data)), repetitions)
    if remainder:
        indices = np.concatenate((indices, np.random.randint(len(x_data), size=remainder)))
    return x_data[indices], y_data[indices]


def prepare_multi_source_data(source_list, target, dataset_balancing=True, data_dir="data"):
    """Load TRAIN only, resize, balance sources and assign disjoint label spaces."""
    sources = list(source_list)
    if not sources or len(set(sources)) != len(sources) or target in sources:
        raise ValueError("Sources must be nonempty, unique, and exclude the target")
    target_length = load_training_data(target, data_dir)[0].shape[1]
    loaded = [load_training_data(source, data_dir) for source in sources]
    maximum = max(len(x) for x, _, _ in loaded)
    data, labels, offset = [], [], 0
    for x_source, y_source, classes in loaded:
        x_source = resize_dataset(x_source, target_length)
        if dataset_balancing:
            x_source, y_source = oversample_to_size(x_source, y_source, maximum)
        data.append(x_source)
        labels.append(y_source + offset)
        offset += len(classes)
    return np.concatenate(data).astype(np.float32), np.concatenate(labels), offset


def train_for_iterations(model, x_train, y_train, nb_iterations, batch_size=32, verbose=1):
    """Perform exactly nb_iterations optimizer updates, including for tiny data."""
    import tensorflow as tf

    if nb_iterations < 1 or batch_size < 1 or not len(x_train):
        raise ValueError("Iterations, batch size, and training sample count must be positive")
    if len(x_train) != len(y_train):
        raise ValueError("Feature and label counts differ")
    batches = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(len(x_train), reshuffle_each_iteration=True)
        .batch(batch_size)
        .repeat()
    )
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    batches = batches.with_options(options)

    class RequireFiniteMetrics(tf.keras.callbacks.Callback):
        def on_train_batch_end(self, batch, logs=None):
            for name, value in (logs or {}).items():
                if not np.isfinite(value).all():
                    raise FloatingPointError(f"Non-finite training {name} at batch {batch}")

    history = model.fit(
        batches,
        epochs=1,
        steps_per_epoch=nb_iterations,
        verbose=verbose,
        shuffle=False,
        callbacks=[RequireFiniteMetrics()],
    )
    if any(not np.isfinite(weight).all() for weight in model.get_weights()):
        raise FloatingPointError("Non-finite model weights after training")
    return history


def pre_train_multi_source(
    source_list,
    target,
    dataset_balancing=True,
    model_architecture="vgg",
    save_model=False,
    metric="Class-Based_Shapelet",
    nb_iterations=10000,
    save_path=None,
    *,
    data_dir="data",
    batch_size=32,
    verbose=1,
):
    from tensorflow import keras
    from utils.models import get_model

    if save_model and save_path is None:
        raise ValueError("save_path must be provided when save_model=True")
    x_train, y_train, num_classes = prepare_multi_source_data(
        source_list, target, dataset_balancing, data_dir
    )
    model = get_model(model_architecture, x_train.shape[1:], num_classes)
    model.compile(
        loss="categorical_crossentropy",
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        metrics=["accuracy"],
    )
    labels = np.eye(num_classes, dtype=np.float32)[y_train]
    train_for_iterations(model, x_train, labels, nb_iterations, batch_size, verbose)
    if save_model:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        model.save(save_path)
    return model


def build_finetuning_model(pre_trained_model, num_classes):
    """Copy the actual backbone and replace its head without mutating its weights."""
    from tensorflow import keras

    if num_classes < 1:
        raise ValueError("num_classes must be positive")
    clone = keras.models.clone_model(pre_trained_model)
    clone.set_weights(pre_trained_model.get_weights())
    if not isinstance(clone.layers[-1], keras.layers.Dense):
        raise ValueError("Expected a Dense classification layer at the end of the backbone")
    output = keras.layers.Dense(num_classes, activation="softmax", name="target_classifier")(
        clone.layers[-1].input
    )
    model = keras.Model(inputs=clone.inputs[0], outputs=output)
    model.trainable = True
    return model


def fine_tuning(
    target,
    pre_trained_model,
    nb_iterations=5000,
    batch_size=32,
    *,
    data_dir="data",
    save_model=False,
    save_path=None,
    verbose=1,
):
    from tensorflow import keras

    if save_model and save_path is None:
        raise ValueError("save_path must be provided when save_model=True")
    x_train, y_train, x_test, y_test = load_data(target, categorical=True, data_dir=data_dir)
    x_train, x_test = x_train[..., None].astype(np.float32), x_test[..., None].astype(np.float32)
    if tuple(pre_trained_model.input_shape[1:]) != x_train.shape[1:]:
        raise ValueError("Checkpoint input shape differs from the target series shape")
    model = build_finetuning_model(pre_trained_model, y_train.shape[1])
    model.compile(
        loss="categorical_crossentropy",
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        metrics=["accuracy"],
    )
    train_for_iterations(model, x_train, y_train, nb_iterations, batch_size, verbose)
    test_loss, test_accuracy = model.evaluate(x_test, y_test, batch_size=batch_size, verbose=0)
    if not np.isfinite([test_loss, test_accuracy]).all():
        raise FloatingPointError("Non-finite test loss or accuracy after fine-tuning")
    if save_model:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        model.save(save_path)
    return float(test_loss), float(test_accuracy)
