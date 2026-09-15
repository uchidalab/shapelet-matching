"""Select source datasets, pre-train a backbone, and fine-tune on a target."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import warnings

import pandas as pd

from shapelet_matching.data import validate_dataset_name
from shapelet_matching.ranking import select_source_datasets
from utils.constants import UCR_list

MODEL_NAMES = (
    "vgg",
    "lstm1",
    "lstm",
    "lstm2",
    "blstm1",
    "blstm2",
    "lstmfcn",
    "resnet",
    "mlp",
    "lenet",
)


def run_transfer_learning(
    target,
    metric,
    num_sources,
    model_arch="vgg",
    pre_train_iterations=10000,
    fine_tune_iterations=5000,
    save_pre_trained=False,
    save_fine_tuned=False,
    fine_tuning_only=False,
    *,
    data_dir="data",
    score_dir="score",
    model_dir="model_save",
    seed=None,
    batch_size=32,
    verbose=1,
):
    """Return (test loss, test accuracy, selected sources), or raise on failure."""
    from tensorflow import keras
    from utils.transfer_learning import pre_train_multi_source, fine_tuning

    validate_dataset_name(target)
    validate_dataset_name(metric)
    if model_arch not in MODEL_NAMES:
        raise ValueError(f"Unknown model {model_arch!r}; choose from {MODEL_NAMES}")
    if num_sources < 1 or pre_train_iterations < 1 or fine_tune_iterations < 1 or batch_size < 1:
        raise ValueError("Source count, iteration counts, and batch size must be positive")
    if seed is not None:
        keras.utils.set_random_seed(seed)
    directory = Path(model_dir) / model_arch / metric / str(num_sources)
    checkpoint = directory / f"{target}.keras"
    sources = None
    if fine_tuning_only:
        if not checkpoint.is_file():
            legacy = Path(model_dir) / metric / str(num_sources) / f"{target}.h5"
            if not legacy.is_file():
                raise FileNotFoundError(f"Pre-trained checkpoint not found: {checkpoint}")
            warnings.warn(f"Loading legacy checkpoint: {legacy}", UserWarning, stacklevel=2)
            checkpoint = legacy
        pre_trained = keras.models.load_model(checkpoint, compile=False)
    else:
        sources = select_source_datasets(target, metric, num_sources, score_dir)
        print(f"{target}: selected {', '.join(sources)}")
        pre_trained = pre_train_multi_source(
            source_list=sources,
            target=target,
            model_architecture=model_arch,
            dataset_balancing=True,
            save_model=save_pre_trained,
            metric=metric,
            nb_iterations=pre_train_iterations,
            save_path=checkpoint,
            data_dir=data_dir,
            batch_size=batch_size,
            verbose=verbose,
        )
    loss, accuracy = fine_tuning(
        target=target,
        pre_trained_model=pre_trained,
        nb_iterations=fine_tune_iterations,
        batch_size=batch_size,
        data_dir=data_dir,
        save_model=save_fine_tuned,
        save_path=directory / f"{target}_fine_tuned.keras",
        verbose=verbose,
    )
    return loss, accuracy, sources


def run_experiment(
    metric,
    num_sources,
    model_arch="vgg",
    pre_train_iterations=10000,
    fine_tune_iterations=5000,
    save_pre_trained=False,
    save_fine_tuned=False,
    *,
    targets=None,
    result_dir="result",
    **kwargs,
):
    """Run requested targets and retain explicit error rows for failed runs."""
    from tensorflow import keras

    target_names = list(UCR_list if targets is None else targets)
    if not target_names or len(set(target_names)) != len(target_names):
        raise ValueError("Targets must be nonempty and unique")
    for target in target_names:
        validate_dataset_name(target)
    if targets is None:
        scope = "experiment"
    elif len(target_names) == 1:
        scope = target_names[0]
    else:
        scope = "targets-" + hashlib.sha256("\0".join(target_names).encode()).hexdigest()[:12]
    rows = []
    for target in target_names:
        row = {
            "dataset": target,
            "source_list": "[]",
            "accuracy": None,
            "loss": None,
            "status": "failed",
            "error": "",
            "model": model_arch,
            "metric": metric,
            "num_sources": num_sources,
            "seed": kwargs.get("seed"),
            "pre_train_iterations": pre_train_iterations,
            "fine_tune_iterations": fine_tune_iterations,
            "fine_tuning_only": kwargs.get("fine_tuning_only", False),
        }
        try:
            loss, accuracy, sources = run_transfer_learning(
                target,
                metric,
                num_sources,
                model_arch,
                pre_train_iterations,
                fine_tune_iterations,
                save_pre_trained,
                save_fine_tuned,
                **kwargs,
            )
            if not (math.isfinite(loss) and math.isfinite(accuracy)):
                raise FloatingPointError("Non-finite test loss or accuracy")
            row.update(
                loss=loss,
                accuracy=accuracy,
                status="ok",
                source_list=json.dumps([] if sources is None else sources.tolist()),
            )
            print(f"{target}: loss={loss:.6f}, accuracy={accuracy:.6f}")
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
            print(f"{target}: {row['error']}")
        finally:
            keras.backend.clear_session()
        rows.append(row)
    results = pd.DataFrame(rows)
    output_dir = Path(result_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    mode = "fine_tuning" if kwargs.get("fine_tuning_only") else "transfer"
    seed = kwargs.get("seed")
    output = (
        output_dir / f"{metric}_{num_sources}_{model_arch}_{scope}_{mode}_seed{seed}_result.csv"
    )
    results.to_csv(output, index=False)
    print(f"Results saved to {output} ({(results.status == 'failed').sum()} failed targets)")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target", "-t", required=True, help="Dataset name, or experiment for all 128"
    )
    parser.add_argument(
        "--metric",
        default="Minimum_Shapelet",
        help="Score file stem (legacy default aliases shapelet_minimum_len15_nb10)",
    )
    parser.add_argument("--dataset-number", "-dn", type=int, required=True)
    parser.add_argument("--model", choices=MODEL_NAMES, default="vgg")
    parser.add_argument("--pre-iteration", "-pi", type=int, default=10000)
    parser.add_argument("--transfer-iteration", "-ti", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=None, help="Seed Python, NumPy and TensorFlow")
    parser.add_argument(
        "--gpus",
        default="",
        help="Set CUDA_VISIBLE_DEVICES before importing TensorFlow; -1 for CPU",
    )
    parser.add_argument("--save-pre-trained-model", "-sv-pm", action="store_true")
    parser.add_argument("--save-fine-tuned-model", "-sv-fm", action="store_true")
    parser.add_argument("--fine-tuning-only", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--score-dir", type=Path, default=Path("score"))
    parser.add_argument("--model-dir", type=Path, default=Path("model_save"))
    parser.add_argument("--result-dir", type=Path, default=Path("result"))
    parser.add_argument("--quiet", action="store_true", help="Suppress training progress bars")
    args = parser.parse_args(argv)
    if min(args.dataset_number, args.pre_iteration, args.transfer_iteration, args.batch_size) < 1:
        parser.error("Source count, iterations and batch size must be positive")
    if args.gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    for name in (args.target, args.metric):
        validate_dataset_name(name)
    results = run_experiment(
        args.metric,
        args.dataset_number,
        args.model,
        args.pre_iteration,
        args.transfer_iteration,
        args.save_pre_trained_model,
        args.save_fine_tuned_model,
        targets=None if args.target == "experiment" else [args.target],
        result_dir=args.result_dir,
        data_dir=args.data_dir,
        score_dir=args.score_dir,
        model_dir=args.model_dir,
        seed=args.seed,
        batch_size=args.batch_size,
        fine_tuning_only=args.fine_tuning_only,
        verbose=0 if args.quiet else 1,
    )
    return 1 if (results.status == "failed").any() else 0


if __name__ == "__main__":
    raise SystemExit(main())
