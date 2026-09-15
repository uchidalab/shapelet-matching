# Validation

## Run the checks

Use the locked training environment from the repository root:

```bash
uv sync --locked --extra train
.venv/bin/ruff check --no-cache .
PYTHONDONTWRITEBYTECODE=1 UV_CACHE_DIR=.uv-cache NUMBA_DISABLE_CUDA=1 NUMBA_CACHE_DIR="$PWD/.validation/numba-cache" uv run --locked --extra train pytest -q --basetemp=.test_tmp
git diff --check
```

Without the `train` extra, pytest skips the TensorFlow test module. Test fixtures use temporary data and CPU execution.

To build the distributions:

```bash
PYTHONDONTWRITEBYTECODE=1 UV_CACHE_DIR=.uv-cache uv build --out-dir .validation/dist
```

## Recorded results

| Check | Date | Result |
| --- | --- | --- |
| Python 3.11.15, TensorFlow 2.16.2 | 2026-09-15 | 53 tests passed; no skips or warnings |
| Python 3.12.13, without TensorFlow | 2026-09-14 | 38 tests passed; 1 training-module skip |
| UCR Coffee, GunPoint, Chinatown | 2026-09-14 | 20 finite shapelets per dataset; matching, minimum and average distances computed |
| CPU training and checkpoint reuse | 2026-09-14 | Coffee VGG completed two pre-training and two fine-tuning updates; saved checkpoints loaded and remained unchanged during reuse; legacy H5 fallback also ran |
| Packaging | 2026-09-14 | Wheel and source archive built; isolated wheel imports passed; source archive tests: 38 passed, 15 training tests deselected |

The tests cover independent matrix-profile and greedy-matching oracles, extraction boundaries and score sign, data splits, distance orientation, training update counts, and checkpoint isolation.

## Scope and limitations

These checks validate implementation behavior and training mechanics on small fixtures. No full 128-dataset benchmark, paper-accuracy reproduction, statistical significance analysis, or GPU training validation was performed. GitHub Actions results are separate from these local checks.

CPU discovery requires a usable Numba/STUMPY environment; the extraction CLI disables STUMPY's eager CUDA compilation by default. TensorFlow GPU runtime compatibility is outside the recorded validation. Historical H5 checkpoints may depend on their original Keras version.
