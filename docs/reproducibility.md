# Paper correspondence and reproducibility

The refactor is based on the initial public-code commit `b60474f` and these supplied reference files. They were read from the surrounding research directory; the code does not depend on that directory at runtime.

| Reference | SHA-256 |
| --- | --- |
| Final manuscript, `PR_lee_arxiv (1).pdf` | `ef6fdb9b1325266010f8bd293762f5d5fe7b748ae364c04755f89b848f4e3ece` |
| LaTeX source, `PR_lee_arxiv (1).zip`, `main.tex` | `47c2d99bb80e70541e4fd3224b9155aa4f2450828d216bcad5f3e10abbf7952c` |
| Supplied overview, `graph-abst-fixed copy.pdf` | `e77e26cfc5598a4193a7d57cf624b40dab872aad76164377ebdc44676f2b2e96` |

The overview PDF is copied byte-for-byte to `figure/graph-abst-fixed.pdf`; its PNG preview is rendered using `pdftoppm -png -singlefile -scale-to 2000 figure/graph-abst-fixed.pdf figure/graph-abst-fixed`.

## Implemented definitions

- **Shapelet Discovery (Section 5.2):** one class against all others, with NaN separators between original series. The score is `P(class, other) - P(class, class)`; the largest finite values are selected. Finite windows are required independently of the profile values. Selection is stable for exact ties.
- **Matrix-profile convention:** the initial release called `stumpy.stump` without overriding `normalize`; that z-normalized subsequence distance is retained. The manuscript writes Euclidean norms without spelling out this internal STUMPY convention. Extracted arrays and the downstream distance measures retain archive amplitudes. No claim is made that normalized and unnormalized matrix profiles are equivalent. See the [STUMPY API](https://stumpy.readthedocs.io/en/latest/api.html#stumpy.stump).
- **CPU discovery runtime:** the extraction CLI defaults `NUMBA_DISABLE_CUDA=1`, because it calls CPU `stump()` and does not require STUMPY to eagerly compile CUDA kernels. Numba is pinned to 0.61.2 after an import incompatibility was observed with 0.67.0. TensorFlow GPU visibility is configured separately.
- **Algorithm 2:** with source duplication enabled, repeat the full source list `ceil(n/m)` times when `m < n`. Do not truncate the expanded list or randomly select its remainder. Greedily select the closest currently available source-target pair; each expanded source entry is used at most once, and each target entry once. Average selected distances. This is directional and need not minimize total assignment cost.
- **Average / Minimum Shapelet:** mean / minimum over all raw Euclidean source-target pairs. Actual array sizes determine the denominator.
- **Algorithm 1 data handling:** source selection and aggregation use TRAIN only. Sources are resized with the original skimage interpolation, oversampled to the largest source size, and assigned disjoint class labels. Repetition preserves full-copy class ratios; the randomly sampled remainder preserves them in expectation rather than exactly.
- **Training budget:** the requested number of iterations now means the exact number of optimizer updates. Finite shuffled minibatches, including a possible partial batch, are repeated until that budget is reached. The original epoch-rounding approximation could substantially exceed the budget on small datasets.
- **Fine-tuning:** clone the checkpoint's actual backbone, replace its final Dense head, and train all layers. The original checkpoint stays unchanged. A saved target model includes the trained target head.

## Compatibility and deliberate corrections

The original CLI entry points are retained. Shapelet length 15, 10 candidates per class, model `vgg`, batch size 32, learning rate `1e-4`, 10,000/5,000 iteration defaults, and the opt-in source-duplication flag remain unchanged. The legacy CLI metric default `Minimum_Shapelet` uses an exact file of that name when present and otherwise resolves to `shapelet_minimum_len15_nb10`.

The unused `utils.input_data` module and the `utils.datasets` helpers `class_offset`, `class_modifier_add`, and `class_modifier_multi` have been removed. UCR data loading is provided by `shapelet_matching.data`; `utils.datasets.nb_classes` remains for legacy shapelet validation.

Corrections alter outputs and require regenerating derived artifacts:

1. Reverse the discovery score to match the paper; preserve the first time sample instead of dropping it a second time after reading labels.
2. Exclude invalid windows instead of converting invalid scores to zero. Save fewer candidates with a warning when necessary; raise if none are valid.
3. Use the paper's deterministic whole-list source duplication.
4. Write consistent `shapelet_matching_mean[_source_duplication]_len..._nb...` filenames. Use CSV labels for ordering rather than assuming every matrix is a full 128-dataset array. Rows are sources, columns targets. Target exclusion happens before top-K selection; only finite distances can be selected.
5. Count actual candidates for all distance reductions. Missing files, invalid arrays and changed extraction hashes raise errors instead of manufacturing large finite distances.
6. Honor model choice during fine-tuning, model-save flags and fine-tuning-only mode for both individual targets and experiments. Set GPU visibility before importing TensorFlow. Record failures and exit nonzero when a target fails, including non-finite metrics or weights. Name result CSVs by target scope to preserve separate single-target runs.

Shapelet arrays retain the layout `shapelets/len<L>_nb<Q>/<dataset>/<class>.npy`, with a provenance manifest added per dataset. `generate_shapelet()` now returns a dictionary of **all** class arrays; the original returned only the last class. The malformed initial matching filenames with doubled underscores are not generated; rerun scoring to produce the documented names.

Unannotated legacy shapelets are readable with a warning, but cannot be certified as using the corrected sign. Known UCR datasets must still have every expected class file. Legacy full-size NPY score matrices are readable in `UCR_list` order with a warning; subset matrices must have the labelled CSV. The historical `<metric>/<K>/<target>.h5` checkpoint layout is a fallback for fine-tuning only. New checkpoints use `<model>/<metric>/<K>/<target>.keras` to avoid collisions between architectures. Reproducible new runs should use freshly generated shapelets and scores.

## Limits of paper reproduction

The final manuscript evaluates VGG, ViT and PatchTST, uses K=16, and repeats fine-tuning three times from a fixed pre-trained checkpoint. This release retains the supplied model collection and does not add the two Transformer implementations. The original VGG pools after all three convolution blocks, whereas the final manuscript describes pooling after the first two followed by global average pooling. The existing architecture is preserved; changing it would invalidate existing checkpoint compatibility. Other bundled backbones are legacy utilities, not additional validated paper reproductions.

The manuscript's Transformer iteration budgets (20,000/10,000) and overlapping/non-overlapping patch settings are consequently reference information, not executable presets here. Using K=16 is a reported experimental setting, not a claim that it is universally optimal.

`--seed` seeds Python, NumPy and TensorFlow. Exact numerical repeatability can still depend on platform, TensorFlow kernels and device. Extraction records input hashes and NumPy/STUMPY/Numba versions; `uv.lock` captures the full resolved environment. Keep the generated manifests and result CSVs alongside the corresponding data and checkpoints.

The included validation separates:

| Level | Evidence |
| --- | --- |
| Implementation | CLI imports, parameter/path validation, save/load and nonzero failure reporting |
| Synthetic mathematics | Independent brute-force matrix-profile and greedy-matching oracles; finite-window and sign regressions |
| Training mechanics | Exact optimizer-update counts, backbone transfer, saved-head shape and checkpoint immutability on tiny CPU fixtures |
| Benchmark / paper performance | Not run; no new accuracy, transferability, or significance claims |

Local validation commands and results are recorded in [validation.md](validation.md).
