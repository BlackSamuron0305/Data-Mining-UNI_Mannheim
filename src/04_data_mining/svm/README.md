# SVM variants

The default remains the linear hinge-loss SGD reference, standard scaling, inverse-frequency class costs and
Platt calibration. Its legacy full-matrix procedure remains available. New variants have only been checked on
artificial data; real chess training and evaluation are pending.

| Option | Behaviour |
| --- | --- |
| `--kernel linear` | Original linear margin learner |
| `--kernel rbf` | Random Fourier features from `RBFSampler` followed by the same hinge-loss learner |
| `--mode stream` | Transform and train in batches, including calibration and validation scoring |
| `--average` | Average SGD parameter updates |
| `--calibration isotonic` | Fit an isotonic mapping directly on calibration margins instead of using the Platt sigmoid |
| `--fit-moves N` | Uniform whole-game fitting subset after reserving calibration games |
| `--downsample-moves N` | All fitting blunders plus a weighted random share of non-blunders |

`mode=auto` streams RBF and internally capped/sampled runs; otherwise it retains the legacy linear procedure.
RBF rejects `mode=legacy` to avoid materialising a huge expanded matrix. The streaming preprocessor is fitted on
about `--prep-moves` moves from whole fitting games (default 200,000), before either internal fitting cap. Training,
scoring and prediction transform at most `--batch-rows` rows at a time (default 10,000). Original input tables are
still loaded in memory by the shared loader.

## Separate kernel and training comparisons

Use a streaming linear reference to isolate RBF from the change in optimisation and preprocessing sample:

```bash
uv run python -m src.04_data_mining.svm.train --features engine --mode stream --class-weight none --name engine_linear_stream
uv run python -m src.04_data_mining.svm.train --features engine --kernel rbf --mode stream --class-weight none --name engine_rbf
```

After these, compare scaling, class costs and averaged SGD separately. Keep fitting/validation games and resource
limits the same, and tune regularisation for each variant. `gamma` controls the RBF neighbourhood width;
`n_components` controls approximation size, computation and memory. These commands are configurations, not
measured or tuned results.

`--class-weight auto` preserves the old `balanced` setting; `--unweighted` disables it. Explicit `none`,
`balanced`, or a positive number override that setting. A number uses costs `{0: 1, 1: number}`. Balancing is
computed from effective class counts, including any sample weights. Class costs intentionally change the margin
objective; inverse-selection weights correct sampling. Keep them separate in the first experiments.

## Calibration comparisons

Calibration games are split before preprocessing, fitting caps and sampling. Platt and isotonic modes use exactly
the same split. Early stopping selects the underlying SVM by Platt-calibrated validation log loss for both modes,
so a calibration comparison does not also change the selected epoch. Isotonic is fitted on raw margins, avoiding
information loss from a saturated sigmoid.

Freeze all model settings before comparing the two mappings. Use the same kernel, components, scaling, class
costs and data limits, changing only `--calibration` and the run name. The history records the chosen mapping's
`log_loss_valid` and the fixed Platt `log_loss_selection`. Pruning reports the actual mapping's validation loss.
The selected epoch is determined by `log_loss_selection`, so it need not minimise an isotonic run's own curve.

## Sampling controls

For a comparison with a common physical fitting budget:

```bash
uv run python -m src.04_data_mining.svm.train --features engine --mode stream --class-weight none --fit-moves 5000000 --name engine_uniform5m
uv run python -m src.04_data_mining.svm.train --features engine --mode stream --class-weight none --downsample-moves 5000000 --name engine_weighted5m
```

Uniform caps keep whole fitting games and may slightly exceed the requested row count. Weighted downsampling
keeps every blunder, samples non-blunders and passes inverse-selection weights to SGD. It must leave room for all
blunders and at least one non-blunder. Calibration and preprocessing samples remain the same for the same input
and settings. The two internal caps are mutually exclusive. Retune `alpha` after changing sampling or weights;
weights are not normalised and correct probabilities are not guaranteed solely by weighting.

`fit(..., sample_weight=weights)` also accepts aligned external weights and applies their calibration portion to
Platt/isotonic fitting. Prefer internal sampling to keep calibration rows intact. Supplied weights cannot be
combined with internal weighted downsampling.

## Tuning and saved results

Use a new name and fixed options to keep experiments distinct:

```bash
uv run python -m src.04_data_mining.tune --method svm --features engine --space wide --trials 20 --fit-options '{"kernel":"rbf","mode":"stream","class_weight":"none","transform":"standard"}' --name engine_rbf_tuned
```

This searches `alpha`, `gamma`, `n_components` and averaging. Fixed options are excluded. Linear searches do not
vary RBF parameters. Wide searches can also compare scaling and class costs when not fixed. Grid search supports
kernel-specific parameters too. Progress pruning uses validation log loss only when that is the objective.

When an internal `fit_moves` or `downsample_moves` cap is requested, tuning passes the full refit input to the
method rather than first discarding games through the shared cap. The run records `method_sampling`, actual
`svm_rows`, `original_svm_rows`, preprocessing rows and the internal sampling strategy.

Direct training and tuning export `coefficients.csv` and `class_costs.csv`, alongside the common model,
predictions, settings and history. RBF coefficients refer to random basis features, not original chess features.
Old saved Platt models remain readable. Use validation games to choose variants and the test games only for the
final report after selection.
