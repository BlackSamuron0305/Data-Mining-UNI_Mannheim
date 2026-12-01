# Naive Bayes variants

The default remains GaussianNB with quantile scaling and `var_smoothing=0.01`. The new variants are experimental;
no training or evaluation on the real chess tables has been performed for this change.

| Option | Behaviour |
| --- | --- |
| `--variant gaussian` | Existing Gaussian preprocessing and classifier |
| `--variant discrete` | Quantile bins for numbers, explicit binary/categorical codes, CategoricalNB with Laplace smoothing |
| `--select-features` | Forward selection scored by validation log loss |
| `--calibration holdout` | Reserve calibration games and return the uncalibrated model |
| `--calibration isotonic` | Use the same reserved games and apply an isotonic probability mapping |

Discrete preprocessing produces one code per original feature. Code 0 means missing, code 1 is reserved for
unknown values, and observed categories start at 2. Numeric outliers go to the end bins. Binary 0/1 values are
encoded directly. Categories are not one-hot encoded and numbers need no Gaussian distribution assumption.
Numeric bin edges use only observed fitting values, with positive sample weights when supplied. A feature with
no observed fitting values accepts later observations as unknown. Missing and unknown codes are reserved even
when absent from the fitting data; positive `alpha` gives them nonzero class-conditional probabilities.

## Separate experiments

After the transformed tables exist, compare each change with the matching Gaussian reference:

```bash
uv run python -m src.04_data_mining.naive_bayes.train --features engine --variant discrete --n-bins 20 --alpha 1 --name engine_bins
uv run python -m src.04_data_mining.naive_bayes.train --features engine --select-features --name engine_selected
uv run python -m src.04_data_mining.naive_bayes.train --features engine --variant discrete --select-features --name engine_bins_selected
```

For calibration, keep model settings and feature selection fixed and compare `holdout` with `isotonic`. Both
modes reserve the same whole fitting games before any selection or preprocessing. Comparing a full-data model
with a calibrated model alone would mix the calibration effect with a change in training size.

```bash
uv run python -m src.04_data_mining.naive_bayes.train --features engine --calibration holdout --name engine_cal_reference
uv run python -m src.04_data_mining.naive_bayes.train --features engine --calibration isotonic --name engine_cal_isotonic
```

These are single configurations, not tuned results. First tune a suitable model on validation data, then freeze
its settings for the calibration comparison. Test data is reserved for the final comparison.

## Forward selection

Selection starts with the best single varying feature and adds features only when validation log loss improves
by more than `--selection-min-gain` (default 0.0001), up to `--selection-max-features` (default 10). It always keeps
at least one feature; compare this variant with the full reference before deciding to retain it.

The fitting and validation subsets each contain about `--selection-moves` moves (default 100,000), selected as
whole games. Fitting targets and validation targets have different roles: preprocessing is fitted on fitting
rows only, while validation scores choose the subset. Calibration targets do not enter either step. All chosen
inputs are subsequently refitted on all available fitting rows, so capped-selection scores are diagnostics and
not the final model scores.

Preprocessing is cached during selection. An original Gaussian feature's missing indicators and category columns
are selected together. Discrete features remain one column each. The selection trace records accepted and rejected
additions and the actual fitting/validation move counts. The first rejected addition stops the search; reaching
the configured maximum also stops it.

## Tuning and outputs

Use `--fit-options` to hold an experiment fixed and a new run name to preserve reference results:

```bash
uv run python -m src.04_data_mining.tune --method naive_bayes --features engine --space wide --trials 20 --fit-options '{"variant":"discrete"}' --name engine_bins_tuned
uv run python -m src.04_data_mining.tune --method naive_bayes --features engine --space wide --trials 20 --fit-options '{"variant":"gaussian","select_features":true}' --name engine_selected_tuned
```

Gaussian searches tune scaling and `var_smoothing`. Discrete searches tune `n_bins` and `alpha` instead. Wide
searches with selection also tune its maximum feature count. Fixed options are excluded from the search, and
resuming a search with different fixed options is rejected.

Every run saves `selected_columns.csv`. Selection runs also save `selection.csv`, and discrete runs save
`bin_edges.csv`. The common model, predictions and settings retain the selected feature names and optional
calibrator. Both direct training and tuning export these artifacts.

Discrete class counts are accumulated in batches of `--batch-rows` (default 100,000); predictions use that limit
for both variants. Sample weights are applied to the classifier, and discrete numeric bins also use them.
Gaussian fitting preserves the previous full-matrix procedure. Input tables still need to fit in memory; use
`--max-games` for small real-data checks and set the full experiment's memory budget when data is ready.
