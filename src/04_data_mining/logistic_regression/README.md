# Logistic regression variants

The default is the paper's linear L2 model: standard scaling and batch logistic regression with `C=1` unless
tuned. The new variants are separate experiments; their performance on real chess data has not been measured yet.

| Variant | Numeric features |
| --- | --- |
| `linear` | Scaled numbers |
| `splines` | Cubic spline bases for numbers with more than two distinct fitting values; binary inputs stay numeric |
| `interactions` | Scaled numbers plus pairwise products of selected numeric columns |
| `combined` | Spline bases and binary inputs plus products of the selected, scaled original numbers |

All variants retain training-fitted missing indicators and one-hot categories. Splines use fitting-data quantiles
as knots; if repeated values give duplicate knots, that column uses uniformly spaced knots over its fitting range.
Products do not duplicate the original columns. Their inputs are the strongest 8 numeric columns by default,
ranked by absolute coefficients of a training-only L2 logistic model on at most 50,000 fitting rows. That ranking
uses sample weights when supplied and favours marginal linear signals. No validation or test labels enter it.

`--l1-ratio 0` uses L2; values between 0 and 1 use elastic net, and 1 uses L1. The batch solver uses `C` as inverse
regularisation strength. `--transform standard|quantile|minmax` chooses the numeric scaler.

One setting, saved under a separate name:

```bash
uv run python -m src.04_data_mining.logistic_regression.train --features engine --variant splines --n-knots 5 --name engine_splines
uv run python -m src.04_data_mining.logistic_regression.train --features engine --variant interactions --interaction-top 8 --name engine_interactions
uv run python -m src.04_data_mining.logistic_regression.train --features engine --variant combined --l1-ratio 0.5 --name engine_combined_elastic
```

For a fair study, start with the previous `logistic_regression/engine_tuned` reference, then compare splines,
products and their combination with standard scaling and L2. Next compare elastic net and quantile scaling.
Tune regularisation for each variant, with the same fitting and validation games and comparable search budgets.
The commands describe experiments to run after step 3's tables exist.

## Tuning a fixed variant

Use a new run name and `--fit-options` to keep a variant fixed. Fixed parameters are excluded from the search;
the remaining ranges depend on the variant and solver.

```bash
uv run python -m src.04_data_mining.tune --method logistic_regression --features engine --space wide --trials 20 --fit-options '{"variant":"splines","transform":"standard","l1_ratio":0.0}' --name engine_splines_tuned
```

This example searches `C` and `n_knots`. Products add `interaction_top`; leaving `l1_ratio` or `transform` unfixed
allows their wide ranges to be searched. A resumed search rejects changed fixed options. Grid search uses `C` for
the batch solver and `sgd_alpha` for SGD. Both direct training and tuning export named coefficients.

## Larger training sets

The batch solver materialises its full expanded fitting matrix. `--solver sgd` instead prepares on up to 200,000
rows from whole fitting games and transforms moves in batches of 100,000 during training and prediction. It uses
logistic loss, averaged SGD and early stopping on validation log loss. The original input tables still need to fit
in memory; loading them is not streamed by this module.

```bash
uv run python -m src.04_data_mining.logistic_regression.train --features engine --solver sgd --variant linear --name engine_sgd_linear
uv run python -m src.04_data_mining.tune --method logistic_regression --features engine --space wide --trials 20 --fit-options '{"solver":"sgd","variant":"combined","transform":"standard","l1_ratio":0.5}' --name engine_sgd_combined_tuned
```

Compare expanded SGD models with a linear SGD reference using the same preprocessing sample, batches and search
budget, then compare with the batch reference. SGD tunes `sgd_alpha`, not `C`. `--batch-rows`, `--prep-moves`,
`--max-epochs` and `--patience` control its resources. Pruning reports validation log loss and is enabled only when
that is also the tuning objective.

`fit(..., sample_weight=weights)` supports the common downsampling helper. `fit_calibrated` can return calibrated
and uncalibrated versions of the same logistic fit; both keep the prediction batch limit. Test sampling, scaling,
feature expansion and calibration separately before combining helpful changes.

Every saved run has `coefficients.csv` and `interaction_columns.csv`, as well as the common predictions, settings
and model. A spline coefficient describes a basis term; interpret its feature's combined curve rather than one
coefficient alone. SGD runs also save their validation history. Use `--max-games` for small runs and choose final
variants on validation games before reporting the test games.
