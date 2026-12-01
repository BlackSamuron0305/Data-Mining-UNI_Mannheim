# Neural-network experiments

The reference is the existing scikit-learn Adam MLP: standard scaling, one seed from the project configuration,
constant learning rate, epoch-wise fitting and validation log-loss early stopping. The defaults retain this
procedure; the numeric precision is now consistently float32 for checkpoint scoring and saved predictions.
No PyTorch dependency is needed. The following options implement experiments; their benefit on chess moves
has not yet been measured. Only small artificial datasets have been used for the implementation checks.

## Separate variants

| Option | Purpose |
| --- | --- |
| `--transform` (`standard`, `minmax`, `quantile`) | Compare input scaling; quantile scaling maps training ranks to a normal distribution |
| `--batch-size N` | Adam minibatch size; searched over 256, 1024 and 4096 |
| `--lr-schedule` (`constant`, `plateau`) | Keep the base rate constant, or reduce it when validation log loss stops improving |
| `--lr-patience N --lr-factor F --min-learning-rate R` | Plateau delay, reduction factor and lower rate bound |
| `--seeds 42,43,44` | Fit distinct seeds and average their probabilities with equal weights |
| `--mode` (`auto`, `legacy`, `stream`) | Original full transformed matrix, or transform/train/predict in blocks |
| `--batch-rows N --prep-moves N` | Streaming transformation block size and approximate whole-game preprocessing budget |
| `--fit-moves N` | Uniform whole-game fitting cap after reserving calibration games |
| `--downsample-moves N` | Keep every blunder and sample non-blunders with inverse-selection weights |
| `--calibration` (`none`, `holdout`, `isotonic`) | Full reference fitting data, reserved calibration games without correction, or isotonic correction |

New direct-training variants require a separate `--name`. Begin by changing one option at a time. Compare streaming
against streaming with the same block/preprocessing settings, before attributing a sampling improvement to the
sampling strategy. Uniform and weighted fitting caps use identical preprocessing learned from the original
fitting games. Whole-game caps are approximate row budgets and can overshoot by the last game; weighted
sampling uses an exact row budget and must have room for all blunders plus one non-blunder.

The following commands are for later, when transformed data is available; they have not been executed on real
data. As with the other learners, direct training and tuning save validation and test predictions. Select
variants using validation results only; perform the final test evaluation after selection.

```bash
# Existing reference; use a separate name if preserving a previous run.
uv run python -m src.04_data_mining.neural_network.train --features engine --name engine_reference

# Change scaling only.
uv run python -m src.04_data_mining.neural_network.train --features engine --transform quantile --name engine_quantile

# Change the learning-rate schedule only.
uv run python -m src.04_data_mining.neural_network.train --features engine --lr-schedule plateau --name engine_plateau

# Compare single seed with three seeds using the same other settings.
uv run python -m src.04_data_mining.neural_network.train --features engine --seeds 42,43,44 --name engine_seeds

# Compare uniform/weighted caps on the same original fitting and calibration games.
uv run python -m src.04_data_mining.neural_network.train --features engine --mode stream --calibration holdout --fit-moves 5000000 --name engine_uniform
uv run python -m src.04_data_mining.neural_network.train --features engine --mode stream --calibration holdout --downsample-moves 5000000 --name engine_weighted

# Match the preceding weighted run's fitting games and settings, adding only calibration.
uv run python -m src.04_data_mining.neural_network.train --features engine --mode stream --calibration isotonic --downsample-moves 5000000 --name engine_weighted_isotonic
```

## Adam learning-rate adaptation

Each seed is monitored separately. The rate is reduced after `lr_patience` epochs without an improvement of at
least 1e-6 in validation log loss. Early stopping has a separate `patience`; the scheduler delay must be shorter
so the network gets epochs with a reduced rate before stopping. The rate never drops below
`min_learning_rate`. Lower rates do not reset Adam's learned moments or timestep.

scikit-learn's public `learning_rate='adaptive'` setting applies to SGD, not Adam. Its incremental Adam optimizer
also retains its original base rate when only the estimator's `learning_rate_init` changes. The small
`set_adam_rate` helper therefore updates the live optimizer's base rate as well. This uses a private
scikit-learn attribute; an explicit compatibility error and a test of the actual next weight update protect
against a future implementation change. The regular reference uses no private scheduling hook.

## Seeds, calibration and pruning

All seeds use the same preprocessor and sampled rows, with independent initial weights, fitting order and Adam
state. A stopped seed remains in the ensemble at its best checkpoint while others continue. Candidate ensembles
average each seed's best validation checkpoint; the saved ensemble is the candidate with the best raw validation
log loss. `seeds.csv` records the selected epoch for each member, which can precede its final attempted epoch.
Training and model memory grow roughly with the number of seeds; preprocessing is shared.

`holdout` and `isotonic` reserve the same whole games before sampling and preprocessing. Both use raw validation
log loss for checkpoint selection, so their underlying networks are identical when all other options match.
Isotonic calibration fits a correction on the ensemble mean using only those calibration games. The Python
`fit(..., sample_weight=...)` API also supports aligned external weights; they are split between fitting and
calibration games, and used by both Adam and isotonic calibration. Internal downsampling leaves calibration
unsampled; it cannot be combined with external weights.

The `report(epoch, log_loss)` hook reports the complete candidate ensemble, including its calibration if enabled.
`--space wide --objective log_loss` enables the tuner's existing median pruning after a warmup. Other tuning
objectives use their ordinary final scores without log-loss pruning. The history distinguishes the actual
`log_loss_valid` from raw `log_loss_selection`. Pruned trials may stop before their final selected checkpoint,
as in the other iterative learners; keep search budgets and pruning rules comparable between experiments.

## Streaming, weighting and tuning

`mode=auto` preserves legacy fitting unless an internal fitting cap or downsampling is requested. Choose
`mode=stream` explicitly to use more uncapped data in blocks. In streaming mode preprocessing is fitted on an
approximate `prep_moves` subset of original fitting games; neither calibration nor validation games are used.
Each epoch shuffles fitting row positions and transforms one block at a time. The source dataframes, row
permutations, per-seed validation probabilities, models and optimizer states still need memory. This is
bounded feature-matrix processing, not streaming Parquet directly from disk.

`batch_rows` must be at least `batch_size`; the last block/minibatch can be smaller. Tuning excludes minibatch
sizes larger than a fixed streaming block. Inverse-selection weights approximate the original training
objective; they do not reconstruct discarded examples. Adam normalizes its minibatch loss by the batch's weight
sum, so finite weighted batches are not mathematically identical to a full-data fit. The weights also affect
the strength of L2 regularization relative to the loss. Re-tune alpha/batch size when comparing sampling methods.
No additional class balancing is applied automatically.

Fixed variants use `--fit-options` and their own run names. The paper and grid spaces include batch size. Wide
search adds scaling; it adds `lr_factor` only when the fixed schedule is plateau. Fixed values are excluded from
the search. Keep scaling fixed when tuning another change in isolation. Seeds are explicit fixed settings,
not a parameter selected from the best random outcome.

```bash
uv run python -m src.04_data_mining.tune --method neural_network --features engine --space wide --trials 30 --name engine_quantile_tuned --fit-options '{"transform":"quantile"}'
uv run python -m src.04_data_mining.tune --method neural_network --features engine --space wide --trials 30 --name engine_plateau_tuned --fit-options '{"transform":"standard","lr_schedule":"plateau"}'
```

The usual tuner refit cap still applies unless `fit_moves` or `downsample_moves` is explicitly set. With one of
those options, the method receives all original fitting rows and applies its own cap after the calibration
split. Tuning trials still use the global `--tune-moves` subset; increase it (or use 0 for all rows) to evaluate
a larger data budget. Ensure a downsampling budget is feasible for the blunder count of the final refit too.

Runs save the usual model, settings and predictions, plus:

- `history.csv`: ensemble validation losses, selection losses and active seeds per epoch.
- `seed_history.csv`: each seed's fit/validation loss, rate used, rate for the next epoch and stopping status.
- `seeds.csv`: selected checkpoints, total attempted epochs and rate reductions.
- `run.json`: actual fitting/preprocessing/calibration row counts, effective fitting weight and variant settings.

Old saved MLP pipelines remain readable through `Fitted`. The implementation requires no dependency changes.
Real-data comparisons, resource measurements and a decision about any later PyTorch implementation remain open.
