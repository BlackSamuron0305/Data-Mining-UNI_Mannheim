# Data-Mining-UNI_Mannheim

IE500 Data Mining, University of Mannheim. Team 5: Predicting Blunders in Online Chess.

## Layout

- `IE500_DM_StudentProject.pdf`: the course's project description
- `submission/`: proposal, final paper and presentation (LaTeX), and a small sample of the data (`data_sample/`)
- `src/`: the code in the five steps of the data mining process (Fayyad et al., 1996); `src/settings.py` holds the fixed settings of the method, and `src/pipeline.py` runs steps 1 to 3
  - `src/01_selection/`: getting the data and choosing the games, one folder per part (its `README.md`)
    - `raw/`: `download.py` and `storage.py`, the raw month from Lichess (or our copy on our server, `pull_raw_data.py`)
    - `month/`: `cleanup.py` (with `filters.py`), one pass over the month that drops unwanted games, counts moves and blunders per bucket and keeps a pool of games; `rates.py` (with `intervals.py` and `rates_plots.ipynb`), the blunder probability per bucket of the month
    - `sampling/`: `select.py --run stratified|stratified_balanced`, the two selections we use: the draw and the split in `draw.py`, the balancing in `swap.py`, the files in `write.py` (the dropped random selection is in `src/07_abandoned/dropped_approaches/`)
    - `comparison/`: `compare.py` (with `compare_report.ipynb`), the three selections against the month, incl. the weights; `months.py`, September against August, the only use of August: the blunder probability changes from month to month (a monthly bias); `balancing_figure.py`, a figure of what balancing changes
  - `src/02_preprocessing/`: the selected games turned into one table per selection with one row per move, one folder per part (its `README.md`)
    - `moves/`: `extract.py` (one row per move), `leakage_check.py`, `preprocess.py` (false predictors out, Stockfish columns in)
    - `engine/`: `stockfish.py`, Stockfish on the position before every move
    - `reduction/`: `inspection.py`, `reduce.py` and `report.ipynb`, which columns we keep
  - `src/03_transformation/`: `transform.py` writes the tables the models read (fixed categories, 0/1, the held-out games); `encoding.py` holds what each model learns from the training games: gaps filled, numbers scaled, categories as 0/1 columns or as numbers for the trees (its `README.md`)
  - `src/04_data_mining/`: one folder per training method (`<method>/train.py`, also `ensemble/train.py`, the stacked ensemble); `baselines/`: the baseline, the bucket rate (`bucket_rate.py`), and the five simple rules (`rules.py`); `tuning/`: the search of the settings (`tune.py`) and its figures (`plots.py`); `analysis/`: ablation, learning curves, the test of every change (`decide.py`) and the importance of the features; `common.py` holds what they share
  - `src/05_evaluation/`: scores every training run on the same moves (`validate.py`; the other files are its parts)
  - `src/06_runs/`: `run_models.sh` and `run_improvements.sh`, every run of steps 4 and 5 for both selections
  - `src/07_abandoned/dropped_approaches/`: what we tried and did not keep, laid out like `src/` (random selection, PCA, the model changes that did not hold), with one line each on why (its `README.md`)
  - `src/common/`: code used by several steps
    - `pgn.py`: reads a Lichess game (moves, clocks, evaluations, blunder marks); steps 1 and 2
    - `server.py`: lists, downloads and uploads our prepared data on the team's server; steps 1 and 2, and on its own
    - `buckets.py`: the groups of games and buckets of moves; steps 1 to 5
    - `metrics.py`: the scores of the predictions; steps 4 and 5
    - `plot_style.py`: colours and sizes of the figures outside step 5 (notebooks, `balancing_figure.py`, `decide.py`, learning curves, tuning plots)
- `data/`: everything the code builds, one folder per step like `src/` (`01_selection` to `05_evaluation`), not tracked by git (see `data/README.md`)
- `experiments/stockfish_leakage/`: tests whether Stockfish's or Lichess's evaluations give away the move or the label (its `README.md`)
- `tests/`: tests of the code on small made-up games, no data needed: `uv run pytest` (about 30 seconds)

## Setup

We use [uv](https://docs.astral.sh/uv/) as the package manager, not pip. In the repository run

    uv sync

once. It installs Python 3.14 and the exact package versions of `uv.lock` into `.venv`. Run every script with `uv run`. Add a package with `uv add <name>`. `pyproject.toml`, `uv.lock` and `.python-version` are tracked by git; `.venv` is not.

Copy `.env.example` to `.env`. It holds only the keys of our server (needed to download from it) and, if you have them, the paths of the raw month and of Stockfish on your computer. There is nothing to choose: the settings of the method (selection, features, engine, transformation, tuning, evaluation) are fixed in `src/settings.py`, and every step works one way.

## Getting the data and the results

Two scripts download what we computed from our server (they need the keys in `.env`):

    uv run python pull_data_result.py   # steps 1 to 5 as we computed them, about 22 GB: the selected games, the move tables, the tables for the models, every training run and the evaluation
    uv run python pull_raw_data.py      # the raw months, September and August 2026, about 59 GB

To compute everything yourself instead:

    uv run python -m src.pipeline --dry-run   # what would be computed
    uv run python -m src.pipeline             # steps 1 to 3 into data/
    bash src/06_runs/run_models.sh            # steps 4 and 5: baselines, tuned runs, readable tree, ablation, validation and importance, both selections
    bash src/06_runs/run_improvements.sh      # the wider searches, the variants and the stack of Chapter 6 of the paper, both selections

The pipeline downloads a raw month from Lichess if it is not in `data/00_raw/` (September and August, about 30 GB each, checked against Lichess's sha256) and takes the Stockfish columns from our server: Stockfish on the selected games takes about 250 core-hours. To compute them anyway, run `src/02_preprocessing/engine/stockfish.py` before step 2, once for each run (`src/02_preprocessing/README.md`); the pipeline then uses them. Every step uses all cores of the computer. After `pull_data_result.py` the pipeline is not needed.

One step alone: `uv run python -m src.01_selection` or `uv run python -m src.02_preprocessing` (also with `--dry-run`) runs every part of that step in order; the earlier steps must be on this computer.

A step is skipped if its result is there and newer than everything it reads, so a stopped run continues and a change (e.g. of the filters in `src/settings.py`) recomputes only what depends on it; the cleanup also checks that it was made with the current filters. On a 16-core desktop the cleanup of the month takes about 20 minutes and the selections about a minute each; the extraction of the moves takes a few minutes per run.

Every script also runs on its own (the sections below). What it needs and does not find, it stops and names the step to run first; only the Stockfish columns it downloads. Downloads are checked against their sha256 and go to the same folders as the computed files, so the later steps cannot tell the difference.

The server holds the two raw months and a copy of `data/01_selection/` to `data/05_evaluation/` without the `work/` folders and the logs. `uv run python -m src.common.server list` shows what is there; `download <step or folder>` fetches one part, e.g. `download 02_preprocessing/stockfish`; `upload <step or folder>` puts a part computed on this computer there and needs a key that may write.

## Data selection

All of step 1 at once: `uv run python -m src.01_selection`. The parts on their own, in order:

    uv run python -m src.01_selection.raw.download 2026-09                          # the raw file of September 2026 into data/00_raw/september/ (about 30 GB, checked against Lichess's sha256)
    uv run python -m src.01_selection.raw.download 2026-08                          # the same for August 2026
    IE500_MONTH=2026-08 uv run python -m src.01_selection.month.cleanup --no-pool   # August: counts only, for its blunder rates (another month never writes the pool)
    IE500_MONTH=2026-08 uv run python -m src.01_selection.month.rates
    uv run python -m src.01_selection.month.cleanup                                 # one pass over the month into data/01_selection/september/ (about 20 minutes)
    uv run python -m src.01_selection.month.rates                                   # blunder probability per bucket into data/01_selection/september/; figures: month/rates_plots.ipynb
    uv run python -m src.01_selection.comparison.months                             # after the rates of both months: September against August
    uv run python -m src.07_abandoned.dropped_approaches.01_selection.random_sampling.select_random   # 350,000 games at random into data/01_selection/random/ (dropped; only the yardstick of the comparison)
    uv run python -m src.01_selection.sampling.select --run stratified              # stratified by speed x Elo, test games balanced, into data/01_selection/stratified/
    uv run python -m src.01_selection.sampling.select --run stratified_balanced     # the same, training games balanced too, into data/01_selection/stratified_balanced/
    uv run python -m src.01_selection.comparison.compare                            # the three against the month into data/01_selection/comparison/; figures: comparison/compare_report.ipynb
    uv run python -m src.01_selection.comparison.balancing_figure                   # after compare: what balancing changes, into data/01_selection/comparison/figures/

Every selection writes its games (PGN and `games.csv` with each game's chance to be picked and its weight), tables and a `summary.md`. The later steps use the selection named by `IE500_SELECTION` (default `stratified_balanced`, the run of the paper).

## Preprocessing

All of step 2 at once, for both runs: `uv run python -m src.02_preprocessing`. The parts on their own, in order, for the selection named by `IE500_SELECTION`; the balanced run takes the stratified run's leakage check, inspection and column decisions, so run them with `IE500_SELECTION=stratified` first:

    uv run python -m src.02_preprocessing.moves.extract          # one row per move with every column, incl. the false predictors, into data/02_preprocessing/work/<selection>/
    uv run python -m src.02_preprocessing.moves.leakage_check    # the kept columns are known before the move; the false predictors are not
    uv run python -m src.02_preprocessing.moves.preprocess       # removes the 13 false predictors, adds the Stockfish columns (sf_*)
    uv run python -m src.02_preprocessing.reduction.inspection   # missing values, near-constant columns, correlations (training games only)
    uv run python -m src.02_preprocessing.reduction.reduce       # removes the columns we do not need, by fixed rules; see reduction/report.ipynb

Results: `data/02_preprocessing/<selection>/train.parquet` and `test.parquet`, one table with the Stockfish columns (`sf_*`); a model without Stockfish leaves them out. The reduction follows fixed rules on the inspection of 70,000 training games, the held-out ones of step 3 included (`src/02_preprocessing/reduction/reduce.py`, settings `reduction` in `src/settings.py`): *domain*: a column that follows from others or that a kept column covers (a written list); *redundant*: of two columns with |Spearman| ≥ 0.9 the one that tells less about blunders (mutual information); *weak*: less than 1% of what the best column tells. A short list of columns stays whatever the numbers say (`KEEP`, with reasons). The rules run first on the columns without Stockfish alone, then on the Stockfish columns, which may only remove Stockfish columns; so the table without its `sf_*` columns is exactly the table without Stockfish. The balanced run takes the stratified run's decisions. Every removed column, its rule and the measured numbers are in `removed.csv`, the kept exceptions in `kept.csv`. With `apply` set to False in `reduction` (`src/settings.py`) every column but the false predictors stays. To run Stockfish yourself instead of downloading it: `src/02_preprocessing/README.md`.

## Transformation

    uv run python -m src.03_transformation.transform                     # the tables the models read, into data/03_transformation/<selection>/

Fixed categories, true/false as 1/0, 32-bit floats and the column `fold` (the held-out training games, `transformation.valid_frac`). What a model learns from the games (gaps filled, scaling, one 0/1 column per category) is fitted inside each training run, on the training games only (`src/03_transformation/README.md`).

Every feature is known before the move is played: the position, the clocks, the ratings, the earlier moves, the hour the game started, lobby/arena/swiss, and the opening letter from ply 12 on (the reduction later removes the hour and the kind of event as weak). Stockfish looks at the moves the player can choose from, never at the move that was played, in two passes: a deep search of the best 5 moves and a quick shallow look at every legal move for the worst 5 and the share of losing moves (about 40 ms per position on one core). A stopped engine run continues where it was.

The leakage check cuts 2,000 training games at a random move, alters that move (in most games it plays another legal move there) and everything Lichess wrote about it and after it, and removes the result; the features up to the cut must stay the same. With `--engine N` it does the same for the Stockfish columns of N games (the paper: `--engine 10`).

## Training

Every method has its own folder in `src/04_data_mining/`; the baselines, which learn nothing and are the yardstick of every method, are together in `src/04_data_mining/baselines/` (`bucket_rate.py` writes runs `bucket_rate/<source>`, `rules.py` writes runs `baseline/<rule>`). Every run writes `data/04_data_mining/<selection>/<method>/<name>/` (predictions of the held-out training games and of the test games, settings, model). Training reads the tables of step 3 (computed by the pipeline or downloaded, see above). Feature sets: `basic` (speed, Elo, clock), `context` (every column of `data/03_transformation/<selection>/` but the Stockfish columns `sf_*`), `engine` (every column). The columns come from the tables, so a column removed in `reduce.py` is gone from training too. `bash src/06_runs/run_models.sh` runs the baselines, the tuned runs, the readable tree, the ablation and a first validation, for both selections; `bash src/06_runs/run_improvements.sh` adds the other runs of the paper and validates as the paper does.

    uv run python -m src.04_data_mining.baselines.bucket_rate --source month      # baseline: the blunder probability of the move's bucket in the month (every game, the test games too)
    uv run python -m src.04_data_mining.baselines.bucket_rate --source train      # the same from the fitting moves of the training games only
    uv run python -m src.04_data_mining.baselines.rules                           # simpler baselines: overall rate, per speed, speed x Elo, win-probability band, after an opponent's mistake
    uv run python -m src.04_data_mining.naive_bayes.train --features context      # lower reference among the learners
    uv run python -m src.04_data_mining.logistic_regression.train --features context
    uv run python -m src.04_data_mining.svm.train --features context              # linear SVM, probabilities by Platt scaling
    uv run python -m src.04_data_mining.decision_tree.train --features context    # symbolic: tunes the depth, writes rules.txt and rules_best_first.txt (as many leaves, best-first) with their scores in readable.csv
    uv run python -m src.04_data_mining.random_forest.train --features context    # --grow: add trees until the held-out loss stops falling; --extra: extremely randomised trees
    uv run python -m src.04_data_mining.gradient_boosting.train --features context
    uv run python -m src.04_data_mining.gradient_boosting.train --features engine
    uv run python -m src.04_data_mining.xgboost.train --features context          # --device cuda for an NVIDIA GPU
    uv run python -m src.04_data_mining.neural_network.train --features context   # early stopping on the held-out games

Hyperparameters are command-line options (`--help` of each method); give every setting its own `--name`, e.g. `--C 0.1 --name context_C0.1`, and choose between them with the validation below. Why each method is there: Chapter 6 of the final paper.

`--max-games N` trains on a random subset of the training games for a quick run. A new method goes into a new folder `src/04_data_mining/<method>/train.py` with a `fit` function (and `DEFAULTS`, `SPACE`, `GRID` for the tuning) and saves its run with `save_run` of `src/04_data_mining/common.py`. A new text column needs its values in `CATEGORIES` of `src/03_transformation/encoding.py`.

The variants of Chapter 6 are options of the same scripts (`--help`): logistic
regression `--variant splines|interactions|combined`; SVM `--kernel rbf`, `--transform`, `--class-weight`, `--average`;
network `--seeds 42,43,44`, `--lr-schedule plateau`, `--calibration isotonic`; SVM, network and forest
`--downsample-moves N` (every blunder and a weighted share of the other moves, `downsample` in
`src/04_data_mining/common.py`).

### Tuning, ablation, importance

    uv run python -m src.04_data_mining.tuning.tune --method xgboost --features context       # Optuna search, then the best settings refitted as xgboost/context_tuned (--device cuda for an NVIDIA GPU)
    uv run python -m src.04_data_mining.tuning.tune --method gradient_boosting --sampler grid  # every combination of the method's GRID instead
    uv run python -m src.04_data_mining.tuning.tune --method random_forest --features engine --space wide --trials 30 --name engine_wide   # also the method's WIDE settings
    uv run python -m src.04_data_mining.tuning.plots --run random_forest/engine_wide   # figures of a search: history, importance of each setting, score against each setting
    uv run python -m src.04_data_mining.analysis.ablation --method xgboost --features context   # every feature group left out, and alone: runs ablation/<method>_<features>_<variant>
    uv run python -m src.04_data_mining.analysis.learning_curves --method xgboost --features engine   # scores at 0.25M to all fitting moves: does more data help? (--plot: all curves in one figure)
    uv run python -m src.04_data_mining.ensemble.train                                       # the best run of XGBoost, gradient boosting, network and forest (held-out log loss) stacked into ensemble/stack
    uv run python -m src.04_data_mining.analysis.decide                                         # every change tested against its reference on the held-out games (decisions.md; a missing run is listed as missing), and methods_ranges.tex for the paper
    uv run python -m src.04_data_mining.analysis.importance                                     # permutation importance by feature group of the best run (after the validation)

The tuner fits every trial on a random subset of the fitting games (`tuning.tune_moves`, about 1 million moves) and scores it on the held-out games (`tuning.objective`, log loss; `--objective pr_auc` also works); every trial goes into `tuning.csv`, and the search itself into `optuna.db` next to it, so a stopped search continues where it was (`--fresh` starts again). `--space wide` also searches the method's `WIDE` settings (logistic regression, SVM, random forest, gradient boosting, network), and searches more thoroughly: the sampler models the settings together, starts from the defaults and the method's `<features>_tuned` settings, and stops a growing forest, or the epochs of the network and the SVM, that fall behind the median of the earlier trials. The best settings are then fitted on all fitting moves, except random forest, neural network and SVM, which get a random subset (`tuning.refit_max_moves` in `src/settings.py`). The ablation and the learning curves take the settings of the tuned run if there is one. The ensemble picks its members among every run of a method folder, so a run in those folders is a candidate; its members were tuned on the same held-out games, so its held-out gain is slightly optimistic. Methods: `naive_bayes`, `logistic_regression`, `decision_tree`, `random_forest`, `gradient_boosting`, `xgboost`, `neural_network`, `svm`.

`bash src/06_runs/run_improvements.sh` runs after `run_models.sh`, for both selections, with the Stockfish columns: the wider searches of gradient boosting and random forest, the variants of logistic regression, SVM, network and forest, learning curves, the stacked ensemble, validation, `decide.py` and the importance; at the end each selection is compared with the other on the shared test games. The changes that were tested and did not help are in `src/07_abandoned/dropped_approaches/`, with their results.

## Validation

    uv run python -m src.05_evaluation.validate                             # scores every run in data/04_data_mining/<selection>/ on the same moves, into data/05_evaluation/<selection>/
    uv run python -m src.05_evaluation.validate --best gradient_boosting/context --bootstrap 200   # another run for the error analysis, fewer resamples
    uv run python -m src.05_evaluation.validate --reference xgboost/engine_tuned   # every other run compared in pairs with this one (default: the best run); the paper uses this one

Choose between runs on the held-out training games (valid), report the test games. Runs are compared on the moves that all of them predicted, against the baseline `bucket_rate/month`. Besides the probability scores (log loss, Brier, ROC-AUC, PR-AUC, calibration) every run gets a cut-off for flagging a move, chosen on its own held-out games and only then used on the test games, with precision, recall, F1, MCC and balanced accuracy there, and the blunders among the 5% riskiest moves. The test scores come with 95% intervals that resample whole games. Every run sees the same resamples, so `differences.csv` also compares every run with a reference run in pairs (run minus reference, with its 95% interval and the share of resamples in which the run is better), on the held-out training games and on the test games. A paired interval is much narrower than two intervals side by side: decide whether a change helped by the held-out games, and report the test games. `figures/paired_differences` draws these intervals for every learner (the baselines are left out: too far behind to share a scale). `figures/` draws the baseline and the best run of the six best methods (ablation runs are scored, and fill `tab_ablation.tex`, but are never drawn) (ROC, precision-recall, calibration, gains and lift, scores by speed, Elo, move number, time left and position); `errors/` shows where the best run misses blunders and raises false alarms. Settings: `evaluation` in `src/settings.py`; start with `summary.md`.

## The two runs

Does balancing the training games help the models (goal 4 of the paper)? Both selections draw the same 350,000 games stratified and split them 80/20 in every group; the test part is then balanced to the month's blunder rate in every bucket, the same test games in both runs. The balanced run (`stratified_balanced`, the run of the paper and the default) also balances its training part; the stratified run (`stratified`) keeps its training part as drawn. The two parts take their replacement games from separate spare games, so they never share a game. Each run has its own folders in `data/02_preprocessing/` to `data/05_evaluation/`; `src/pipeline.py` makes the tables of both. The stratified run is tuned first; the balanced run takes its settings (`--params-from stratified`) and its column decisions, so only the training games differ (the wider searches of `run_improvements.sh` are searched again on each run, but XGBoost's). The cleanup is shared.

`bash src/06_runs/run_models.sh` does all of this for both selections. By hand, in Git Bash (in PowerShell set `$env:IE500_SELECTION = "stratified"` once instead):

    export IE500_SELECTION=stratified
    uv run python -m src.01_selection.sampling.select --run stratified
    uv run python -m src.02_preprocessing.moves.extract
    uv run python -m src.02_preprocessing.moves.preprocess
    uv run python -m src.02_preprocessing.reduction.inspection
    uv run python -m src.02_preprocessing.reduction.reduce
    uv run python -m src.03_transformation.transform
    uv run python -m src.04_data_mining.tuning.tune --method gradient_boosting --features context   # and every other run
    unset IE500_SELECTION

Then the comparison, with the balanced run as the main one:

    uv run python -m src.05_evaluation.validate --with stratified --reference xgboost/engine_tuned   # into data/05_evaluation/stratified_balanced/with_stratified/

The models of the stratified run appear as `stratified:<method>/<name>` next to those of the balanced run, scored on the shared test games only (the held-out games differ between the two); the best run, the reference and the drawn runs are chosen among the main selection's runs only. The validation stops if the test games of the two selections differ.

## Stockfish on several computers

Stockfish on the selected games takes about 250 core-hours. `IE500_SHARD` splits the engine run into batches for several computers (`src/02_preprocessing/README.md`). The balanced run shares 93% of its training games with the stratified run, so its engine run analyses only the about 18,000 games the stratified run does not have.
