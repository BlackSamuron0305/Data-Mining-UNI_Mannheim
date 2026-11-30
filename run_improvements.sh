#!/bin/bash
# The runs of the Model Improvement Study, after run_models.sh's paper runs: the paper's search for every method
# (<method>/<features>_tuned), the two changes that held (the wider search of gradient boosting and random forest,
# <method>/<features>_wide), the readable trees, the learning curves, the stacked ensemble, the validation against
# xgboost/<features>_tuned with its figures, and the test of every change (decide.py). The changes that failed are
# recorded in the change log. A step whose result is already there is skipped, so a stopped batch continues where it
# was. Logs: data/04_data_mining/<selection>/logs/<step>.log
#
#   bash run_improvements.sh
#   DEVICE=cuda bash run_improvements.sh                  # XGBoost on an NVIDIA GPU
#   SMOKE=1 bash run_improvements.sh                      # the whole batch on 3,000 games with 3 trials, to check it
#
# Settings (environment variables, all optional):
#   PY                  python command (default: uv run python)
#   FEATURES            feature set of the runs (default: engine)
#   DEVICE              cpu or cuda, for XGBoost (default: cpu)
#   TRIALS_GB, TRIALS_FOREST   trials of the wider searches (default 40, 30)
#   CURVE_SIZES         millions of moves of the learning curves (default: 0.25 0.5 1 2 5 all); leave out "all" on
#                       a machine with less than about 64 GB of memory, as forest and network then fit all moves
#   SMOKE               1: a quick check on a small slice; only on a machine without real runs, delete
#                       data/04_data_mining/<selection> and data/05_evaluation/<selection> afterwards
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-"uv run python"}
F=${FEATURES:-engine}
DEVICE=${DEVICE:-}
export IE500_SELECTION=${IE500_SELECTION:-stratified}
RUNS="data/04_data_mining/$IE500_SELECTION"
METHODS="naive_bayes logistic_regression svm decision_tree random_forest gradient_boosting xgboost neural_network"

T_GB=${TRIALS_GB:-40}; T_FOREST=${TRIALS_FOREST:-30}
SMALL=""
SIZES=""
if [ -n "${CURVE_SIZES:-}" ]; then
  SIZES="--sizes $CURVE_SIZES"
fi
BOOT=""
if [ "${SMOKE:-0}" = 1 ]; then
  SMALL="--max-games 3000"
  T_GB=3; T_FOREST=3
  SIZES="--sizes 0.02 0.05 all"
  BOOT="--bootstrap 30"
  echo "SMOKE: 3,000 games, 3 trials per search"
fi
GPU=""
if [ -n "$DEVICE" ]; then
  GPU="--device $DEVICE"
fi

step() {
  local name=$1
  local done=$2
  shift 2
  if [ -n "$done" ] && [ -e "$RUNS/$done" ]; then
    echo "$(date '+%F %T') skip $name"
    return
  fi
  mkdir -p "$RUNS/logs"
  echo "$(date '+%F %T') start $name"
  if ! "$@" > "$RUNS/logs/$name.log" 2>&1; then
    echo "$(date '+%F %T') FAILED $name, see $RUNS/logs/$name.log"
    exit 1
  fi
}

tune() {
  # tune <method> <name> <trials or ""> [more options]
  local method=$1
  local name=$2
  local trials=$3
  shift 3
  local n=""
  if [ -n "$trials" ]; then
    n="--trials $trials"
  fi
  step "tune_${method}_$name" "$method/$name/run.json" \
    $PY -m src.04_data_mining.tune --method "$method" --features "$F" --cv 0 --name "$name" $n $SMALL "$@"
}

# 1. baselines and the paper's search for every method, run on this machine
step bucket_rate_month bucket_rate/month/run.json $PY -m src.04_data_mining.baselines.bucket_rate --source month
step baselines baseline/.done sh -c "$PY -m src.04_data_mining.baselines.rules $SMALL && touch $RUNS/baseline/.done"
for m in $METHODS; do
  ref_trials=""
  if [ -n "$SMALL" ]; then
    ref_trials=3
  fi
  if [ "$m" = xgboost ]; then
    tune "$m" "${F}_tuned" "$ref_trials" $GPU
  else
    tune "$m" "${F}_tuned" "$ref_trials"
  fi
done
step tree_rules "decision_tree/${F}_rules/run.json" \
  $PY -m src.04_data_mining.decision_tree.train --features "$F" --depths 4 --name "${F}_rules" $SMALL

# 2. the wider search of gradient boosting and random forest
tune gradient_boosting "${F}_wide" "$T_GB" --space wide
tune random_forest "${F}_wide" "$T_FOREST" --space wide

# 3. Person B's (Jonas's) variants: one tune line per variant, named and compared the same way, e.g.
#   tune logistic_regression "${F}_splines" "$T_LR" --space wide
# (B sends A the lines; A owns this script.)

# 4. learning curves of every method, then one figure of all of them
for m in $METHODS; do
  if [ "$m" = xgboost ]; then
    step "curve_$m" "learning_curves/${m}_${F}.csv" \
      $PY -m src.04_data_mining.learning_curves --method "$m" --features "$F" $SIZES $SMALL $GPU
  else
    step "curve_$m" "learning_curves/${m}_${F}.csv" \
      $PY -m src.04_data_mining.learning_curves --method "$m" --features "$F" $SIZES $SMALL
  fi
done
step curves_figure "" $PY -m src.04_data_mining.learning_curves --plot

# 5. the stacked ensemble of the best run of XGBoost, gradient boosting, network and forest
step ensemble_stack ensemble/stack/run.json $PY -m src.04_data_mining.ensemble

# 6. validation against the reference, figures of the searches, and the test of every change
step validate "" $PY -m src.05_evaluation.validate --reference "xgboost/${F}_tuned" $BOOT
plots=""
for d in "$RUNS"/*/*/tuning.csv; do
  [ -e "$d" ] || continue
  run=$(basename "$(dirname "$(dirname "$d")")")/$(basename "$(dirname "$d")")
  plots="$plots --run $run"
done
if [ -n "$plots" ]; then
  step tuning_plots "" $PY -m src.04_data_mining.tuning_plots $plots
fi
step decide "" $PY -m src.04_data_mining.decide --features "$F" $BOOT
echo "$(date '+%F %T') all done: data/05_evaluation/$IE500_SELECTION/summary.md and decisions.md"
