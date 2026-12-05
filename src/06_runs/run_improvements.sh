#!/bin/bash
# The wider searches, variants and stack of the paper's Chapter 6, for both selections, after run_models.sh: the wider searches of gradient boosting and
# random forest, the variants of logistic regression, SVM, network and forest, the readable tree, the learning
# curves, the stacked ensemble, the validation against xgboost/engine_tuned with the figures of the searches, and the
# test of every change (decide.py). At the end each selection is compared with the other on the shared test games.
# The changes that were dropped are in src/07_abandoned/dropped_approaches/. A step whose result is already there is
# skipped, so a stopped batch continues where it was. Logs: data/04_data_mining/<selection>/logs/
#
#   bash src/06_runs/run_improvements.sh
#
# Only to check that the batch runs, on a computer without real runs (delete data/04_data_mining and
# data/05_evaluation afterwards): the whole batch on 3,000 games with 3 trials per search
#
#   SMOKE=1 bash src/06_runs/run_improvements.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-"uv run python"}
F=engine
METHODS="naive_bayes logistic_regression svm decision_tree random_forest gradient_boosting xgboost neural_network"

T_GB=40
T_FOREST=30
T_VAR=20
# moves of a downsampled fit: every blunder and a weighted share of the rest
DOWN=5000000
SIZES="--sizes 0.25 0.5 1 2 5"
SMALL=""
BOOT=""
if [ "${SMOKE:-0}" = 1 ]; then
  SMALL="--max-games 3000"
  T_GB=3
  T_FOREST=3
  T_VAR=3
  DOWN=20000
  SIZES="--sizes 0.02 0.05 all"
  BOOT="--bootstrap 30"
  echo "SMOKE: 3,000 games, 3 trials per search"
fi

step() {
  local name=$1
  local done=$2
  shift 2
  local runs="data/04_data_mining/$IE500_SELECTION"
  if [ -n "$done" ] && [ -e "$runs/$done" ]; then
    echo "$(date '+%F %T') skip $name ($IE500_SELECTION)"
    return
  fi
  mkdir -p "$runs/logs"
  echo "$(date '+%F %T') start $name ($IE500_SELECTION)"
  if ! "$@" > "$runs/logs/$name.log" 2>&1; then
    echo "$(date '+%F %T') FAILED $name ($IE500_SELECTION), see $runs/logs/$name.log"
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
    $PY -m src.04_data_mining.tuning.tune --method "$method" --features "$F" --cv 0 --name "$name" $n $SMALL "$@"
}

# a variant that fails is logged and skipped; decide.py then lists it as missing
optional() {
  ( step "$@" ) || echo "$(date '+%F %T') continuing without $1"
}

variant() {
  # variant <method> <name> <trials> <fixed settings as JSON>: a search with the variant fixed
  optional "tune_${1}_$2" "$1/$2/run.json" \
    $PY -m src.04_data_mining.tuning.tune --method "$1" --features "$F" --cv 0 --name "$2" --trials "$3" \
    --space wide --fit-options "$4" $SMALL
}

refit() {
  # refit <run to copy the settings of> <name> <changed settings as JSON>: no search
  local method=${1%%/*}
  optional "refit_${method}_$2" "$method/$2/run.json" \
    $PY -m src.04_data_mining.tuning.tune --method "$method" --features "$F" --name "$2" --params-from "$1" \
    --fit-options "$3" $SMALL
}

study() {
  local runs="data/04_data_mining/$IE500_SELECTION"
  # the balanced run takes the stratified run's settings for its reference runs
  local reference=""
  if [ "$IE500_SELECTION" = stratified_balanced ]; then
    reference="--params-from stratified"
  fi

  # 1. baselines and the reference run of every method (made by run_models.sh, skipped if there)
  step bucket_rate_month bucket_rate/month/run.json $PY -m src.04_data_mining.baselines.bucket_rate --source month
  step baselines baseline/.done sh -c "$PY -m src.04_data_mining.baselines.rules $SMALL && touch $runs/baseline/.done"
  for m in $METHODS; do
    if [ -n "$SMALL" ]; then
      tune "$m" "${F}_tuned" 3 $reference
    else
      tune "$m" "${F}_tuned" "" $reference
    fi
  done
  step tree_rules "decision_tree/${F}_rules/run.json" \
    $PY -m src.04_data_mining.decision_tree.train --features "$F" --depths 4 --name "${F}_rules" $SMALL

  # 2. the wider search of gradient boosting and random forest
  tune gradient_boosting "${F}_wide" "$T_GB" --space wide
  tune random_forest "${F}_wide" "$T_FOREST" --space wide

  # 3. the variants of logistic regression, SVM, network and forest, cheap ones first
  refit "svm/${F}_tuned" "${F}_downsampled" "{\"downsample_moves\": $DOWN}"
  refit "neural_network/${F}_tuned" "${F}_calibrated" '{"calibration": "isotonic"}'
  refit "neural_network/${F}_tuned" "${F}_downsampled" "{\"downsample_moves\": $DOWN}"
  refit "neural_network/${F}_tuned" "${F}_seeds" '{"seeds": "42,43,44,45,46"}'
  refit "random_forest/${F}_wide" "${F}_wide_downsampled" "{\"downsample_moves\": $DOWN}"
  variant logistic_regression "${F}_interactions" "$T_VAR" '{"variant": "interactions"}'
  variant svm "${F}_linear_wide" "$T_VAR" '{"kernel": "linear"}'
  variant logistic_regression "${F}_splines" "$T_VAR" '{"variant": "splines"}'
  variant logistic_regression "${F}_combined" "$T_VAR" '{"variant": "combined"}'
  variant neural_network "${F}_plateau" "$T_VAR" '{"lr_schedule": "plateau"}'
  variant svm "${F}_rbf" "$T_VAR" '{"kernel": "rbf", "transform": "standard", "class_weight": "auto", "average": false}'

  # 4. learning curves of every method, then one figure of all of them
  for m in $METHODS; do
    step "curve_$m" "learning_curves/${m}_${F}.csv" \
      $PY -m src.04_data_mining.analysis.learning_curves --method "$m" --features "$F" $SIZES $SMALL
  done
  step curves_figure "" $PY -m src.04_data_mining.analysis.learning_curves --plot

  # 5. the stacked ensemble of the best run of XGBoost, gradient boosting, network and forest
  step ensemble_stack ensemble/stack/run.json $PY -m src.04_data_mining.ensemble.train

  # 6. validation against the reference, figures of the searches, the test of every change, importance
  step validate "" $PY -m src.05_evaluation.validate --reference "xgboost/${F}_tuned" $BOOT
  local plots=""
  for d in "$runs"/*/*/tuning.csv; do
    [ -e "$d" ] || continue
    plots="$plots --run $(basename "$(dirname "$(dirname "$d")")")/$(basename "$(dirname "$d")")"
  done
  if [ -n "$plots" ]; then
    step tuning_plots "" $PY -m src.04_data_mining.tuning.plots $plots
  fi
  step decide "" $PY -m src.04_data_mining.analysis.decide --features "$F" $BOOT
  step importance "" $PY -m src.04_data_mining.analysis.importance
}

export IE500_SELECTION=stratified
study
export IE500_SELECTION=stratified_balanced
study

# each selection against the other on the shared test games
export IE500_SELECTION=stratified
step validate_with_balanced "" $PY -m src.05_evaluation.validate --with stratified_balanced \
  --reference "xgboost/${F}_tuned" $BOOT
export IE500_SELECTION=stratified_balanced
step validate_with_stratified "" $PY -m src.05_evaluation.validate --with stratified \
  --reference "xgboost/${F}_tuned" $BOOT
echo "$(date '+%F %T') all done: data/05_evaluation/<selection>/summary.md and decisions.md"
