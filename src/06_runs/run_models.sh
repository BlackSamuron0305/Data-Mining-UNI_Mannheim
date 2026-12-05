#!/bin/bash
# Steps 4 and 5 for both selections: the paper's training runs, the readable tree, the ablation, the validation and
# the importance. They read the tables of step 3: run uv run python -m src.pipeline first (or pull_data_result.py).
# The stratified run searches the settings of every method; the balanced run (stratified_balanced) fits the same
# settings on its own training games. A step whose result is already there is skipped.
# Logs: data/04_data_mining/<selection>/logs/<step>.log
#
#   bash src/06_runs/run_models.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-"uv run python"}
METHODS="naive_bayes logistic_regression svm decision_tree random_forest gradient_boosting xgboost neural_network"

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

models() {
  local runs="data/04_data_mining/$IE500_SELECTION"
  step bucket_rate_month bucket_rate/month/run.json $PY -m src.04_data_mining.baselines.bucket_rate --source month
  step bucket_rate_train bucket_rate/train/run.json $PY -m src.04_data_mining.baselines.bucket_rate --source train
  step baselines baseline/.done sh -c "$PY -m src.04_data_mining.baselines.rules && touch $runs/baseline/.done"
  for f in context engine; do
    cv=""
    if [ "$f" = engine ]; then
      cv="--cv 0"
    fi
    for m in $METHODS; do
      step "tune_${m}_$f" "$m/${f}_tuned/run.json" \
        $PY -m src.04_data_mining.tuning.tune --method "$m" --features "$f" $cv "$@"
    done
  done
  step tree_rules decision_tree/engine_depth4/run.json \
    $PY -m src.04_data_mining.decision_tree.train --features engine --depths 4 --name engine_depth4
  for f in context engine; do
    step "ablation_xgboost_$f" "ablation/.done_xgboost_$f" sh -c "$PY -m src.04_data_mining.analysis.ablation \
      --method xgboost --features $f && mkdir -p $runs/ablation && touch $runs/ablation/.done_xgboost_$f"
  done
}

# the stratified run searches the settings, the balanced run takes them
export IE500_SELECTION=stratified
models
export IE500_SELECTION=stratified_balanced
models --params-from stratified --cv 0

# the validation and the importance of each run, then each run against the other on the shared test games
for s in stratified stratified_balanced; do
  export IE500_SELECTION=$s
  step validate "" $PY -m src.05_evaluation.validate
  step importance "" $PY -m src.04_data_mining.analysis.importance
done
export IE500_SELECTION=stratified
step validate_with_balanced "" $PY -m src.05_evaluation.validate --with stratified_balanced
export IE500_SELECTION=stratified_balanced
step validate_with_stratified "" $PY -m src.05_evaluation.validate --with stratified
echo "$(date '+%F %T') all done"
