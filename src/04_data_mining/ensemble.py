"""Ensemble of finished runs (Classification 1: ensembles vote): their blunder probabilities combined on the log-odds
scale, saved as a run of its own that validate.py scores like any other.

Usage:  uv run python -m src.04_data_mining.ensemble [--runs xgboost/engine_tuned neural_network/engine_tuned ...]
            [--how stack|mean] [--name NAME]

Without --runs it takes the best run (lowest held-out log loss) of each of xgboost, gradient_boosting,
neural_network and random_forest that exist. --how mean averages the members' log-odds. --how stack (the default)
weighs them with a logistic regression fitted on the held-out games: the weights for the test games come from all
held-out games, while each held-out game gets weights fitted on the other folds, so that its own score is not
flattered. Only the moves that every member predicted are kept.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.config import KEYS, RUNS_DIR, TARGET
from src.common.buckets import uniform
from src.common.metrics import EPS, move_loss
from .common import save_run

METHOD = "ensemble"
DEFAULT_METHODS = ["xgboost", "gradient_boosting", "neural_network", "random_forest"]
FOLDS = 5


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def best_runs(methods=DEFAULT_METHODS):
    """The run of each method with the lowest log loss on its held-out moves."""
    out = []
    for method in methods:
        best, best_loss = None, None
        for path in sorted((RUNS_DIR / method).glob("*/predictions_valid.parquet")):
            df = pd.read_parquet(path, columns=[TARGET, "p"])
            loss = float(move_loss(df[TARGET], df["p"]).mean())
            if best_loss is None or loss < best_loss:
                best, best_loss = f"{method}/{path.parent.name}", loss
        if best is not None:
            out.append(best)
    return out


def member_table(runs, part):
    """One row per move that every member predicted: keys, blunder and one column of log-odds per member."""
    out = None
    for run in runs:
        df = pd.read_parquet(RUNS_DIR / run / f"predictions_{part}.parquet", columns=KEYS + [TARGET, "p"])
        df[run] = logit(df.pop("p"))
        out = df if out is None else out.merge(df.drop(columns=TARGET), on=KEYS, how="inner")
    return out


def stacker(x, y):
    """A logistic regression on the members' log-odds (barely penalised: a handful of weights, millions of moves)."""
    return LogisticRegression(C=1e4, max_iter=1000).fit(x, y)


def cross_fitted(x, y, games, k=FOLDS):
    """Each move's ensemble probability from a stacker fitted on the other folds of whole games."""
    fold = np.array([int(uniform(g, "ie500-ensemble") * k) for g in games])
    p = np.empty(len(y))
    for i in range(k):
        held = fold == i
        p[held] = stacker(x[~held], y[~held]).predict_proba(x[held])[:, 1]
    return p


def combine(valid, test, runs, how):
    """The ensemble's probabilities on the held-out and the test moves, and its weights."""
    xv, xt = valid[runs].to_numpy(), test[runs].to_numpy()
    if how == "mean":
        weights = {r: 1 / len(runs) for r in runs}
        return 1 / (1 + np.exp(-xv.mean(axis=1))), 1 / (1 + np.exp(-xt.mean(axis=1))), weights, 0.0
    y = valid[TARGET].to_numpy(dtype=int)
    p_valid = cross_fitted(xv, y, valid["game_id"].to_numpy())
    final = stacker(xv, y)
    weights = dict(zip(runs, final.coef_[0].round(4).tolist()))
    return p_valid, final.predict_proba(xt)[:, 1], weights, float(final.intercept_[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", metavar="METHOD/NAME", help="the members (default: the best run of "
                    + ", ".join(DEFAULT_METHODS) + ")")
    ap.add_argument("--how", choices=["stack", "mean"], default="stack")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    t0 = time.time()
    runs = args.runs or best_runs()
    if len(runs) < 2:
        raise SystemExit(f"an ensemble needs at least two runs; found {runs}")
    for r in runs:
        if not (RUNS_DIR / r / "predictions_valid.parquet").exists():
            raise SystemExit(f"{r} is not a run in {RUNS_DIR}")
    valid, test = member_table(runs, "valid"), member_table(runs, "test")
    p_valid, p_test, weights, intercept = combine(valid, test, runs, args.how)

    name = args.name or args.how
    preds = {"valid": valid[KEYS + [TARGET]].assign(p=p_valid), "test": test[KEYS + [TARGET]].assign(p=p_test)}
    settings = {"features": "runs", "how": args.how, "members": runs, "weights": weights, "intercept": intercept,
                "params": {"how": args.how, "members": runs}}
    d = save_run(METHOD, name, settings, preds, t0)
    print(f"{d}: {args.how} of {len(runs)} runs on {len(valid):,} held-out and {len(test):,} test moves; "
          f"weights {json.dumps(weights)}")


if __name__ == "__main__":
    main()
