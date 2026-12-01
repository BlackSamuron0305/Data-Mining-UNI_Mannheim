"""Random forest: many trees, each on a random sample of the moves and of the features, averaged.

Usage:  uv run python -m src.04_data_mining.random_forest.train [--features basic|context|engine] [--n-estimators 200]
            [--min-samples-leaf 200] [--max-features sqrt] [--max-samples 0.2] [--criterion gini|log_loss] [--extra]
            [--grow] [--max-games N] [--name NAME]

--extra draws every split's threshold at random (extremely randomised trees) instead of searching the best one.
--grow adds GROW_STEP trees at a time, up to MAX_TREES, until the held-out log loss stops falling (n_estimators is
then ignored); with tune.py --space wide the tuner may stop a weak forest on the way.

Two variants of a kept run, refitted with its settings (tune.py --params-from random_forest/<run> --fit-options):
fit_moves caps the forest at the same whole games as the run it refits, and calibration "isotonic" then fits the
calibration on fitting games the forest did not see; downsample_moves keeps every blunder and a weighted share of the
other moves instead of a random share of the games.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from src.config import SEED, WORKERS
from src.common.metrics import scores
from ..common import (FEATURE_SETS, Fitted, calibrate, calibration_split, cap_moves, downsample, fit_and_save, target,
                      tree_features)

METHOD = "random_forest"
DEFAULTS = {"n_estimators": 200, "min_samples_leaf": 200, "max_features": "sqrt", "max_samples": 0.2,
            "criterion": "gini", "extra": False, "grow": False}
SPACE = {"min_samples_leaf": ("int", 5, 2000, True), "max_features": ("cat", ["sqrt", "0.3", "0.5"])}
# searched as well with tune.py --space wide: the share of the moves per tree (fixed at 0.2 in the paper), the share
# of the features per split as a number, entropy beside Gini, and extremely randomised trees; wide forests always
# grow until the held-out loss stops falling
WIDE = {"max_samples": ("float", 0.05, 0.5, True), "max_features": ("float", 0.1, 0.8, False),
        "criterion": ("cat", ["gini", "log_loss"]), "extra": ("cat", [False, True]), "grow": ("cat", [True])}
GRID = {"min_samples_leaf": [100, 200, 500], "max_features": ["sqrt", "0.5"]}


def parse_max_features(value):
    if value in ("sqrt", "log2"):
        return value
    return float(value)


GROW_STEP = 50           # trees added at a time with grow=True
MAX_TREES = 1000
WATCH_MOVES = 300_000    # held-out moves (whole games) that decide when a growing forest stops
PRUNE_WARMUP = 100       # trees before the tuner may stop a forest


def grown(m, x, y_fit, x_watch, y_watch, report=None, weights=None):
    """Add trees GROW_STEP at a time until the held-out log loss stops falling; the trees' probabilities are summed
    as they come, so every step predicts with the new trees only."""
    m.set_params(warm_start=True, n_estimators=0)
    total = np.zeros(len(y_watch))
    best = None
    history = []
    while m.n_estimators < MAX_TREES:
        start = m.n_estimators
        m.set_params(n_estimators=start + GROW_STEP)
        m.fit(x, y_fit, sample_weight=weights)
        for tree in m.estimators_[start:]:
            total += tree.predict_proba(x_watch)[:, 1]
        loss = scores(y_watch, total / m.n_estimators)["log_loss"]
        history.append({"trees": m.n_estimators, "log_loss_watch": loss})
        if report is not None:
            report(m.n_estimators, loss)
        if best is not None and loss > best - 1e-6:
            break
        best = loss if best is None else min(best, loss)
    m.set_params(warm_start=False)
    return history


def calibration_games(fit_df, part, share):
    """Calibration moves from the fitting games the forest does not see, about `share` of its own moves; a 20%
    split of its games if it sees them all."""
    unseen = fit_df[~fit_df["game_id"].isin(part["game_id"])]
    if unseen.empty:
        return calibration_split(part, share)
    return part, cap_moves(unseen, int(share * len(part)), "ie500-forest-calibration")


def fit(fit_df, valid_df, cols, n_estimators=200, min_samples_leaf=200, max_features="sqrt", max_samples=0.2,
        criterion="gini", extra=False, grow=False, fit_moves=None, downsample_moves=None, calibration="none",
        calibration_frac=0.2, report=None):
    forest = ExtraTreesClassifier if extra else RandomForestClassifier
    m = forest(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf, criterion=criterion,
               max_features=parse_max_features(max_features), max_samples=max_samples, bootstrap=True,
               n_jobs=WORKERS, random_state=SEED)
    # the same salt as tune.py's refit, so fit_moves picks the same games as the run it refits
    part = cap_moves(fit_df, fit_moves, "ie500-refit")
    if calibration == "isotonic":
        part, cal = calibration_games(fit_df, part, calibration_frac)
    sample, weights = downsample(part, downsample_moves) if downsample_moves else (part, None)
    x, y = tree_features(sample, cols), target(sample)
    history = []
    if grow:
        # only a growing forest reports to the tuner: a fixed one is one step, there is nothing to stop early
        watch = cap_moves(valid_df, WATCH_MOVES, "ie500-forest-watch")
        x_watch = tree_features(watch, cols).to_numpy(dtype=np.float32)
        history = grown(m, x, y, x_watch, target(watch), report, weights)
    else:
        m.fit(x, y, sample_weight=weights)
    fitted = Fitted(m, cols, inputs="tree", info={"trees": len(m.estimators_), "fit_rows": len(sample)},
                    history=history)
    if calibration == "isotonic":
        fitted = calibrate(fitted, part, cal)
    return fitted


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", choices=FEATURE_SETS, default="context")
    ap.add_argument("--n-estimators", type=int, default=DEFAULTS["n_estimators"])
    ap.add_argument("--min-samples-leaf", type=int, default=DEFAULTS["min_samples_leaf"])
    ap.add_argument("--max-features", default=DEFAULTS["max_features"], help="sqrt, log2 or a share such as 0.5")
    ap.add_argument("--max-samples", type=float, default=DEFAULTS["max_samples"], help="share of the moves per tree")
    ap.add_argument("--criterion", choices=["gini", "log_loss"], default=DEFAULTS["criterion"])
    ap.add_argument("--extra", action="store_true", help="extremely randomised trees")
    ap.add_argument("--grow", action="store_true", help="add trees until the held-out log loss stops falling")
    ap.add_argument("--max-games", type=int, default=None)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    params = {"n_estimators": args.n_estimators, "min_samples_leaf": args.min_samples_leaf,
              "max_features": args.max_features, "max_samples": args.max_samples, "criterion": args.criterion,
              "extra": args.extra, "grow": args.grow}
    d, m = fit_and_save(METHOD, fit, args.features, params, args.max_games, args.name)

    importance = pd.Series(m.model.feature_importances_, index=m.columns, name="importance")
    importance.sort_values(ascending=False).to_csv(d / "importance.csv")


if __name__ == "__main__":
    main()
