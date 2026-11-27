"""XGBoost: gradient-boosted trees, stopped early on the held-out games (--device cuda for an NVIDIA GPU).

Usage:  uv run python -m src.04_data_mining.xgboost.train [--features basic|context|engine] [--learning-rate 0.1]
            [--max-depth 6] [--min-child-weight 10] [--reg-lambda 1.0] [--subsample 0.8] [--colsample-bytree 0.8]
            [--max-rounds 3000] [--gamma 0] [--max-delta-step 0] [--reg-alpha 0] [--grow-policy depthwise|lossguide]
            [--max-leaves N] [--monotone] [--device cpu|cuda] [--max-games N] [--name NAME]
"""
import argparse

import pandas as pd

from src.config import SEED, WORKERS
from ..common import FEATURE_SETS, Fitted, features, fit_and_save, target
from ..monotone import constraints as monotone_constraints

METHOD = "xgboost"
DEFAULTS = {"learning_rate": 0.1, "max_depth": 6, "min_child_weight": 10.0, "reg_lambda": 1.0, "subsample": 0.8,
            "colsample_bytree": 0.8, "max_rounds": 3000, "gamma": 0.0, "max_delta_step": 0.0, "reg_alpha": 0.0,
            "grow_policy": "depthwise", "max_leaves": 0}
SPACE = {"learning_rate": ("float", 0.02, 0.3, True), "max_depth": ("int", 3, 10, False),
         "min_child_weight": ("float", 1.0, 1000.0, True), "reg_lambda": ("float", 1e-3, 30.0, True),
         "subsample": ("float", 0.5, 1.0, False), "colsample_bytree": ("float", 0.4, 1.0, False)}
# searched as well with tune.py --space wide: gamma, the lecture's penalty per leaf; a cap on each leaf's step, which
# keeps rare blunders from pushing a leaf too far; an L1 penalty on the leaf values; and growing the leaf with the
# largest gain first (lossguide, up to max_leaves) instead of level by level
WIDE = {"gamma": ("float", 1e-3, 10.0, True), "max_delta_step": ("float", 0.5, 10.0, True),
        "reg_alpha": ("float", 1e-3, 10.0, True), "grow_policy": ("cat", ["depthwise", "lossguide"]),
        "max_leaves": ("int", 15, 255, True)}
GRID = {"learning_rate": [0.05, 0.1], "max_depth": [4, 6, 8], "min_child_weight": [10.0, 100.0]}
COUNTS = ("min_child_weight",)   # settings in moves: tune.py --check-counts scales them to the refit's size
PATIENCE = 50
REPORT_EVERY = 50     # rounds between two reports to the tuner, which may stop a weak trial (tune.py --search improved)
PRUNE_WARMUP = 300    # rounds before the tuner may stop a trial: slow learning rates start behind


def reporter(report):
    """An XGBoost callback that tells the tuner the best held-out log loss so far, every REPORT_EVERY rounds."""
    from xgboost.callback import TrainingCallback

    class Report(TrainingCallback):
        def __init__(self):
            super().__init__()
            self.best = None

        def after_iteration(self, model, epoch, evals_log):
            loss = evals_log["validation_0"]["logloss"][-1]
            if self.best is None or loss < self.best:
                self.best = loss
            if (epoch + 1) % REPORT_EVERY == 0:
                report(epoch + 1, self.best)
            return False

    return Report()


def fit(fit_df, valid_df, cols, learning_rate=0.1, max_depth=6, min_child_weight=10.0, reg_lambda=1.0,
        subsample=0.8, colsample_bytree=0.8, max_rounds=3000, gamma=0.0, max_delta_step=0.0, reg_alpha=0.0,
        grow_policy="depthwise", max_leaves=0, monotone=False, device=None, report=None):
    from xgboost import XGBClassifier

    if not device:
        device = "cpu"
    callbacks = None
    if report is not None:
        callbacks = [reporter(report)]
    if grow_policy == "depthwise":
        max_leaves = 0            # level by level, only the depth limits the tree
    constraints = None
    if monotone:
        # one entry per column, in the columns' order (XGBoost keeps a name-keyed dict only until the fit ends)
        signs = monotone_constraints(cols)
        constraints = tuple(signs.get(c, 0) for c in cols)
    m = XGBClassifier(n_estimators=max_rounds, learning_rate=learning_rate, max_depth=max_depth,
                      min_child_weight=min_child_weight, reg_lambda=reg_lambda, subsample=subsample,
                      colsample_bytree=colsample_bytree, gamma=gamma, max_delta_step=max_delta_step,
                      reg_alpha=reg_alpha, grow_policy=grow_policy, max_leaves=max_leaves,
                      monotone_constraints=constraints, tree_method="hist", max_bin=256, enable_categorical=True,
                      objective="binary:logistic", eval_metric="logloss", early_stopping_rounds=PATIENCE,
                      device=device, n_jobs=WORKERS, random_state=SEED, callbacks=callbacks)
    m.fit(features(fit_df, cols), target(fit_df), eval_set=[(features(valid_df, cols), target(valid_df))],
          verbose=False)
    # predict on the CPU, the moves are in main memory anyway; the callback is only needed while fitting
    m.set_params(device="cpu", callbacks=None)
    return Fitted(m, cols, info={"iterations": int(m.best_iteration) + 1})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", choices=FEATURE_SETS, default="context")
    ap.add_argument("--learning-rate", type=float, default=DEFAULTS["learning_rate"])
    ap.add_argument("--max-depth", type=int, default=DEFAULTS["max_depth"])
    ap.add_argument("--min-child-weight", type=float, default=DEFAULTS["min_child_weight"])
    ap.add_argument("--reg-lambda", type=float, default=DEFAULTS["reg_lambda"], help="L2 penalty of the leaf values")
    ap.add_argument("--subsample", type=float, default=DEFAULTS["subsample"], help="share of the moves per tree")
    ap.add_argument("--colsample-bytree", type=float, default=DEFAULTS["colsample_bytree"],
                    help="share of the features per tree")
    ap.add_argument("--max-rounds", type=int, default=DEFAULTS["max_rounds"])
    ap.add_argument("--gamma", type=float, default=DEFAULTS["gamma"], help="smallest loss gain a split must bring")
    ap.add_argument("--max-delta-step", type=float, default=DEFAULTS["max_delta_step"],
                    help="largest step of a leaf value (0 = no cap)")
    ap.add_argument("--reg-alpha", type=float, default=DEFAULTS["reg_alpha"], help="L1 penalty of the leaf values")
    ap.add_argument("--grow-policy", choices=["depthwise", "lossguide"], default=DEFAULTS["grow_policy"])
    ap.add_argument("--max-leaves", type=int, default=DEFAULTS["max_leaves"], help="leaves per tree (lossguide)")
    ap.add_argument("--monotone", action="store_true", help="the monotone constraints of monotone.py")
    ap.add_argument("--device", default=None, help="cpu (default) or cuda for an NVIDIA GPU")
    ap.add_argument("--max-games", type=int, default=None)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    params = {"learning_rate": args.learning_rate, "max_depth": args.max_depth,
              "min_child_weight": args.min_child_weight, "reg_lambda": args.reg_lambda, "subsample": args.subsample,
              "colsample_bytree": args.colsample_bytree, "max_rounds": args.max_rounds, "gamma": args.gamma,
              "max_delta_step": args.max_delta_step, "reg_alpha": args.reg_alpha, "grow_policy": args.grow_policy,
              "max_leaves": args.max_leaves, "monotone": args.monotone, "device": args.device}
    d, m = fit_and_save(METHOD, fit, args.features, params, args.max_games, args.name)

    gain = m.model.get_booster().get_score(importance_type="total_gain")
    importance = pd.Series(gain, name="total_gain").reindex(m.columns, fill_value=0.0)
    importance.sort_values(ascending=False).to_csv(d / "importance.csv")


if __name__ == "__main__":
    main()
