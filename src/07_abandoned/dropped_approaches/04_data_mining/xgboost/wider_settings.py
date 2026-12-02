"""Dropped: XGBoost's gamma, leaf-step cap, L1, leaf-wise growth. No effect: with lambda tuned, nothing left to curb."""
from src.config import SEED, WORKERS

DEFAULTS = {"learning_rate": 0.1, "max_depth": 6, "min_child_weight": 10.0, "reg_lambda": 1.0, "subsample": 0.8,
            "colsample_bytree": 0.8, "max_rounds": 3000, "gamma": 0.0, "max_delta_step": 0.0, "reg_alpha": 0.0,
            "grow_policy": "depthwise", "max_leaves": 0}
WIDE = {"gamma": ("float", 1e-3, 10.0, True), "max_delta_step": ("float", 0.5, 10.0, True),
        "reg_alpha": ("float", 1e-3, 10.0, True), "grow_policy": ("cat", ["depthwise", "lossguide"]),
        "max_leaves": ("int", 15, 255, True)}
PATIENCE = 50


def model(learning_rate=0.1, max_depth=6, min_child_weight=10.0, reg_lambda=1.0, subsample=0.8,
          colsample_bytree=0.8, max_rounds=3000, gamma=0.0, max_delta_step=0.0, reg_alpha=0.0,
          grow_policy="depthwise", max_leaves=0, device="cpu"):
    """The XGBoost model the wider fit() built; fitted and scored as in xgboost/train.py."""
    from xgboost import XGBClassifier

    if grow_policy == "depthwise":
        max_leaves = 0            # level by level, only the depth limits the tree
    return XGBClassifier(n_estimators=max_rounds, learning_rate=learning_rate, max_depth=max_depth,
                         min_child_weight=min_child_weight, reg_lambda=reg_lambda, subsample=subsample,
                         colsample_bytree=colsample_bytree, gamma=gamma, max_delta_step=max_delta_step,
                         reg_alpha=reg_alpha, grow_policy=grow_policy, max_leaves=max_leaves, tree_method="hist",
                         max_bin=256, enable_categorical=True, objective="binary:logistic", eval_metric="logloss",
                         early_stopping_rounds=PATIENCE, device=device, n_jobs=WORKERS, random_state=SEED)
