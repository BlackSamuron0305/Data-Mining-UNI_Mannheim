"""Support vector machine: hinge loss trained by SGD, linear or on an RBF kernel approximation, Platt-calibrated.

Usage:  uv run python -m src.04_data_mining.svm.train [--features basic|context|engine] [--alpha 1e-5]
            [--kernel linear|rbf] [--gamma 0.1] [--n-components 1000] [--transform standard|minmax|quantile]
            [--class-weight auto|none|balanced|COST] [--average] [--downsample-moves N] [--max-games N] [--name NAME]

20 % of the fitting games are kept aside for the Platt sigmoid that turns margins into probabilities; every epoch the
sigmoid is refitted and the epoch with the lowest held-out log loss is kept. The RBF approximation (random Fourier
features, n_components of them) and the downsampled fit (every blunder, a weighted share of the rest) are trained
in batches of batch_rows moves, so the expanded table never sits in memory whole.
"""
import argparse
import copy
import importlib

import numpy as np
import pandas as pd
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import Pipeline

from src.config import SEED
from src.common.metrics import move_loss
from ..common import (FEATURE_SETS, Fitted, calibration_split, cap_moves, downsample, features, fit_and_save,
                      numeric_prep, target)

METHOD = "svm"
DEFAULTS = {"alpha": 1e-5, "calibration_frac": 0.2, "max_epochs": 50, "patience": 3, "balanced": True,
            "kernel": "linear", "gamma": 0.1, "n_components": 1000, "transform": "standard",
            "class_weight": "auto", "average": False, "batch_rows": 10_000, "prep_moves": 200_000,
            "downsample_moves": None}
SPACE = {"alpha": ("float", 1e-8, 1e-1, True)}
WIDE = {"gamma": ("float", 1e-4, 10.0, True), "n_components": ("int", 256, 2048, True),
        "transform": ("cat", ["standard", "minmax", "quantile"]),
        "class_weight": ("cat", ["none", "balanced", 1.0, 3.0, 10.0, 17.0]), "average": ("cat", [False, True])}
GRID = {"alpha": [1e-7, 1e-6, 1e-5, 1e-4, 1e-3]}
PRUNE_WARMUP = 3


def search_space(space="paper", options=None):
    """alpha; the wide search adds scaling, class weights and averaging, and the kernel's width and size for RBF."""
    if options is None:
        return {**SPACE, **WIDE} if space == "wide" else dict(SPACE)
    out = dict(SPACE)
    if space == "wide":
        out.update({k: WIDE[k] for k in ("transform", "class_weight", "average")})
        if options.get("kernel") == "rbf":
            out.update({k: WIDE[k] for k in ("gamma", "n_components")})
    return {k: v for k, v in out.items() if k not in options}


class PlattSVM:
    """Preprocessing, the SVM's margins and the Platt sigmoid on them."""

    def __init__(self, prep, svm, platt):
        self.prep = prep
        self.svm = svm
        self.platt = platt

    def predict_proba(self, x):
        return self.platt.predict_proba(self.svm.decision_function(self.prep.transform(x)).reshape(-1, 1))


def class_weights(y, balanced=True, class_weight="auto", sample_weight=None):
    """The cost of each class: none, balanced (inverse frequency) or a cost for blunders; auto follows balanced."""
    if class_weight == "auto":
        class_weight = "balanced" if balanced else "none"
    if class_weight == "none":
        return None
    if class_weight == "balanced":
        counts = np.bincount(np.asarray(y, dtype=int), weights=sample_weight, minlength=2)
        return {0: counts.sum() / (2 * counts[0]), 1: counts.sum() / (2 * counts[1])}
    return {0: 1.0, 1: float(class_weight)}


def margins(prep, svm, df, cols, batch_rows):
    parts = [svm.decision_function(prep.transform(features(df.iloc[i:i + batch_rows], cols)))
             for i in range(0, len(df), batch_rows)]
    return np.concatenate(parts)


def fit(fit_df, valid_df, cols, alpha=1e-5, calibration_frac=0.2, max_epochs=50, patience=3, balanced=True,
        kernel="linear", gamma=0.1, n_components=1000, transform="standard", class_weight="auto", average=False,
        batch_rows=10_000, prep_moves=200_000, downsample_moves=None, report=None):
    svm_df, cal_df = calibration_split(fit_df, calibration_frac, "ie500-platt")
    all_svm_df, weights = svm_df, None
    if downsample_moves is not None:
        svm_df, weights = downsample(svm_df, downsample_moves)
    y_svm, y_cal, y_valid = target(svm_df), target(cal_df), target(valid_df)
    costs = class_weights(y_svm, balanced, class_weight, weights)
    prep = numeric_prep(cols, transform)
    if kernel == "rbf":
        prep = Pipeline([("numeric", prep),
                         ("rbf", RBFSampler(gamma=gamma, n_components=n_components, random_state=SEED))])
    rng = np.random.default_rng(SEED)
    in_batches = kernel == "rbf" or downsample_moves is not None
    if in_batches:
        prep.fit(features(cap_moves(all_svm_df, prep_moves, "ie500-svm-prep"), cols))
    else:
        x_svm = prep.fit_transform(features(svm_df, cols))
        order = rng.permutation(len(y_svm))
        x_svm, y_svm = x_svm[order], y_svm[order]
        x_cal, x_valid = prep.transform(features(cal_df, cols)), prep.transform(features(valid_df, cols))
    del all_svm_df

    svm = SGDClassifier(loss="hinge", alpha=alpha, learning_rate="optimal", class_weight=costs, average=average,
                        random_state=SEED)
    history = []
    best, best_loss, best_epoch, stale = None, np.inf, None, 0
    for epoch in range(1, max_epochs + 1):
        if in_batches:
            order = rng.permutation(len(svm_df))
            for start in range(0, len(order), batch_rows):
                pos = order[start:start + batch_rows]
                w = None if weights is None else weights[pos]
                svm.partial_fit(prep.transform(features(svm_df.iloc[pos], cols)), y_svm[pos], classes=[0, 1],
                                sample_weight=w)
            d_cal = margins(prep, svm, cal_df, cols, batch_rows)
            d_valid = margins(prep, svm, valid_df, cols, batch_rows)
        else:
            svm.partial_fit(x_svm, y_svm, classes=[0, 1])
            d_cal, d_valid = svm.decision_function(x_cal), svm.decision_function(x_valid)
        platt = LogisticRegression(C=1e4).fit(d_cal.reshape(-1, 1), y_cal)
        loss = float(move_loss(y_valid, platt.predict_proba(d_valid.reshape(-1, 1))[:, 1]).mean())
        history.append({"epoch": epoch, "log_loss_valid": loss})
        print(f"epoch {epoch:3d}: valid {loss:.5f}")
        if report is not None:
            report(epoch, loss)
        if loss < best_loss - 1e-6:
            best, best_loss, best_epoch, stale = (copy.deepcopy(svm), platt), loss, epoch, 0
        else:
            stale += 1
            if stale >= patience:
                break
    info = {"epochs": len(history), "best_epoch": best_epoch, "fit_rows": len(svm_df), "calibration_rows": len(cal_df),
            "kernel": kernel, "class_weights": costs}
    return Fitted(PlattSVM(prep, *best), cols, info=info, history=history, predict_batch=batch_rows)


def save_artifacts(fitted, folder):
    """coefficients.csv: the margin's coefficient of every input (for RBF: of every random feature)."""
    model = fitted.model
    coef = pd.Series(model.svm.coef_[0], index=model.prep.get_feature_names_out(), name="margin_coefficient")
    coef.sort_values(key=abs, ascending=False).to_csv(folder / "coefficients.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", choices=FEATURE_SETS, default="context")
    ap.add_argument("--alpha", type=float, default=DEFAULTS["alpha"])
    ap.add_argument("--calibration-frac", type=float, default=DEFAULTS["calibration_frac"])
    ap.add_argument("--max-epochs", type=int, default=DEFAULTS["max_epochs"])
    ap.add_argument("--patience", type=int, default=DEFAULTS["patience"])
    ap.add_argument("--unweighted", dest="balanced", action="store_false")
    ap.add_argument("--kernel", choices=["linear", "rbf"], default=DEFAULTS["kernel"])
    ap.add_argument("--gamma", type=float, default=DEFAULTS["gamma"])
    ap.add_argument("--n-components", type=int, default=DEFAULTS["n_components"])
    ap.add_argument("--transform", choices=["standard", "minmax", "quantile"], default=DEFAULTS["transform"])
    ap.add_argument("--class-weight", default=DEFAULTS["class_weight"], help="auto, none, balanced or a blunder cost")
    ap.add_argument("--average", action="store_true")
    ap.add_argument("--batch-rows", type=int, default=DEFAULTS["batch_rows"])
    ap.add_argument("--prep-moves", type=int, default=DEFAULTS["prep_moves"])
    ap.add_argument("--downsample-moves", type=int, default=None)
    ap.add_argument("--max-games", type=int, default=None)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    params = {k: getattr(args, k) for k in DEFAULTS}
    folder, fitted = fit_and_save(METHOD, fit, args.features, params, args.max_games, args.name)
    save_artifacts(fitted, folder)


if __name__ == "__main__":
    # through the package, so the saved PlattSVM can be loaded by other scripts
    importlib.import_module("src.04_data_mining.svm.train").main()
