"""Linear or approximate-RBF SVMs, with class weights, averaged SGD and Platt or isotonic calibration.

Usage: uv run python -m src.04_data_mining.svm.train --features engine --kernel rbf --name engine_rbf
       --mode stream batches transformations and updates; auto streams RBF/sampling and retains the linear reference.
       New variants are tested with artificial data; real training follows after step 3's tables are available.
"""
import argparse
import copy

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import Pipeline

from src.config import SEED
from src.common.metrics import move_loss
from ..common import (FEATURE_SETS, Fitted, calibration_split, cap_moves, check_fitting_rows, downsample,
                      features, fit_and_save, numeric_prep, target)

METHOD = "svm"
DEFAULTS = {"alpha": 1e-5, "calibration_frac": 0.2, "max_epochs": 50, "patience": 3, "balanced": True,
            "kernel": "linear", "gamma": 0.1, "n_components": 1000, "transform": "standard",
            "class_weight": "auto", "average": False, "calibration": "platt", "mode": "auto",
            "batch_rows": 10_000, "prep_moves": 200_000, "downsample_moves": None, "fit_moves": None}
SPACE = {"alpha": ("float", 1e-8, 1e-1, True)}
WIDE = {"gamma": ("float", 1e-4, 10.0, True), "n_components": ("int", 256, 2048, True),
        "transform": ("cat", ["standard", "minmax", "quantile"]),
        "class_weight": ("cat", ["none", "balanced", 1.0, 3.0, 10.0, 17.0]), "average": ("cat", [False, True])}
GRID = {"alpha": [1e-7, 1e-6, 1e-5, 1e-4, 1e-3]}
PRUNE_WARMUP = 3


def search_space(space="paper", options=None):
    """Active SVM parameters; kernel size and width are searched only for the RBF approximation."""
    if options is None:
        return {**SPACE, **WIDE} if space == "wide" else dict(SPACE)
    out = dict(SPACE)
    if space == "wide":
        out.update({k: WIDE[k] for k in ("transform", "class_weight", "average")})
        if options.get("kernel", "linear") == "rbf":
            out.update({k: WIDE[k] for k in ("gamma", "n_components")})
    return {k: v for k, v in out.items() if k not in options}


def search_grid(options=None):
    """Regularisation grid, with RBF widths and component counts when the kernel is fixed to RBF."""
    options = options or {}
    grid = dict(GRID)
    if options.get("kernel") == "rbf":
        grid.update(gamma=[0.001, 0.01, 0.1], n_components=[500, 1000])
    return {k: v for k, v in grid.items() if k not in options}


class PlattSVM:
    """Preprocessing, SVM margins and a Platt sigmoid or an isotonic mapping on those margins."""

    def __init__(self, prep, svm, platt, isotonic=None):
        self.prep = prep
        self.svm = svm
        self.platt = platt
        self.isotonic = isotonic

    def decision_function(self, x):
        return self.svm.decision_function(self.prep.transform(x))

    def predict_proba(self, x):
        d = self.decision_function(x)
        if getattr(self, "isotonic", None) is not None:
            p = self.isotonic.predict(d)
            return np.column_stack([1 - p, p])
        return self.platt.predict_proba(d.reshape(-1, 1))


def platt(d, y, sample_weight=None):
    """The Platt sigmoid on calibration margins, optionally corrected for an externally sampled calibration set."""
    return LogisticRegression(C=1e4).fit(d.reshape(-1, 1), y, sample_weight=sample_weight)


def class_weights(y, balanced=True, class_weight="auto", sample_weight=None):
    """Class costs independent of sampling correction: none, inverse-frequency balancing, or a positive-class cost."""
    counts = np.bincount(np.asarray(y, dtype=int), weights=sample_weight, minlength=2)
    if np.any(counts <= 0):
        raise ValueError("both fitting classes need positive weight")
    value = ("balanced" if balanced else "none") if class_weight == "auto" else class_weight
    if value is None or value == "none":
        return None
    if value == "balanced":
        return {0: counts.sum() / (2 * counts[0]), 1: counts.sum() / (2 * counts[1])}
    try:
        weight = float(value)
    except (TypeError, ValueError):
        raise ValueError("class_weight must be auto, none, balanced or a positive number") from None
    if isinstance(value, bool) or not np.isfinite(weight) or weight <= 0:
        raise ValueError("the positive-class cost must be finite and positive")
    return {0: 1.0, 1: weight}


def decision_scores(prep, svm, df, cols, batch_rows):
    """SVM margins in row order, transforming only one batch at a time."""
    parts = []
    for start in range(0, len(df), batch_rows):
        x = prep.transform(features(df.iloc[start:start + batch_rows], cols))
        parts.append(svm.decision_function(x))
    return np.concatenate(parts) if parts else np.empty(0)


def fit(fit_df, valid_df, cols, alpha=1e-5, calibration_frac=0.2, max_epochs=50, patience=3, balanced=True,
        kernel="linear", gamma=0.1, n_components=1000, transform="standard", class_weight="auto", average=False,
        calibration="platt", mode="auto", batch_rows=10_000, prep_moves=200_000, downsample_moves=None,
        fit_moves=None, sample_weight=None, report=None):
    """A calibrated hinge-loss SGD model, preserving the default linear reference and batching RBF features."""
    check_fitting_rows(fit_df)
    if valid_df is None or valid_df.empty:
        raise ValueError("SVM early stopping needs nonempty validation data")
    if set(fit_df["game_id"]) & set(valid_df["game_id"]):
        raise ValueError("validation games overlap with fitting or calibration games")
    if kernel not in ("linear", "rbf") or mode not in ("auto", "legacy", "stream"):
        raise ValueError("kernel must be linear or rbf; mode must be auto, legacy or stream")
    if calibration not in ("platt", "isotonic"):
        raise ValueError("calibration must be platt or isotonic")
    if alpha <= 0 or gamma <= 0 or min(n_components, batch_rows, prep_moves, max_epochs, patience) < 1:
        raise ValueError("regularisation, kernel parameters, batch sizes and epoch limits must be positive")
    if fit_moves is not None and fit_moves <= 0:
        raise ValueError("fit_moves must be positive or None")
    if fit_moves is not None and downsample_moves is not None:
        raise ValueError("choose a uniform fitting cap or weighted downsampling, not both")
    stream = kernel == "rbf" or downsample_moves is not None or fit_moves is not None
    effective_mode = ("stream" if stream else "legacy") if mode == "auto" else mode
    if kernel == "rbf" and effective_mode != "stream":
        raise ValueError("RBF features need mode=stream or auto to avoid a full expanded matrix")
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    if weights is not None and (weights.shape != (len(fit_df),) or not np.isfinite(weights).all()
                                or np.any(weights < 0) or weights.sum() <= 0):
        raise ValueError("sample_weight must be finite, nonnegative and aligned with fitting rows")
    if weights is not None and downsample_moves is not None:
        raise ValueError("use internal downsampling or supplied sample_weight, not both")
    svm_df, cal_df = calibration_split(fit_df, calibration_frac, "ie500-platt")
    original_svm_df = svm_df
    svm_weights, cal_weights = None, None
    if weights is not None:
        in_svm = fit_df["game_id"].isin(svm_df["game_id"].unique()).to_numpy()
        svm_weights, cal_weights = weights[in_svm], weights[~in_svm]
    original_rows = len(svm_df)
    if fit_moves is not None:
        part = cap_moves(svm_df, fit_moves, "ie500-svm-uniform")
        if svm_weights is not None:
            svm_weights = svm_weights[svm_df["game_id"].isin(part["game_id"].unique()).to_numpy()]
        svm_df = part
    if downsample_moves is not None:
        svm_df, svm_weights = downsample(svm_df, downsample_moves)
    y_svm, y_cal, y_valid = target(svm_df), target(cal_df), target(valid_df)
    costs = class_weights(y_svm, balanced, class_weight, svm_weights)
    prep = numeric_prep(cols, transform)
    if kernel == "rbf":
        prep = Pipeline([("numeric", prep), ("rbf", RBFSampler(gamma=gamma, n_components=n_components,
                                                               random_state=SEED))])
    rng = np.random.default_rng(SEED)
    if effective_mode == "legacy":
        if downsample_moves is None and fit_moves is None:
            x_svm = prep.fit_transform(features(svm_df, cols))
        else:
            prep.fit(features(original_svm_df, cols))
            x_svm = prep.transform(features(svm_df, cols))
        order = rng.permutation(len(y_svm))
        x_svm, y_svm = x_svm[order], y_svm[order]
        if svm_weights is not None:
            svm_weights = svm_weights[order]
        x_cal = prep.transform(features(cal_df, cols))
        x_valid = prep.transform(features(valid_df, cols))
        prep_rows = len(original_svm_df)
    else:
        part = cap_moves(original_svm_df, prep_moves, "ie500-svm-prep")
        prep.fit(features(part, cols))
        prep_rows = len(part)
    del original_svm_df
    svm = SGDClassifier(loss="hinge", alpha=alpha, learning_rate="optimal", class_weight=costs,
                        average=average, random_state=SEED)
    history = []
    best_svm = best_platt = best_iso = None
    best_loss, best_epoch, stale = np.inf, None, 0
    for epoch in range(1, max_epochs + 1):
        if effective_mode == "legacy":
            svm.partial_fit(x_svm, y_svm, classes=[0, 1], sample_weight=svm_weights)
            d_cal, d_valid = svm.decision_function(x_cal), svm.decision_function(x_valid)
        else:
            order = rng.permutation(len(svm_df))
            for start in range(0, len(order), batch_rows):
                pos = order[start:start + batch_rows]
                x = prep.transform(features(svm_df.iloc[pos], cols))
                w = None if svm_weights is None else svm_weights[pos]
                svm.partial_fit(x, y_svm[pos], classes=[0, 1], sample_weight=w)
            d_cal = decision_scores(prep, svm, cal_df, cols, batch_rows)
            d_valid = decision_scores(prep, svm, valid_df, cols, batch_rows)
        sigmoid = platt(d_cal, y_cal, cal_weights)
        p = sigmoid.predict_proba(d_valid.reshape(-1, 1))[:, 1]
        selection_loss = float(move_loss(y_valid, p).mean())
        mapping = None
        if calibration == "isotonic":
            mapping = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(d_cal, y_cal,
                                                                                  sample_weight=cal_weights)
            p = mapping.predict(d_valid)
        loss = float(move_loss(y_valid, p).mean())
        history.append({"epoch": epoch, "log_loss_valid": loss, "log_loss_selection": selection_loss})
        print(f"epoch {epoch:3d}: valid {loss:.5f}, Platt selection {selection_loss:.5f}")
        if report is not None:
            report(epoch, loss)
        # The same Platt criterion selects the underlying SVM for both calibration modes.
        if selection_loss < best_loss - 1e-6:
            best_svm, best_platt, best_iso = copy.deepcopy(svm), sigmoid, mapping
            best_loss, best_epoch, stale = selection_loss, epoch, 0
        else:
            stale += 1
            if stale >= patience:
                break
    info = {"epochs": len(history), "best_epoch": best_epoch, "svm_rows": len(svm_df), "fit_rows": len(svm_df),
            "original_svm_rows": original_rows, "calibration_rows": len(cal_df), "calibration": calibration,
            "kernel": kernel, "mode": effective_mode, "transform": transform, "average": average,
            "sampling": "weighted" if downsample_moves is not None else ("uniform" if fit_moves is not None else "none"),
            "class_weights": costs, "downsampled": len(svm_df) < original_rows, "prep_fit_rows": prep_rows}
    return Fitted(PlattSVM(prep, best_svm, best_platt, best_iso), cols, info=info, history=history,
                  predict_batch=batch_rows)


def save_artifacts(fitted, folder):
    """Named margin coefficients and class costs; RBF coefficients belong to random basis features."""
    model = fitted.model
    names = model.prep.get_feature_names_out()
    coef = pd.Series(model.svm.coef_[0], index=names, name="margin_coefficient")
    coef.sort_values(key=abs, ascending=False).to_csv(folder / "coefficients.csv")
    costs = model.svm.class_weight or {0: 1.0, 1: 1.0}
    pd.DataFrame({"class": [0, 1], "cost": [costs[0], costs[1]]}).to_csv(folder / "class_costs.csv", index=False)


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
    ap.add_argument("--class-weight", default=DEFAULTS["class_weight"], help="auto, none, balanced, or a positive-class cost")
    ap.add_argument("--average", action="store_true")
    ap.add_argument("--calibration", choices=["platt", "isotonic"], default=DEFAULTS["calibration"])
    ap.add_argument("--mode", choices=["auto", "legacy", "stream"], default=DEFAULTS["mode"])
    ap.add_argument("--batch-rows", type=int, default=DEFAULTS["batch_rows"])
    ap.add_argument("--prep-moves", type=int, default=DEFAULTS["prep_moves"])
    ap.add_argument("--downsample-moves", type=int, default=None)
    ap.add_argument("--fit-moves", type=int, default=None, help="uniform cap after reserving calibration games")
    ap.add_argument("--max-games", type=int, default=None)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    params = {k: getattr(args, k) for k in DEFAULTS}
    if args.name is None and params != DEFAULTS:
        ap.error("give a new --name for a changed variant to preserve the reference run")
    folder, fitted = fit_and_save(METHOD, fit, args.features, params, args.max_games, args.name)
    save_artifacts(fitted, folder)


if __name__ == "__main__":
    import importlib
    importlib.import_module("src.04_data_mining.svm.train").main()
