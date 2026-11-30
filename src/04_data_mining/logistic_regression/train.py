"""Logistic models: linear, splines, numeric interactions, or both, with L2 or elastic-net regularisation.

Usage: uv run python -m src.04_data_mining.logistic_regression.train --features engine --variant splines
           --transform standard --C 1 --l1-ratio 0.5 --name engine_splines
       Add --solver sgd for batched training; compare with --variant linear --solver sgd first.
"""
import argparse
import copy
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer
from sklearn.utils.validation import check_is_fitted

from src.config import SEED
from src.common.metrics import move_loss
from ..common import (CATEGORICAL, FEATURE_SETS, Fitted, cap_moves, check_fitting_rows, features, fit_and_save,
                      scaler, target)

METHOD = "logistic_regression"
VARIANTS = ["linear", "splines", "interactions", "combined"]
DEFAULTS = {"C": 1.0, "variant": "linear", "transform": "standard", "l1_ratio": 0.0, "n_knots": 5,
            "interaction_top": 8, "solver": "batch", "sgd_alpha": 1e-4, "batch_rows": 100_000,
            "prep_moves": 200_000, "max_epochs": 50, "patience": 5}
SPACE = {"C": ("float", 1e-3, 1e2, True)}
WIDE = {"transform": ("cat", ["standard", "quantile"]), "l1_ratio": ("float", 0.0, 1.0, False),
        "n_knots": ("int", 5, 10, False), "interaction_top": ("int", 8, 10, False),
        "sgd_alpha": ("float", 1e-6, 1e-2, True)}
GRID = {"C": [0.01, 0.1, 1.0, 10.0]}
RANK_MOVES = 50_000


def search_space(space="paper", options=None):
    """Search only parameters used by the fixed variant and solver; None lists all ranges for documentation."""
    if options is None:
        return {**SPACE, **WIDE} if space == "wide" else dict(SPACE)
    solver = options.get("solver", DEFAULTS["solver"])
    out = {"sgd_alpha": WIDE["sgd_alpha"]} if solver == "sgd" else dict(SPACE)
    if space == "wide":
        out.update({k: WIDE[k] for k in ("transform", "l1_ratio")})
        variant = options.get("variant", DEFAULTS["variant"])
        if variant in ("splines", "combined"):
            out["n_knots"] = WIDE["n_knots"]
        if variant in ("interactions", "combined"):
            out["interaction_top"] = WIDE["interaction_top"]
    return {k: v for k, v in out.items() if k not in options}


def search_grid(options=None):
    """A regularisation grid for the fixed solver, excluding settings fixed by the caller."""
    options = options or {}
    grid = {"sgd_alpha": [1e-5, 1e-4, 1e-3]} if options.get("solver") == "sgd" else GRID
    return {k: v for k, v in grid.items() if k not in options}


class LogisticFeatures(TransformerMixin, BaseEstimator):
    """Training-fitted numeric features, missing indicators and categories, with optional splines and products."""

    def __init__(self, variant="linear", scale="standard", n_knots=5, interaction_top=8):
        self.variant = variant
        self.scale = scale
        self.n_knots = n_knots
        self.interaction_top = interaction_top

    def fit(self, x, y=None, sample_weight=None):
        if self.variant not in VARIANTS:
            raise ValueError(f"unknown variant {self.variant!r}: {VARIANTS}")
        if self.n_knots < 2 or self.interaction_top < 2:
            raise ValueError("n_knots and interaction_top must be at least 2")
        self.feature_names_in_ = np.asarray(x.columns, dtype=object)
        self.n_features_in_ = len(x.columns)
        self.num_cols_ = [c for c in x if c not in CATEGORICAL]
        self.cat_cols_ = [c for c in x if c in CATEGORICAL]
        self.spline_indices_ = []
        self.raw_indices_ = list(range(len(self.num_cols_)))
        self.pairs_ = []
        self.interaction_columns_ = []
        if self.num_cols_:
            self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True).fit(x[self.num_cols_])
            filled = self.imputer_.transform(x[self.num_cols_])
            self.scaler_ = scaler(self.scale).fit(filled)
            z = self.scaler_.transform(filled).astype(np.float32)
            self.missing_ = MissingIndicator(features="missing-only", error_on_new=False).fit(x[self.num_cols_])
            if self.variant in ("splines", "combined"):
                self.spline_indices_ = [i for i, c in enumerate(self.num_cols_) if x[c].nunique() > 2]
                self.raw_indices_ = [i for i in self.raw_indices_ if i not in self.spline_indices_]
                if self.spline_indices_:
                    data = z[:, self.spline_indices_]
                    knots = np.quantile(data, np.linspace(0, 1, self.n_knots), axis=0)
                    for j in range(knots.shape[1]):
                        if np.any(np.diff(knots[:, j]) <= 0):
                            knots[:, j] = np.linspace(data[:, j].min(), data[:, j].max(), self.n_knots)
                    self.splines_ = SplineTransformer(knots=knots, include_bias=False,
                                                     extrapolation="constant").fit(data)
            if self.variant in ("interactions", "combined"):
                if len(self.num_cols_) < 2 or y is None:
                    raise ValueError("interactions need at least two numeric features and fitting targets")
                n = len(z)
                keep = np.random.default_rng(SEED).choice(n, min(n, RANK_MOVES), replace=False)
                weights = None if sample_weight is None else np.asarray(sample_weight)[keep]
                rank = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)
                rank.fit(z[keep], np.asarray(y)[keep], sample_weight=weights)
                top = np.argsort(-np.abs(rank.coef_[0]), kind="stable")[:self.interaction_top]
                self.pairs_ = list(combinations(sorted(top), 2))
                self.interaction_columns_ = [self.num_cols_[i] for i in sorted(top)]
        elif self.variant in ("interactions", "combined"):
            raise ValueError("interactions need at least two numeric features")
        if self.cat_cols_:
            self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(x[self.cat_cols_])
        return self

    def transform(self, x):
        check_is_fitted(self, "num_cols_")
        blocks = []
        if self.num_cols_:
            filled = self.imputer_.transform(x[self.num_cols_])
            z = self.scaler_.transform(filled).astype(np.float32)
            blocks.append(z[:, self.raw_indices_])
            if self.spline_indices_:
                blocks.append(self.splines_.transform(z[:, self.spline_indices_]).astype(np.float32))
            blocks.append(self.missing_.transform(x[self.num_cols_]).astype(np.float32))
        if self.cat_cols_:
            blocks.append(self.encoder_.transform(x[self.cat_cols_]).astype(np.float32))
        if self.pairs_:
            blocks.append(np.column_stack([z[:, i] * z[:, j] for i, j in self.pairs_]))
        return np.concatenate(blocks, axis=1) if blocks else np.empty((len(x), 0), dtype=np.float32)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "num_cols_")
        names = [f"num__{self.num_cols_[i]}" for i in self.raw_indices_]
        if self.spline_indices_:
            cols = [self.num_cols_[i] for i in self.spline_indices_]
            names.extend(f"spline__{c}" for c in self.splines_.get_feature_names_out(cols))
        if self.num_cols_:
            names.extend(f"missing__{c}" for c in self.missing_.get_feature_names_out(self.num_cols_))
        if self.cat_cols_:
            names.extend(f"cat__{c}" for c in self.encoder_.get_feature_names_out(self.cat_cols_))
        names.extend(f"interaction__{self.num_cols_[i]}*{self.num_cols_[j]}" for i, j in self.pairs_)
        return np.asarray(names, dtype=object)


def fit_sgd(fit_df, valid_df, cols, prep, sample_weight, alpha, l1_ratio, batch_rows, prep_moves, max_epochs,
            patience, report=None):
    """An SGD logistic model, preparing on fitting games and transforming training and validation in batches."""
    if valid_df is None or valid_df.empty:
        raise ValueError("SGD early stopping needs nonempty validation data")
    if min(batch_rows, prep_moves, max_epochs, patience) < 1:
        raise ValueError("batch_rows, prep_moves, max_epochs and patience must be positive")
    part = cap_moves(fit_df, prep_moves, "ie500-logistic-prep")
    # cap_moves resets its index; keep positions to align optional sampling weights.
    keep = fit_df["game_id"].isin(part["game_id"].unique()).to_numpy()
    prep_weight = None if sample_weight is None else sample_weight[keep]
    prep.fit(features(fit_df.loc[keep], cols), target(fit_df.loc[keep]), sample_weight=prep_weight)
    lr = SGDClassifier(loss="log_loss", penalty="elasticnet" if l1_ratio > 0 else "l2", alpha=alpha,
                       l1_ratio=l1_ratio, average=True, random_state=SEED)
    current = Fitted(Pipeline([("prep", prep), ("lr", lr)]), cols, predict_batch=batch_rows)
    rng = np.random.default_rng(SEED)
    y = target(fit_df)
    y_valid = target(valid_df)
    history = []
    best, best_loss, best_epoch, stale = None, np.inf, None, 0
    for epoch in range(1, max_epochs + 1):
        order = rng.permutation(len(fit_df))
        for start in range(0, len(order), batch_rows):
            pos = order[start:start + batch_rows]
            x = prep.transform(features(fit_df.iloc[pos], cols))
            weights = None if sample_weight is None else sample_weight[pos]
            lr.partial_fit(x, y[pos], classes=[0, 1], sample_weight=weights)
        loss = float(move_loss(y_valid, current.predict(valid_df)).mean())
        history.append({"epoch": epoch, "log_loss_valid": loss})
        print(f"epoch {epoch:3d}: valid {loss:.5f}")
        if report is not None:
            report(epoch, loss)
        if loss < best_loss - 1e-6:
            best, best_loss, best_epoch, stale = copy.deepcopy(lr), loss, epoch, 0
        else:
            stale += 1
            if stale >= patience:
                break
    return Pipeline([("prep", prep), ("lr", best)]), history, best_epoch


def fit(fit_df, valid_df, cols, C=1.0, variant="linear", transform="standard", l1_ratio=0.0, n_knots=5,
        interaction_top=8, solver="batch", sgd_alpha=1e-4, batch_rows=100_000, prep_moves=200_000,
        max_epochs=50, patience=5, sample_weight=None, report=None):
    """A Fitted logistic model; the batch solver keeps the paper's linear L2 model as its default."""
    check_fitting_rows(fit_df)
    y = target(fit_df)
    if y.min() == y.max():
        raise ValueError("logistic training needs both classes")
    if solver not in ("batch", "sgd") or not 0 <= l1_ratio <= 1:
        raise ValueError("solver must be batch or sgd, and l1_ratio must be in [0, 1]")
    if C <= 0 or sgd_alpha <= 0 or batch_rows < 1:
        raise ValueError("C, sgd_alpha and batch_rows must be positive")
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    if weights is not None and (weights.shape != (len(fit_df),) or not np.isfinite(weights).all()
                                or np.any(weights < 0) or weights.sum() <= 0):
        raise ValueError("sample_weight must be finite, nonnegative and aligned with fitting rows")
    prep = LogisticFeatures(variant, transform, n_knots, interaction_top)
    history = []
    if solver == "sgd":
        model, history, best_epoch = fit_sgd(fit_df, valid_df, cols, prep, weights, sgd_alpha, l1_ratio,
                                            batch_rows, prep_moves, max_epochs, patience, report)
        info = {"epochs": len(history), "best_epoch": best_epoch}
    else:
        lr = LogisticRegression(C=C, l1_ratio=l1_ratio, solver="saga" if l1_ratio > 0 else "lbfgs",
                                max_iter=2000, random_state=SEED)
        model = Pipeline([("prep", prep), ("lr", lr)])
        model.fit(features(fit_df, cols), y, prep__sample_weight=weights, lr__sample_weight=weights)
        info = {"iterations": int(model["lr"].n_iter_[0])}
    prep = model["prep"]
    info.update({"variant": variant, "transform": transform, "solver": solver, "l1_ratio": l1_ratio,
                 "design_columns": len(prep.get_feature_names_out()),
                 "interaction_columns": prep.interaction_columns_})
    return Fitted(model, cols, info=info, history=history, predict_batch=batch_rows)


def save_artifacts(fitted, folder):
    """Write named coefficients and the numeric columns selected for interactions for any saved logistic run."""
    prep, lr = fitted.model["prep"], fitted.model["lr"]
    coef = pd.Series(lr.coef_[0], index=prep.get_feature_names_out(), name="coefficient")
    coef.sort_values(key=abs, ascending=False).to_csv(folder / "coefficients.csv")
    pd.DataFrame({"column": prep.interaction_columns_}).to_csv(folder / "interaction_columns.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", choices=FEATURE_SETS, default="context")
    ap.add_argument("--variant", choices=VARIANTS, default=DEFAULTS["variant"])
    ap.add_argument("--transform", choices=["standard", "quantile", "minmax"], default=DEFAULTS["transform"])
    ap.add_argument("--C", type=float, default=DEFAULTS["C"])
    ap.add_argument("--l1-ratio", type=float, default=DEFAULTS["l1_ratio"])
    ap.add_argument("--n-knots", type=int, default=DEFAULTS["n_knots"])
    ap.add_argument("--interaction-top", type=int, default=DEFAULTS["interaction_top"])
    ap.add_argument("--solver", choices=["batch", "sgd"], default=DEFAULTS["solver"])
    ap.add_argument("--sgd-alpha", type=float, default=DEFAULTS["sgd_alpha"])
    ap.add_argument("--batch-rows", type=int, default=DEFAULTS["batch_rows"])
    ap.add_argument("--prep-moves", type=int, default=DEFAULTS["prep_moves"])
    ap.add_argument("--max-epochs", type=int, default=DEFAULTS["max_epochs"])
    ap.add_argument("--patience", type=int, default=DEFAULTS["patience"])
    ap.add_argument("--max-games", type=int, default=None)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    params = {k: getattr(args, k) for k in DEFAULTS}
    if args.name is None and params != DEFAULTS:
        ap.error("give a new --name for a changed variant to preserve the reference run")
    folder, fitted = fit_and_save(METHOD, fit, args.features, params, args.max_games, args.name)
    save_artifacts(fitted, folder)


if __name__ == "__main__":
    # Use the importable module so saved preprocessing objects can be loaded elsewhere.
    import importlib
    importlib.import_module("src.04_data_mining.logistic_regression.train").main()
