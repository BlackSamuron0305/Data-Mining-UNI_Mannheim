"""Logistic regression (L2), on the numbers as they are or with splines, products of the strongest numbers, or both.

Usage:  uv run python -m src.04_data_mining.logistic_regression.train [--features basic|context|engine] [--C 1]
            [--variant linear|splines|interactions|combined] [--n-knots 5] [--interaction-top 8] [--max-games N]
            [--name NAME]

splines: every number with more than two values becomes a cubic spline on n_knots quantile knots, so its effect can
bend. interactions: the products of every pair of the interaction_top numbers with the largest coefficients of a
plain logistic regression on 50,000 moves. combined: both. Writes coefficients.csv (largest first) next to the run.
"""
import argparse
import importlib
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

from src.config import SEED
from ..common import CATEGORICAL, FEATURE_SETS, Fitted, features, fit_and_save, scaler, target

METHOD = "logistic_regression"
VARIANTS = ["linear", "splines", "interactions", "combined"]
DEFAULTS = {"C": 1.0, "variant": "linear", "n_knots": 5, "interaction_top": 8}
SPACE = {"C": ("float", 1e-3, 1e2, True)}
WIDE = {"n_knots": ("int", 5, 10, False), "interaction_top": ("int", 8, 10, False)}
GRID = {"C": [0.01, 0.1, 1.0, 10.0]}
# moves of the plain model that picks the numbers for the products
RANK_MOVES = 50_000
# moves per prediction: the spline design has hundreds of columns
PREDICT_BATCH = 100_000


def search_space(space="paper", options=None):
    """C, plus the knots and the number of multiplied features where the fixed variant uses them (without options:
    every range, for the paper's methods table)."""
    if options is None:
        return {**SPACE, **WIDE} if space == "wide" else dict(SPACE)
    variant = options.get("variant", DEFAULTS["variant"])
    out = dict(SPACE)
    if space == "wide" and variant in ("splines", "combined"):
        out["n_knots"] = WIDE["n_knots"]
    if space == "wide" and variant in ("interactions", "combined"):
        out["interaction_top"] = WIDE["interaction_top"]
    return {k: v for k, v in out.items() if k not in options}


class LogisticFeatures(TransformerMixin, BaseEstimator):
    """Gaps filled, numbers standardised, missing indicators and categories one-hot, plus splines and products."""

    def __init__(self, variant="linear", n_knots=5, interaction_top=8):
        self.variant = variant
        self.n_knots = n_knots
        self.interaction_top = interaction_top

    def fit(self, x, y=None):
        self.num_cols_ = [c for c in x if c not in CATEGORICAL]
        self.cat_cols_ = [c for c in x if c in CATEGORICAL]
        self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True).fit(x[self.num_cols_])
        filled = self.imputer_.transform(x[self.num_cols_])
        self.scaler_ = scaler("standard").fit(filled)
        z = self.scaler_.transform(filled).astype(np.float32)
        self.missing_ = MissingIndicator(features="missing-only", error_on_new=False).fit(x[self.num_cols_])
        self.spline_indices_, self.pairs_, self.interaction_columns_ = [], [], []
        self.raw_indices_ = list(range(len(self.num_cols_)))
        if self.variant in ("splines", "combined"):
            self.spline_indices_ = [i for i, c in enumerate(self.num_cols_) if x[c].nunique() > 2]
            self.raw_indices_ = [i for i in self.raw_indices_ if i not in self.spline_indices_]
            data = z[:, self.spline_indices_]
            knots = np.quantile(data, np.linspace(0, 1, self.n_knots), axis=0)
            for j in range(knots.shape[1]):
                # repeated quantiles: evenly spaced knots instead
                if np.any(np.diff(knots[:, j]) <= 0):
                    knots[:, j] = np.linspace(data[:, j].min(), data[:, j].max(), self.n_knots)
            self.splines_ = SplineTransformer(knots=knots, include_bias=False, extrapolation="constant").fit(data)
        if self.variant in ("interactions", "combined"):
            keep = np.random.default_rng(SEED).choice(len(z), min(len(z), RANK_MOVES), replace=False)
            rank = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED).fit(z[keep], np.asarray(y)[keep])
            top = sorted(np.argsort(-np.abs(rank.coef_[0]), kind="stable")[:self.interaction_top])
            self.pairs_ = list(combinations(top, 2))
            self.interaction_columns_ = [self.num_cols_[i] for i in top]
        self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(x[self.cat_cols_])
        return self

    def transform(self, x):
        z = self.scaler_.transform(self.imputer_.transform(x[self.num_cols_])).astype(np.float32)
        blocks = [z[:, self.raw_indices_]]
        if self.spline_indices_:
            blocks.append(self.splines_.transform(z[:, self.spline_indices_]).astype(np.float32))
        blocks.append(self.missing_.transform(x[self.num_cols_]).astype(np.float32))
        blocks.append(self.encoder_.transform(x[self.cat_cols_]).astype(np.float32))
        if self.pairs_:
            blocks.append(np.column_stack([z[:, i] * z[:, j] for i, j in self.pairs_]))
        return np.concatenate(blocks, axis=1)

    def get_feature_names_out(self, input_features=None):
        names = [f"num__{self.num_cols_[i]}" for i in self.raw_indices_]
        if self.spline_indices_:
            cols = [self.num_cols_[i] for i in self.spline_indices_]
            names += [f"spline__{c}" for c in self.splines_.get_feature_names_out(cols)]
        names += [f"missing__{c}" for c in self.missing_.get_feature_names_out(self.num_cols_)]
        names += [f"cat__{c}" for c in self.encoder_.get_feature_names_out(self.cat_cols_)]
        names += [f"interaction__{self.num_cols_[i]}*{self.num_cols_[j]}" for i, j in self.pairs_]
        return np.asarray(names, dtype=object)


def fit(fit_df, valid_df, cols, C=1.0, variant="linear", n_knots=5, interaction_top=8):
    model = Pipeline([("prep", LogisticFeatures(variant, n_knots, interaction_top)),
                      ("lr", LogisticRegression(C=C, max_iter=2000, random_state=SEED))])
    model.fit(features(fit_df, cols), target(fit_df))
    prep = model["prep"]
    info = {"iterations": int(model["lr"].n_iter_[0]), "variant": variant,
            "design_columns": len(prep.get_feature_names_out()), "interaction_columns": prep.interaction_columns_}
    return Fitted(model, cols, info=info, predict_batch=PREDICT_BATCH)


def save_artifacts(fitted, folder):
    """coefficients.csv: the coefficient of every column of the design, largest first."""
    prep, lr = fitted.model["prep"], fitted.model["lr"]
    coef = pd.Series(lr.coef_[0], index=prep.get_feature_names_out(), name="coefficient")
    coef.sort_values(key=abs, ascending=False).to_csv(folder / "coefficients.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", choices=FEATURE_SETS, default="context")
    ap.add_argument("--C", type=float, default=DEFAULTS["C"])
    ap.add_argument("--variant", choices=VARIANTS, default=DEFAULTS["variant"])
    ap.add_argument("--n-knots", type=int, default=DEFAULTS["n_knots"])
    ap.add_argument("--interaction-top", type=int, default=DEFAULTS["interaction_top"])
    ap.add_argument("--max-games", type=int, default=None)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    params = {k: getattr(args, k) for k in DEFAULTS}
    folder, fitted = fit_and_save(METHOD, fit, args.features, params, args.max_games, args.name)
    save_artifacts(fitted, folder)


if __name__ == "__main__":
    # through the package, so the saved LogisticFeatures can be loaded by other scripts
    importlib.import_module("src.04_data_mining.logistic_regression.train").main()
