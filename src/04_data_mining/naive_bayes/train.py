"""Naive Bayes: the Gaussian reference, discretised inputs, forward feature selection and optional calibration.

Usage: uv run python -m src.04_data_mining.naive_bayes.train --features engine --variant discrete --name engine_bins
       Add --select-features for a validation-guided subset; --calibration holdout|isotonic compares calibration
       with the same reserved training games. Real-data comparisons follow after step 3's tables are available.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OrdinalEncoder
from sklearn.utils.validation import check_is_fitted

from src.config import SEED
from src.common.metrics import move_loss
from ..common import (CATEGORICAL, FEATURE_SETS, Fitted, calibrate, calibration_split, cap_moves,
                      check_fitting_rows, features, fit_and_save, numeric_prep, target)

METHOD = "naive_bayes"
VARIANTS = ["gaussian", "discrete"]
DEFAULTS = {"transform": "quantile", "var_smoothing": 1e-2, "variant": "gaussian", "n_bins": 20, "alpha": 1.0,
            "select_features": False, "selection_max_features": 10, "selection_moves": 100_000,
            "selection_min_gain": 1e-4, "calibration": "none", "calibration_frac": 0.2, "batch_rows": 100_000}
SPACE = {"transform": ("cat", ["quantile", "standard"]), "var_smoothing": ("float", 1e-4, 10.0, True)}
WIDE = {"n_bins": ("int", 10, 30, False), "alpha": ("float", 1e-2, 10.0, True),
        "selection_max_features": ("int", 3, 15, False)}
GRID = {"transform": ["quantile", "standard"], "var_smoothing": [1e-3, 1e-2, 1e-1]}


def search_space(space="paper", options=None):
    """The fixed variant's active parameters, with selection size added in the wide search."""
    if options is None:
        return {**SPACE, **WIDE} if space == "wide" else dict(SPACE)
    discrete = options.get("variant", DEFAULTS["variant"]) == "discrete"
    out = {k: WIDE[k] for k in ("n_bins", "alpha")} if discrete else dict(SPACE)
    if space == "wide" and options.get("select_features", False):
        out["selection_max_features"] = WIDE["selection_max_features"]
    return {k: v for k, v in out.items() if k not in options}


def search_grid(options=None):
    """Gaussian smoothing/scaling or discrete bins/smoothing, excluding fixed options."""
    options = options or {}
    grid = {"n_bins": [10, 20, 30], "alpha": [0.1, 1.0, 10.0]} if options.get("variant") == "discrete" else GRID
    return {k: v for k, v in grid.items() if k not in options}


class DiscreteFeatures(TransformerMixin, BaseEstimator):
    """One categorical code per original feature: missing=0, unknown=1, observed values from 2 onwards."""

    def __init__(self, n_bins=20):
        self.n_bins = n_bins

    def fit(self, x, y=None, sample_weight=None):
        if self.n_bins < 2:
            raise ValueError("n_bins must be at least 2")
        self.feature_names_in_ = np.asarray(x.columns, dtype=object)
        self.n_features_in_ = len(x.columns)
        self.cat_cols_ = [c for c in x if c in CATEGORICAL]
        self.binary_cols_ = []
        self.binners_ = {}
        self.min_categories_ = np.zeros(len(x.columns), dtype=np.int64)
        weights = None if sample_weight is None else np.asarray(sample_weight)
        for i, c in enumerate(x.columns):
            if c in self.cat_cols_:
                continue
            values = x[c].to_numpy(dtype=np.float64, na_value=np.nan)
            observed = ~np.isnan(values)
            unique = np.unique(values[observed])
            if len(unique) and np.isin(unique, [0, 1]).all():
                self.binary_cols_.append(c)
                self.min_categories_[i] = 4
            elif observed.any():
                binner = KBinsDiscretizer(n_bins=self.n_bins, encode="ordinal", strategy="quantile",
                                          quantile_method="averaged_inverted_cdf", random_state=SEED)
                w = None if weights is None else weights[observed]
                binner.fit(values[observed].reshape(-1, 1), sample_weight=w)
                self.binners_[c] = binner
                self.min_categories_[i] = int(binner.n_bins_[0]) + 2
            else:
                self.binners_[c] = None
                self.min_categories_[i] = 2
        if self.cat_cols_:
            cats = x[self.cat_cols_].astype(object).where(x[self.cat_cols_].notna(), np.nan)
            self.encoder_ = OrdinalEncoder(dtype=np.int32, handle_unknown="use_encoded_value", unknown_value=-1,
                                           encoded_missing_value=-2).fit(cats)
            for j, c in enumerate(self.cat_cols_):
                i = list(self.feature_names_in_).index(c)
                self.min_categories_[i] = len(self.encoder_.categories_[j]) + 2
        return self

    def transform(self, x):
        check_is_fitted(self, "min_categories_")
        out = np.zeros((len(x), self.n_features_in_), dtype=np.int32)
        positions = {c: i for i, c in enumerate(self.feature_names_in_)}
        for c, binner in self.binners_.items():
            values = x[c].to_numpy(dtype=np.float64, na_value=np.nan)
            observed = ~np.isnan(values)
            if observed.any():
                out[observed, positions[c]] = 1 if binner is None else (
                    binner.transform(values[observed].reshape(-1, 1)).ravel().astype(np.int32) + 2)
        for c in self.binary_cols_:
            values = x[c].to_numpy(dtype=np.float64, na_value=np.nan)
            out[~np.isnan(values), positions[c]] = 1
            out[values == 0, positions[c]] = 2
            out[values == 1, positions[c]] = 3
        if self.cat_cols_:
            cats = x[self.cat_cols_].astype(object).where(x[self.cat_cols_].notna(), np.nan)
            codes = self.encoder_.transform(cats) + 2
            codes[cats.isna().to_numpy()] = 0
            out[:, [positions[c] for c in self.cat_cols_]] = codes
        return out

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "min_categories_")
        return self.feature_names_in_.copy()


def preprocessing(variant, cols, transform, n_bins):
    """Training-fitted Gaussian preprocessing or one categorical code per original input."""
    if variant == "discrete":
        return DiscreteFeatures(n_bins)
    return numeric_prep(cols, transform).set_params(sparse_threshold=0)


def estimator(variant, var_smoothing, alpha, min_categories=None):
    """The classifier for Gaussian inputs or discrete codes with positive Laplace smoothing."""
    if variant == "discrete":
        return CategoricalNB(alpha=alpha, min_categories=min_categories)
    return GaussianNB(var_smoothing=var_smoothing)


def feature_groups(prep, cols, variant):
    """Transformed column indices belonging to each original feature, including its missing/category columns."""
    if variant == "discrete":
        return {c: [i] for i, c in enumerate(cols)}
    names = prep.get_feature_names_out()
    return {c: [i for i, name in enumerate(names) if name == f"num__{c}"
                or name == f"missing__missingindicator_{c}"
                or (c in CATEGORICAL and name.startswith(f"cat__{c}_"))] for c in cols}


def forward_select(fit_df, valid_df, cols, variant="gaussian", transform="quantile", var_smoothing=1e-2,
                   n_bins=20, alpha=1.0, max_features=10, max_moves=100_000, min_gain=1e-4, sample_weight=None):
    """Best first feature, then additions that improve validation log loss, using capped whole-game subsets."""
    if valid_df is None or valid_df.empty:
        raise ValueError("forward selection needs nonempty validation data")
    if max_features < 1 or max_moves < 1 or min_gain < 0:
        raise ValueError("selection sizes must be positive and its minimum gain nonnegative")
    train = cap_moves(fit_df, max_moves, "ie500-nb-selection-fit")
    valid = cap_moves(valid_df, max_moves, "ie500-nb-selection-valid")
    keep = fit_df["game_id"].isin(train["game_id"].unique()).to_numpy()
    weights = None if sample_weight is None else np.asarray(sample_weight)[keep]
    x_train = features(fit_df.loc[keep], cols)
    prep = preprocessing(variant, cols, transform, n_bins)
    if variant == "discrete":
        prep.fit(x_train, sample_weight=weights)
    else:
        prep.fit(x_train)
    x_fit = prep.transform(x_train)
    x_valid = prep.transform(features(valid, cols))
    y_fit, y_valid = target(fit_df.loc[keep]), target(valid)
    if np.unique(y_fit).size != 2:
        raise ValueError("the selection fitting subset needs both classes; increase selection_moves")
    groups = feature_groups(prep, cols, variant)
    remaining = [c for c in cols if groups[c] and x_train[c].nunique(dropna=False) > 1]
    if not remaining:
        raise ValueError("forward selection needs a varying fitting feature")
    selected, history, best_loss = [], [], np.inf
    while remaining and len(selected) < max_features:
        candidates = []
        for c in remaining:
            indices = [i for col in selected + [c] for i in groups[col]]
            categories = prep.min_categories_[indices] if variant == "discrete" else None
            model = estimator(variant, var_smoothing, alpha, categories)
            model.fit(x_fit[:, indices], y_fit, sample_weight=weights)
            p = model.predict_proba(x_valid[:, indices])[:, 1]
            candidates.append((float(move_loss(y_valid, p).mean()), c))
        loss, chosen = min(candidates, key=lambda pair: pair[0])
        kept = not selected or loss < best_loss - min_gain
        history.append({"step": len(selected) + 1, "feature": chosen, "log_loss_valid": loss, "kept": kept,
                        "fitting_moves": len(y_fit), "validation_moves": len(y_valid)})
        print(f"selection {len(selected) + 1:2d}: {chosen}, valid {loss:.5f}, {'kept' if kept else 'stopped'}")
        if not kept:
            break
        selected.append(chosen)
        remaining.remove(chosen)
        best_loss = loss
    return selected, history


def fit_base(fit_df, cols, variant, transform, var_smoothing, n_bins, alpha, sample_weight, batch_rows):
    """Refit the chosen inputs on all fitting moves; categorical counts are accumulated in batches."""
    prep = preprocessing(variant, cols, transform, n_bins)
    x, y = features(fit_df, cols), target(fit_df)
    if variant == "discrete":
        prep.fit(x, sample_weight=sample_weight)
        model = estimator(variant, var_smoothing, alpha, prep.min_categories_)
        for start in range(0, len(x), batch_rows):
            stop = start + batch_rows
            weights = None if sample_weight is None else sample_weight[start:stop]
            model.partial_fit(prep.transform(x.iloc[start:stop]), y[start:stop], classes=[0, 1], sample_weight=weights)
    else:
        transformed = prep.fit_transform(x)
        if not np.any(np.var(transformed, axis=0) > 0):
            raise ValueError("Gaussian inputs need a varying fitting feature")
        model = estimator(variant, var_smoothing, alpha).fit(transformed, y, sample_weight=sample_weight)
    return Pipeline([("prep", prep), ("nb", model)])


def fit(fit_df, valid_df, cols, transform="quantile", var_smoothing=1e-2, variant="gaussian", n_bins=20,
        alpha=1.0, select_features=False, selection_max_features=10, selection_moves=100_000,
        selection_min_gain=1e-4, calibration="none", calibration_frac=0.2, batch_rows=100_000, sample_weight=None):
    """A Gaussian or discrete Fitted model, optionally selecting inputs and reserving calibration games."""
    check_fitting_rows(fit_df)
    if fit_df["blunder"].nunique() != 2:
        raise ValueError("naive Bayes training needs both classes")
    if variant not in VARIANTS or calibration not in ("none", "holdout", "isotonic"):
        raise ValueError("unknown naive Bayes variant or calibration mode")
    if n_bins < 2 or alpha <= 0 or var_smoothing <= 0 or batch_rows < 1:
        raise ValueError("n_bins must be at least 2; alpha, var_smoothing and batch_rows must be positive")
    if valid_df is not None and set(fit_df["game_id"]) & set(valid_df["game_id"]):
        raise ValueError("validation games overlap with fitting games")
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    if weights is not None and (weights.shape != (len(fit_df),) or not np.isfinite(weights).all()
                                or np.any(weights < 0) or weights.sum() <= 0):
        raise ValueError("sample_weight must be finite, nonnegative and aligned with fitting rows")
    train, cal = fit_df, None
    if calibration != "none":
        train, cal = calibration_split(fit_df, calibration_frac)
        if weights is not None:
            weights = weights[fit_df["game_id"].isin(train["game_id"].unique()).to_numpy()]
    selected, history = list(cols), []
    if select_features:
        selected, history = forward_select(train, valid_df, cols, variant, transform, var_smoothing, n_bins, alpha,
                                            selection_max_features, selection_moves, selection_min_gain, weights)
    model = fit_base(train, selected, variant, transform, var_smoothing, n_bins, alpha, weights, batch_rows)
    info = {"variant": variant, "select_features": select_features, "selected_columns": selected,
            "fit_rows": len(train), "fit_games": int(train["game_id"].nunique()), "calibration": calibration}
    if history:
        info.update(selection_fit_rows=history[0]["fitting_moves"],
                    selection_valid_rows=history[0]["validation_moves"])
    if cal is not None:
        info.update(calibration_rows=len(cal), calibration_games=int(cal["game_id"].nunique()))
    fitted = Fitted(model, selected, info=info, history=history, predict_batch=batch_rows)
    return calibrate(fitted, train, cal) if calibration == "isotonic" else fitted


def save_artifacts(fitted, folder):
    """Selected original features, the selection trace and numeric bin edges for a saved run."""
    pd.DataFrame({"column": fitted.columns}).to_csv(folder / "selected_columns.csv", index=False)
    if fitted.history:
        pd.DataFrame(fitted.history).to_csv(folder / "selection.csv", index=False)
    prep = fitted.model["prep"]
    if isinstance(prep, DiscreteFeatures):
        rows = []
        for c, binner in prep.binners_.items():
            if binner is not None:
                edges = binner.bin_edges_[0]
                rows.extend({"column": c, "bin": i + 2, "lower": lo, "upper": hi}
                            for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])))
        pd.DataFrame(rows, columns=["column", "bin", "lower", "upper"]).to_csv(folder / "bin_edges.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", choices=FEATURE_SETS, default="context")
    ap.add_argument("--variant", choices=VARIANTS, default=DEFAULTS["variant"])
    ap.add_argument("--transform", choices=["quantile", "standard", "minmax"], default=DEFAULTS["transform"])
    ap.add_argument("--var-smoothing", type=float, default=DEFAULTS["var_smoothing"])
    ap.add_argument("--n-bins", type=int, default=DEFAULTS["n_bins"])
    ap.add_argument("--alpha", type=float, default=DEFAULTS["alpha"])
    ap.add_argument("--select-features", action="store_true")
    ap.add_argument("--selection-max-features", type=int, default=DEFAULTS["selection_max_features"])
    ap.add_argument("--selection-moves", type=int, default=DEFAULTS["selection_moves"])
    ap.add_argument("--selection-min-gain", type=float, default=DEFAULTS["selection_min_gain"])
    ap.add_argument("--calibration", choices=["none", "holdout", "isotonic"], default=DEFAULTS["calibration"])
    ap.add_argument("--calibration-frac", type=float, default=DEFAULTS["calibration_frac"])
    ap.add_argument("--batch-rows", type=int, default=DEFAULTS["batch_rows"])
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
    importlib.import_module("src.04_data_mining.naive_bayes.train").main()
