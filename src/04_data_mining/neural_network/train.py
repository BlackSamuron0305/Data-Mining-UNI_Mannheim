"""Adam MLP reference and selectable scaling, streaming, scheduling and seed-averaging experiments.

Usage: uv run python -m src.04_data_mining.neural_network.train --features context
       [--transform quantile] [--mode stream] [--lr-schedule plateau] [--seeds 42,43,44] [--name NAME]

See README.md in this directory. Calibration games are reserved before fitting caps or weighted sampling.
"""
import argparse
import copy

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.config import SEED
from src.common.metrics import move_loss
from ..common import (FEATURE_SETS, Fitted, calibrate, calibration_split, cap_moves, check_fitting_rows,
                      downsample, features, fit_and_save, numeric_prep, target)

METHOD = "neural_network"
DEFAULTS = {"hidden": "64-32", "alpha": 1e-4, "learning_rate": 1e-3, "batch_size": 1024,
            "max_epochs": 100, "patience": 5, "transform": "standard", "lr_schedule": "constant",
            "lr_patience": 2, "lr_factor": 0.5, "min_learning_rate": 1e-6, "seeds": str(SEED),
            "mode": "auto", "batch_rows": 10_000, "prep_moves": 200_000, "fit_moves": None,
            "downsample_moves": None, "calibration": "none", "calibration_frac": 0.2}
SPACE = {"hidden": ("cat", ["32", "64-32", "128-64", "256-128"]),
         "alpha": ("float", 1e-6, 1e-1, True), "learning_rate": ("float", 3e-4, 1e-2, True),
         "batch_size": ("cat", [256, 1024, 4096])}
GRID = {"hidden": ["32", "64-32", "128-64"], "alpha": [1e-5, 1e-4, 1e-3],
        "batch_size": [256, 1024, 4096]}
WIDE = {"transform": ("cat", ["standard", "quantile", "minmax"])}
PRUNE_WARMUP = 3


def search_space(space="paper", options=None):
    options = options or {}
    out = {**SPACE, **(WIDE if space == "wide" else {})}
    if options.get("lr_schedule", DEFAULTS["lr_schedule"]) == "plateau" and space == "wide":
        out["lr_factor"] = ("cat", [0.2, 0.5, 0.8])
    out = {k: v for k, v in out.items() if k not in options}
    if "batch_size" in out:
        out["batch_size"] = ("cat", batch_choices(out["batch_size"][1], options))
    return out


def search_grid(options=None):
    options = options or {}
    out = {k: v for k, v in GRID.items() if k not in options}
    if "batch_size" in out:
        out["batch_size"] = batch_choices(out["batch_size"], options)
    return out


def batch_choices(values, options):
    stream = (options.get("mode") == "stream" or (options.get("mode", "auto") == "auto"
              and any(options.get(k) is not None for k in ("fit_moves", "downsample_moves"))))
    out = [v for v in values if not stream or v <= options.get("batch_rows", DEFAULTS["batch_rows"])]
    if not out:
        raise ValueError("batch_rows is smaller than every searched batch_size; increase it or fix batch_size")
    return out


def layers(hidden):
    """Positive hidden layer sizes from a text like '64-32'."""
    try:
        sizes = tuple(int(h) for h in hidden.split("-"))
    except (AttributeError, ValueError):
        raise ValueError("hidden must be positive layer sizes separated by hyphens") from None
    if not sizes or min(sizes) < 1:
        raise ValueError("hidden layer sizes must be positive")
    return sizes


def seed_values(seeds):
    """Distinct explicit seeds; comma-separated text also works with tuning's fixed JSON options."""
    try:
        if isinstance(seeds, str):
            values = [int(s.strip()) for s in seeds.split(",")]
        elif isinstance(seeds, (int, np.integer)) and not isinstance(seeds, bool):
            values = [int(seeds)]
        else:
            values = list(seeds)
        valid = (bool(values) and len(set(values)) == len(values)
                 and all(not isinstance(s, bool) and isinstance(s, (int, np.integer)) and 0 <= s < 2 ** 32
                         for s in values))
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError("seeds must be distinct integers in [0, 2**32)")
    return [int(s) for s in values]


class SeedAverage(ClassifierMixin, BaseEstimator):
    """Arithmetic mean of probabilities from fitted MLPs sharing one preprocessor."""

    def __init__(self, networks):
        self.networks = networks

    @property
    def classes_(self):
        return self.networks[0].classes_

    def __sklearn_is_fitted__(self):
        return bool(self.networks) and all(hasattr(net, "coefs_") for net in self.networks)

    def fit(self, x, y=None):
        """The adapter wraps fitted networks; training is owned by the module-level fit function."""
        raise TypeError("train seed networks through neural_network.train.fit before constructing SeedAverage")

    def predict_proba(self, x):
        p = np.zeros(x.shape[0], dtype=np.float64)
        for net in self.networks:
            p += net.predict_proba(x)[:, 1]
        p /= len(self.networks)
        return np.column_stack([1 - p, p])

    def predict(self, x):
        return self.classes_[(self.predict_proba(x)[:, 1] >= 0.5).astype(int)]


def set_adam_rate(net, value):
    """Change Adam's base rate without resetting its timestep or first/second moments.

    MLPClassifier has no public schedule for Adam during partial_fit. Its optimizer recomputes the effective
    rate from learning_rate_init on every update; changing only net.learning_rate_init has no effect.
    This small compatibility boundary is tested against the installed scikit-learn implementation.
    """
    optimizer = getattr(net, "_optimizer", None)
    if net.solver != "adam" or optimizer is None or not hasattr(optimizer, "learning_rate_init"):
        raise RuntimeError("Adam learning-rate adjustment is unsupported by this scikit-learn version")
    optimizer.learning_rate *= value / optimizer.learning_rate_init
    optimizer.learning_rate_init = value
    net.learning_rate_init = value


def probabilities(prep, net, df, cols, batch_rows, transformed=None):
    """Validation probabilities in row order, using bounded transformations for streaming fits."""
    if transformed is not None:
        return net.predict_proba(transformed)[:, 1]
    parts = []
    for start in range(0, len(df), batch_rows):
        x = prep.transform(features(df.iloc[start:start + batch_rows], cols)).astype(np.float32)
        parts.append(net.predict_proba(x)[:, 1])
    return np.concatenate(parts) if parts else np.empty(0)


def as_float32(x):
    """Use the same numeric precision for checkpoint scoring, calibration and saved predictions."""
    return x.astype(np.float32)


def fit(fit_df, valid_df, cols, hidden="64-32", alpha=1e-4, learning_rate=1e-3, batch_size=1024,
        max_epochs=100, patience=5, transform="standard", lr_schedule="constant", lr_patience=2, lr_factor=0.5,
        min_learning_rate=1e-6, seeds=str(SEED), mode="auto", batch_rows=10_000, prep_moves=200_000,
        fit_moves=None, downsample_moves=None, calibration="none", calibration_frac=0.2,
        sample_weight=None, report=None):
    """Fit Adam networks, choose checkpoints on validation games, optionally calibrate their mean.

    Legacy mode preserves the original full-matrix single-seed reference. Streaming transforms fitting and
    prediction rows in blocks; the dataframes and a row permutation still reside in memory. Each seed has
    its own optimizer, early stopping and plateau schedule; the ensemble uses their best checkpoints.
    Holdout/isotonic use identical fitting games and raw-probability checkpoint selection.
    """
    check_fitting_rows(fit_df)
    if valid_df is None or valid_df.empty or not valid_df["blunder"].isin([0, 1]).all():
        raise ValueError("MLP early stopping needs nonempty binary validation data")
    if set(fit_df["game_id"]) & set(valid_df["game_id"]):
        raise ValueError("validation games overlap with fitting or calibration games")
    if fit_df["game_id"].isna().any() or valid_df["game_id"].isna().any():
        raise ValueError("fitting and validation games must have game_id values")
    if transform not in ("standard", "quantile", "minmax"):
        raise ValueError("transform must be standard, quantile or minmax")
    if mode not in ("auto", "legacy", "stream") or lr_schedule not in ("constant", "plateau"):
        raise ValueError("mode must be auto, legacy or stream; lr_schedule must be constant or plateau")
    if calibration not in ("none", "holdout", "isotonic"):
        raise ValueError("calibration must be none, holdout or isotonic")
    for name, value in {"batch_size": batch_size, "max_epochs": max_epochs, "patience": patience,
                        "lr_patience": lr_patience, "batch_rows": batch_rows, "prep_moves": prep_moves,
                        "fit_moves": fit_moves, "downsample_moves": downsample_moves}.items():
        if value is None and name in ("fit_moves", "downsample_moves"):
            continue
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if (not np.isfinite([alpha, learning_rate, min_learning_rate, lr_factor]).all()
            or alpha < 0 or learning_rate <= 0 or not 0 < min_learning_rate <= learning_rate
            or not 0 < lr_factor < 1):
        raise ValueError("alpha must be nonnegative; learning rates positive and ordered; lr_factor in (0, 1)")
    if lr_schedule == "plateau" and lr_patience >= patience:
        raise ValueError("lr_patience must be smaller than early-stopping patience")
    if fit_moves is not None and downsample_moves is not None:
        raise ValueError("choose a uniform fitting cap or weighted downsampling, not both")
    sizes, seed_list = layers(hidden), seed_values(seeds)
    effective_mode = ("stream" if fit_moves is not None or downsample_moves is not None else "legacy") if mode == "auto" else mode
    if effective_mode == "stream" and batch_size > batch_rows:
        raise ValueError("batch_rows must be at least batch_size in stream mode")
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    if weights is not None and (weights.shape != (len(fit_df),) or not np.isfinite(weights).all()
                                or np.any(weights < 0) or weights.sum() <= 0):
        raise ValueError("sample_weight must be finite, nonnegative and aligned with fitting rows")
    if weights is not None and downsample_moves is not None:
        raise ValueError("use internal downsampling or supplied sample_weight, not both")

    cal_df, cal_weights = None, None
    if calibration != "none":
        original_df, cal_df = calibration_split(fit_df, calibration_frac)
        if weights is not None:
            keep = fit_df["game_id"].isin(original_df["game_id"]).to_numpy()
            weights, cal_weights = weights[keep], weights[~keep]
            if np.any(np.bincount(target(cal_df), weights=cal_weights, minlength=2) <= 0):
                raise ValueError("both calibration classes need positive weight")
    else:
        original_df = fit_df
    original_rows = len(original_df)
    train_df = original_df
    if fit_moves is not None:
        train_df = cap_moves(original_df, fit_moves, "ie500-mlp-uniform")
        if weights is not None:
            weights = weights[original_df["game_id"].isin(train_df["game_id"]).to_numpy()]
    if downsample_moves is not None:
        train_df, weights = downsample(original_df, downsample_moves)
    y_fit, y_valid = target(train_df), target(valid_df)
    counts = np.bincount(y_fit, weights=weights, minlength=2)
    if np.any(counts <= 0):
        raise ValueError("both fitting classes need positive weight")
    if weights is not None and np.any(weights == 0):
        keep = weights > 0
        train_df, y_fit, weights = train_df.iloc[keep].reset_index(drop=True), y_fit[keep], weights[keep]

    prep = numeric_prep(cols, transform)
    part = cap_moves(original_df, prep_moves, "ie500-mlp-prep") if effective_mode == "stream" else original_df
    prep.fit(features(part, cols))
    prep_rows = len(part)
    x_fit = x_valid = None
    if effective_mode == "legacy":
        x_fit = prep.transform(features(train_df, cols)).astype(np.float32)
        x_valid = prep.transform(features(valid_df, cols)).astype(np.float32)
    # Original fitting game identities suffice for calibration overlap checks, even after row sampling.
    calibration_fit = original_df[["game_id", "blunder"] + (["fold"] if "fold" in original_df else [])]
    del part, original_df

    states = []
    for seed in seed_list:
        net = MLPClassifier(hidden_layer_sizes=sizes, activation="relu", solver="adam", alpha=alpha,
                            learning_rate_init=learning_rate, batch_size=min(batch_size, len(train_df)),
                            shuffle=True, random_state=seed)
        states.append({"seed": seed, "net": net, "rng": np.random.default_rng(seed), "best": None,
                       "best_loss": np.inf, "best_epoch": None, "stale": 0, "lr_stale": 0,
                       "rate": learning_rate, "reductions": 0, "epochs": 0, "active": True})
    history, seed_history = [], []
    best_fitted, best_selection, best_epoch, chosen_runs = None, np.inf, None, None
    for epoch in range(1, max_epochs + 1):
        for state in states:
            if not state["active"]:
                continue
            net, rate = state["net"], state["rate"]
            if effective_mode == "legacy":
                net.partial_fit(x_fit, y_fit, classes=[0, 1], sample_weight=weights)
                fit_loss = float(net.loss_)
            else:
                order = state["rng"].permutation(len(train_df))
                total_loss = 0.0
                for start in range(0, len(order), batch_rows):
                    pos = order[start:start + batch_rows]
                    x = prep.transform(features(train_df.iloc[pos], cols)).astype(np.float32)
                    w = None if weights is None else weights[pos]
                    net.batch_size = min(batch_size, len(pos))
                    net.partial_fit(x, y_fit[pos], classes=[0, 1], sample_weight=w)
                    total_loss += float(net.loss_) * len(pos)
                fit_loss = total_loss / len(train_df)
            p = probabilities(prep, net, valid_df, cols, batch_rows, x_valid)
            loss = float(move_loss(y_valid, p).mean())
            if not np.isfinite(loss) or not np.isfinite(fit_loss) or not np.isfinite(p).all():
                raise ValueError("MLP produced nonfinite losses or probabilities")
            state["epochs"] = epoch
            state["fit_loss"] = fit_loss
            if loss < state["best_loss"] - 1e-6:
                state.update(best=copy.deepcopy(net), best_loss=loss, best_epoch=epoch, best_p=p, stale=0, lr_stale=0)
            else:
                state["stale"] += 1
                state["lr_stale"] += 1
            if (lr_schedule == "plateau" and state["lr_stale"] >= lr_patience
                    and state["stale"] < patience and rate > min_learning_rate):
                state["rate"] = max(min_learning_rate, rate * lr_factor)
                set_adam_rate(net, state["rate"])
                state["reductions"] += 1
                state["lr_stale"] = 0
            state["active"] = state["stale"] < patience
            seed_history.append({"seed": state["seed"], "epoch": epoch, "log_loss_fit": fit_loss,
                                 "log_loss_valid": loss, "learning_rate": rate,
                                 "learning_rate_next": state["rate"], "stopped": not state["active"]})

        nets = [state["best"] for state in states]
        model = Pipeline([("prep", prep), ("float32", FunctionTransformer(as_float32, accept_sparse=True)),
                          ("mlp", nets[0] if len(nets) == 1 else SeedAverage(nets))])
        raw = Fitted(model, cols, predict_batch=batch_rows)
        p_mean = np.mean([state["best_p"].astype(np.float64) for state in states], axis=0)
        selection_loss = float(move_loss(y_valid, p_mean).mean())
        candidate = calibrate(raw, calibration_fit, cal_df, sample_weight=cal_weights) if calibration == "isotonic" else raw
        actual_loss = float(move_loss(y_valid, candidate.calibrator.predict(p_mean)).mean()) if candidate.calibrator is not None else selection_loss
        history.append({"epoch": epoch, "log_loss_fit": float(np.mean([s["fit_loss"] for s in states])),
                        "log_loss_valid": actual_loss, "log_loss_selection": selection_loss,
                        "active_seeds": sum(s["active"] for s in states)})
        print(f"epoch {epoch:3d}: valid {actual_loss:.5f}, {len(states)} seed(s), active {history[-1]['active_seeds']}")
        if selection_loss < best_selection - 1e-6:
            best_fitted, best_selection, best_epoch = candidate, selection_loss, epoch
            chosen_runs = [{"seed": s["seed"], "best_epoch": s["best_epoch"],
                            "log_loss_valid": s["best_loss"]} for s in states]
        if report is not None:
            # All seeds contribute, including frozen best checkpoints of stopped seeds.
            report(epoch, actual_loss)
        if not any(s["active"] for s in states):
            break

    best_fitted.history = history
    for run, state in zip(chosen_runs, states):
        run.update(epochs=state["epochs"], lr_reductions=state["reductions"], final_learning_rate=state["rate"])
    best_fitted.info.update({"epochs": len(history), "best_epoch": best_epoch, "seed_runs": chosen_runs,
                             "seeds": seed_list, "transform": transform, "mode": effective_mode,
                             "lr_schedule": lr_schedule, "fit_rows": len(train_df), "original_fit_rows": original_rows,
                             "prep_fit_rows": prep_rows, "calibration": calibration,
                             "calibration_rows": 0 if cal_df is None else len(cal_df),
                             "sampling": "weighted" if downsample_moves is not None else ("uniform" if fit_moves is not None else "none"),
                             "weighted": weights is not None, "effective_fit_weight": float(counts.sum()),
                             "downsampled": downsample_moves is not None and len(train_df) < original_rows})
    best_fitted.model.seed_history_ = seed_history
    return best_fitted


def save_artifacts(fitted, folder):
    """Per-seed selected checkpoints and learning-rate histories complement the ensemble history.csv."""
    pd.DataFrame(fitted.info["seed_runs"]).to_csv(folder / "seeds.csv", index=False)
    pd.DataFrame(fitted.model.seed_history_).to_csv(folder / "seed_history.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", choices=FEATURE_SETS, default="context")
    ap.add_argument("--hidden", type=int, nargs="+", default=[64, 32], help="units per hidden layer")
    for key in ("alpha", "learning_rate", "lr_factor", "min_learning_rate", "calibration_frac"):
        ap.add_argument("--" + key.replace("_", "-"), type=float, default=DEFAULTS[key])
    for key in ("batch_size", "max_epochs", "patience", "lr_patience", "batch_rows", "prep_moves",
                "fit_moves", "downsample_moves"):
        ap.add_argument("--" + key.replace("_", "-"), type=int, default=DEFAULTS[key])
    ap.add_argument("--transform", choices=["standard", "quantile", "minmax"], default=DEFAULTS["transform"])
    ap.add_argument("--lr-schedule", choices=["constant", "plateau"], default=DEFAULTS["lr_schedule"])
    ap.add_argument("--seeds", default=DEFAULTS["seeds"], help="distinct seeds separated by commas")
    ap.add_argument("--mode", choices=["auto", "legacy", "stream"], default=DEFAULTS["mode"])
    ap.add_argument("--calibration", choices=["none", "holdout", "isotonic"], default=DEFAULTS["calibration"])
    ap.add_argument("--max-games", type=int, default=None)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    params = {k: getattr(args, k) for k in DEFAULTS}
    params["hidden"] = "-".join(str(h) for h in args.hidden)
    if args.name is None and params != DEFAULTS:
        ap.error("new MLP variants need a separate --name to preserve the reference run")
    folder, fitted = fit_and_save(METHOD, fit, args.features, params, args.max_games, args.name)
    save_artifacts(fitted, folder)


if __name__ == "__main__":
    main()
