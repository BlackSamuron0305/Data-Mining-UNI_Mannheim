"""Neural network: a multilayer perceptron trained with Adam, early stopping on the held-out games.

Usage:  uv run python -m src.04_data_mining.neural_network.train [--features basic|context|engine] [--hidden 64 32]
            [--alpha 1e-4] [--learning-rate 1e-3] [--batch-size 1024] [--transform standard|quantile|minmax]
            [--lr-schedule constant|plateau] [--seeds 42,43,44] [--downsample-moves N] [--calibration none|isotonic]
            [--max-games N] [--name NAME]

Every epoch is scored on the held-out games and the best epoch is kept. --seeds trains one network per seed and
averages their probabilities, each network at its own best epoch. --lr-schedule plateau multiplies the learning rate
by lr_factor after lr_patience epochs without gain. --downsample-moves fits every blunder and a weighted share of the
other moves, in batches of batch_rows. --calibration isotonic keeps 20 % of the fitting games aside and maps the
network's probabilities to their blunder rates there.
"""
import argparse
import copy
import importlib

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.config import SEED
from src.common.metrics import move_loss
from ..common import (FEATURE_SETS, Fitted, calibrate, calibration_split, cap_moves, downsample, features,
                      fit_and_save, numeric_prep, target)

METHOD = "neural_network"
DEFAULTS = {"hidden": "64-32", "alpha": 1e-4, "learning_rate": 1e-3, "batch_size": 1024, "max_epochs": 100,
            "patience": 5, "transform": "standard", "lr_schedule": "constant", "lr_patience": 2, "lr_factor": 0.5,
            "min_learning_rate": 1e-6, "seeds": str(SEED), "batch_rows": 10_000, "prep_moves": 200_000,
            "downsample_moves": None, "calibration": "none", "calibration_frac": 0.2}
SPACE = {"hidden": ("cat", ["32", "64-32", "128-64", "256-128"]), "alpha": ("float", 1e-6, 1e-1, True),
         "learning_rate": ("float", 3e-4, 1e-2, True), "batch_size": ("cat", [256, 1024, 4096])}
WIDE = {"transform": ("cat", ["standard", "quantile", "minmax"]), "lr_factor": ("cat", [0.2, 0.5, 0.8])}
GRID = {"hidden": ["32", "64-32", "128-64"], "alpha": [1e-5, 1e-4, 1e-3], "batch_size": [256, 1024, 4096]}
PRUNE_WARMUP = 3


def search_space(space="paper", options=None):
    """The paper's settings; the wide search adds the scaling, and the decay factor when the schedule is plateau."""
    if options is None:
        return {**SPACE, **WIDE} if space == "wide" else dict(SPACE)
    out = dict(SPACE)
    if space == "wide":
        out["transform"] = WIDE["transform"]
        if options.get("lr_schedule") == "plateau":
            out["lr_factor"] = WIDE["lr_factor"]
    return {k: v for k, v in out.items() if k not in options}


class SeedAverage(ClassifierMixin, BaseEstimator):
    """The mean probability of networks trained with different seeds."""

    def __init__(self, networks):
        self.networks = networks

    @property
    def classes_(self):
        return self.networks[0].classes_

    def __sklearn_is_fitted__(self):
        return True

    def fit(self, x, y=None):
        """Not used: fit() below trains the networks. scikit-learn only takes an object with fit for an estimator."""
        raise TypeError("SeedAverage holds networks trained by neural_network.train.fit")

    def predict_proba(self, x):
        p = np.zeros(x.shape[0])
        for net in self.networks:
            p += net.predict_proba(x)[:, 1]
        p /= len(self.networks)
        return np.column_stack([1 - p, p])


def set_adam_rate(net, value):
    """Change Adam's learning rate without resetting its moments: MLPClassifier has no schedule for partial_fit, and
    its optimizer recomputes the step from learning_rate_init on every update."""
    optimizer = net._optimizer
    optimizer.learning_rate *= value / optimizer.learning_rate_init
    optimizer.learning_rate_init = value
    net.learning_rate_init = value


def as_float32(x):
    return x.astype(np.float32)


def fit(fit_df, valid_df, cols, hidden="64-32", alpha=1e-4, learning_rate=1e-3, batch_size=1024, max_epochs=100,
        patience=5, transform="standard", lr_schedule="constant", lr_patience=2, lr_factor=0.5,
        min_learning_rate=1e-6, seeds=str(SEED), batch_rows=10_000, prep_moves=200_000, downsample_moves=None,
        calibration="none", calibration_frac=0.2, report=None):
    cal_df = None
    if calibration == "isotonic":
        fit_df, cal_df = calibration_split(fit_df, calibration_frac)
    train_df, weights = fit_df, None
    in_batches = downsample_moves is not None
    if in_batches:
        train_df, weights = downsample(fit_df, downsample_moves)
    y_fit, y_valid = target(train_df), target(valid_df)

    prep = numeric_prep(cols, transform)
    prep.fit(features(cap_moves(fit_df, prep_moves, "ie500-mlp-prep") if in_batches else fit_df, cols))
    if not in_batches:
        x_fit = prep.transform(features(train_df, cols)).astype(np.float32)
        x_valid = prep.transform(features(valid_df, cols)).astype(np.float32)

    def valid_p(net):
        if not in_batches:
            return net.predict_proba(x_valid)[:, 1]
        return np.concatenate([net.predict_proba(as_float32(prep.transform(features(valid_df.iloc[i:i + batch_rows],
                                                                                    cols))))[:, 1]
                               for i in range(0, len(valid_df), batch_rows)])

    sizes = tuple(int(h) for h in hidden.split("-"))
    states = []
    for seed in [int(s) for s in str(seeds).split(",")]:
        net = MLPClassifier(hidden_layer_sizes=sizes, activation="relu", solver="adam", alpha=alpha,
                            learning_rate_init=learning_rate, batch_size=min(batch_size, len(train_df)),
                            shuffle=True, random_state=seed)
        states.append({"seed": seed, "net": net, "rng": np.random.default_rng(seed), "best": None,
                       "best_loss": np.inf, "best_epoch": None, "stale": 0, "lr_stale": 0, "rate": learning_rate,
                       "epochs": 0, "active": True})
    history, seed_history = [], []
    best_model, best_loss, best_epoch, chosen = None, np.inf, None, None
    for epoch in range(1, max_epochs + 1):
        for s in states:
            if not s["active"]:
                continue
            net, rate = s["net"], s["rate"]
            if in_batches:
                order = s["rng"].permutation(len(train_df))
                total = 0.0
                for start in range(0, len(order), batch_rows):
                    pos = order[start:start + batch_rows]
                    net.batch_size = min(batch_size, len(pos))
                    net.partial_fit(as_float32(prep.transform(features(train_df.iloc[pos], cols))), y_fit[pos],
                                    classes=[0, 1], sample_weight=weights[pos])
                    total += float(net.loss_) * len(pos)
                fit_loss = total / len(train_df)
            else:
                net.partial_fit(x_fit, y_fit, classes=[0, 1])
                fit_loss = float(net.loss_)
            p = valid_p(net)
            loss = float(move_loss(y_valid, p).mean())
            s.update(epochs=epoch, fit_loss=fit_loss)
            if loss < s["best_loss"] - 1e-6:
                s.update(best=copy.deepcopy(net), best_loss=loss, best_epoch=epoch, best_p=p, stale=0, lr_stale=0)
            else:
                s["stale"] += 1
                s["lr_stale"] += 1
            if (lr_schedule == "plateau" and s["lr_stale"] >= lr_patience and s["stale"] < patience
                    and rate > min_learning_rate):
                s["rate"] = max(min_learning_rate, rate * lr_factor)
                set_adam_rate(net, s["rate"])
                s["lr_stale"] = 0
            s["active"] = s["stale"] < patience
            seed_history.append({"seed": s["seed"], "epoch": epoch, "log_loss_fit": fit_loss, "log_loss_valid": loss,
                                 "learning_rate": rate, "stopped": not s["active"]})

        # the seeds' mean, each network at its best epoch so far
        loss = float(move_loss(y_valid, np.mean([s["best_p"].astype(np.float64) for s in states], axis=0)).mean())
        history.append({"epoch": epoch, "log_loss_fit": float(np.mean([s["fit_loss"] for s in states])),
                        "log_loss_valid": loss, "active_seeds": sum(s["active"] for s in states)})
        print(f"epoch {epoch:3d}: valid {loss:.5f}, {history[-1]['active_seeds']} of {len(states)} seed(s) active")
        if loss < best_loss - 1e-6:
            nets = [s["best"] for s in states]
            best_model = Pipeline([("prep", prep), ("float32", FunctionTransformer(as_float32, accept_sparse=True)),
                                   ("mlp", nets[0] if len(nets) == 1 else SeedAverage(nets))])
            best_loss, best_epoch = loss, epoch
            chosen = [{"seed": s["seed"], "best_epoch": s["best_epoch"], "log_loss_valid": s["best_loss"]}
                      for s in states]
        if report is not None:
            report(epoch, loss)
        if not any(s["active"] for s in states):
            break

    info = {"epochs": len(history), "best_epoch": best_epoch, "fit_rows": len(train_df), "seed_runs": chosen}
    fitted = Fitted(best_model, cols, info=info, history=history, predict_batch=batch_rows)
    if cal_df is not None:
        fitted = calibrate(fitted, cal_df)
    fitted.seed_history = seed_history
    return fitted


def save_artifacts(fitted, folder):
    """seeds.csv: each seed's best epoch; seed_history.csv: every seed's loss and learning rate per epoch."""
    pd.DataFrame(fitted.info["seed_runs"]).to_csv(folder / "seeds.csv", index=False)
    pd.DataFrame(fitted.seed_history).to_csv(folder / "seed_history.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", choices=FEATURE_SETS, default="context")
    ap.add_argument("--hidden", type=int, nargs="+", default=[64, 32], help="units per hidden layer")
    for key in ("alpha", "learning_rate", "lr_factor", "min_learning_rate", "calibration_frac"):
        ap.add_argument("--" + key.replace("_", "-"), type=float, default=DEFAULTS[key])
    for key in ("batch_size", "max_epochs", "patience", "lr_patience", "batch_rows", "prep_moves",
                "downsample_moves"):
        ap.add_argument("--" + key.replace("_", "-"), type=int, default=DEFAULTS[key])
    ap.add_argument("--transform", choices=["standard", "quantile", "minmax"], default=DEFAULTS["transform"])
    ap.add_argument("--lr-schedule", choices=["constant", "plateau"], default=DEFAULTS["lr_schedule"])
    ap.add_argument("--seeds", default=DEFAULTS["seeds"], help="seeds separated by commas, one network each")
    ap.add_argument("--calibration", choices=["none", "isotonic"], default=DEFAULTS["calibration"])
    ap.add_argument("--max-games", type=int, default=None)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    params = {k: getattr(args, k) for k in DEFAULTS}
    params["hidden"] = "-".join(str(h) for h in args.hidden)
    folder, fitted = fit_and_save(METHOD, fit, args.features, params, args.max_games, args.name)
    save_artifacts(fitted, folder)


if __name__ == "__main__":
    # through the package, so the saved SeedAverage and as_float32 can be loaded by other scripts
    importlib.import_module("src.04_data_mining.neural_network.train").main()
