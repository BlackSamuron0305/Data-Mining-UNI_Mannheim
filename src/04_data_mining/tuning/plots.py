"""Figures of a hyperparameter search (tune.py): how the best score improved over the trials, which settings
mattered, and the score against every setting.

Usage:  uv run python -m src.04_data_mining.tuning.plots --run xgboost/engine_tuned [--run METHOD/NAME ...]

Reads tuning.csv of each run (and optuna.db, for the importances) and writes into the run's figures/ folder:
tuning_history (the score of every trial and the best so far; stopped trials as marks at the bottom),
tuning_importance (the share of the score's variation each setting explains, fANOVA; needs optuna.db) and
tuning_slices (the score against each setting).
"""
import argparse
import importlib
import json
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter

from src.config import RUNS_DIR
from src.common.plot_style import INK, MUTED, PART_COLOR, WIDTH, save

tune = importlib.import_module("src.04_data_mining.tuning.tune")

COLOR = PART_COLOR["train"]


def objective_of(run_dir):
    """The objective of the search and whether lower is better, from run.json."""
    tuning = json.loads((run_dir / "run.json").read_text(encoding="utf-8")).get("tuning", {})
    objective = tuning.get("objective", "log_loss")
    return objective, objective in tune.LOWER_IS_BETTER, tuning


def history(table, objective, lower):
    """Every finished trial's score and the best score so far, trial by trial."""
    fig, ax = plt.subplots(figsize=(WIDTH / 2, WIDTH / 3))
    t = table.sort_values("trial")
    done = t[t["state"] == "COMPLETE"]
    ax.scatter(done["trial"], done[objective], s=8, color=COLOR, alpha=.6, label="trial")
    best = done[objective].cummin() if lower else done[objective].cummax()
    ax.step(done["trial"], best, where="post", color=INK, lw=1, label="best so far")
    stopped = t[t["state"] == "PRUNED"]
    if len(stopped):
        ax.plot(stopped["trial"], np.zeros(len(stopped)), "|", color=MUTED, ms=6,
                transform=ax.get_xaxis_transform(), label=f"stopped early ({len(stopped)})")
    ax.set_xlabel("trial")
    ax.set_ylabel(objective.replace("_", " "))
    ax.legend(loc="upper right" if lower else "lower right")
    return fig


def slices(table, space, objective):
    """The score of every finished trial against each setting of the search space; trials the tuner stopped early
    have no score and are marked at the bottom, so that one can see whether pruning favoured some settings."""
    done = table[table["state"] == "COMPLETE"]
    stopped = table[table["state"] == "PRUNED"]
    # a setting the search held fixed (a variant's option) has one value only and no panel
    keys = [k for k in space if k in done and table[k].astype(str).nunique() > 1]
    cols = min(3, len(keys))
    rows = math.ceil(len(keys) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(WIDTH, WIDTH / 3 * rows), sharey=True, squeeze=False,
                             layout="constrained")
    for ax, k in zip(axes.flat, keys):
        spec = space[k]
        x, x_stopped = done[k], stopped[k]
        if spec[0] == "cat":
            names = [str(v) for v in spec[1]]
            x = pd.Categorical(x.astype(str), categories=names).codes
            x_stopped = pd.Categorical(x_stopped.astype(str), categories=names).codes
            ax.set_xticks(range(len(spec[1])), names)
        ax.scatter(x, done[objective], s=8, color=COLOR, alpha=.6)
        if len(stopped):
            ax.plot(x_stopped, np.full(len(stopped), 0.02), "|", color=MUTED, ms=7,
                    transform=ax.get_xaxis_transform())
        if spec[0] != "cat" and spec[3]:
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(k.replace("_", " "))
    for ax in axes.flat[len(keys):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(objective.replace("_", " "))
    if len(stopped):
        fig.suptitle(f"| at the bottom: {len(stopped)} trials stopped early", color=MUTED, fontsize=7)
    return fig


def importance(study):
    """The share of the score's variation that each setting explains (Optuna's fANOVA)."""
    import optuna

    shares = optuna.importance.get_param_importances(study)
    names = list(shares)[::-1]
    fig, ax = plt.subplots(figsize=(WIDTH / 2, 0.25 * len(names) + 0.6))
    ax.barh([n.replace("_", " ") for n in names], [shares[n] for n in names], color=COLOR)
    ax.set_xlabel("share of the variation in the score")
    ax.grid(axis="y", visible=False)
    return fig


def load_study(run_dir, method, tuning):
    """The search kept in optuna.db, if there is one with enough finished trials."""
    import optuna

    db = run_dir / "optuna.db"
    if not db.exists():
        return None
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = f"sqlite:///{db.resolve().as_posix()}"
    name = tune.study_name(method, tuning.get("space", "paper"), tuning.get("sampler", "tpe"),
                           tuning.get("objective", "log_loss"))
    if name not in optuna.get_all_study_names(storage):
        return None
    study = optuna.load_study(study_name=name, storage=storage)
    finished = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if len(finished) < 3 or not study.best_trial.params:
        return None
    return study


def draw(run):
    """All tuning figures of one run, e.g. 'xgboost/engine_tuned'."""
    method = run.split("/")[0]
    run_dir = RUNS_DIR / run
    if not json.loads((run_dir / "run.json").read_text(encoding="utf-8")).get("tuning"):
        # e.g. decision_tree.train's own depth table: no search of tune.py
        return run_dir, []
    table = pd.read_csv(run_dir / "tuning.csv")
    if "state" not in table:
        # a tuning.csv without states: every row without an error is a finished trial
        table["state"] = "COMPLETE"
        if "error" in table:
            table.loc[table["error"].notna(), "state"] = "FAIL"
    objective, lower, tuning = objective_of(run_dir)
    folder = run_dir / "figures"
    made = []
    fig = history(table, objective, lower)
    save(fig, folder, "tuning_history")
    made.append("tuning_history")
    fig = slices(table, tune.space_of(tune.method_module(method), tuning.get("space", "paper")), objective)
    save(fig, folder, "tuning_slices")
    made.append("tuning_slices")
    study = load_study(run_dir, method, tuning)
    if study is not None:
        fig = importance(study)
        save(fig, folder, "tuning_importance")
        made.append("tuning_importance")
    plt.close("all")
    return folder, made


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, metavar="METHOD/NAME",
                    help="a tuned run, e.g. xgboost/engine_tuned; give it several times for several runs")
    args = ap.parse_args()
    for run in args.run:
        folder, made = draw(run)
        print(f"{folder}: {', '.join(made) or 'skipped, no search of tune.py'}")


if __name__ == "__main__":
    main()
