"""Learning curves: how a method's scores change with the number of fitting moves (Classification 2 and Regression:
if the held-out score still improves at the largest size, more data helps; if the fitting and held-out scores stay
apart, the model overfits; if both are poor and close, it is too simple).

Usage:  uv run python -m src.04_data_mining.learning_curves --method xgboost [--features engine]
            [--sizes 0.25 0.5 1 2 5 all] [--device cpu|cuda] [--max-games N]
        uv run python -m src.04_data_mining.learning_curves --plot        # one figure of every curve made so far

Every size is a subset of whole fitting games, and every smaller subset lies inside the larger ones. The settings are
those of the method's <features>_tuned run, else its defaults. Each size is scored on all held-out games and on up to
1M of its own fitting moves. Writes data/04_data_mining/<selection>/learning_curves/<method>_<features>.csv and
figures/; no run.json, so validate.py does not take the fits for runs.
"""
import argparse
import json
import time

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import NullFormatter

from src.config import RUNS_DIR
from src.common.metrics import scores
from src.common.plot_style import INK, PART_COLOR, WIDTH, save
from .common import FEATURE_SETS, cap_moves, columns, folds, load, target
from .tune import METHODS, fit_options, method_module

OUT = RUNS_DIR / "learning_curves"
SIZES = ["0.25", "0.5", "1", "2", "5", "all"]   # millions of fitting moves
SCORE_FIT_MOVES = 1_000_000


def settings_of(method, feature_set):
    """The settings of the method's <features>_tuned run, else its defaults, and where they come from."""
    mod = method_module(method)
    params = dict(mod.DEFAULTS)
    path = RUNS_DIR / method / f"{feature_set}_tuned" / "run.json"
    if path.exists():
        params.update(json.loads(path.read_text(encoding="utf-8"))["params"])
        params.pop("device", None)
        return params, str(path.parent)
    return params, "defaults"


def move_counts(sizes, available):
    """The sizes in moves, smallest first; 'all' and sizes beyond the available moves become all of them."""
    out = []
    for s in sizes:
        n = available if s == "all" else min(int(float(s) * 1e6), available)
        if n not in out:
            out.append(n)
    return sorted(out)


def curve(mod, fit_df, valid, cols, params, counts, options=None):
    """One row per size: the moves fitted and the scores on the held-out games and on the fitting moves."""
    options = options or {}
    y_valid = target(valid)
    rows = []
    for n in counts:
        t0 = time.time()
        part = cap_moves(fit_df, n, "ie500-learning-curve")
        m = mod.fit(part, valid, cols, **params, **options)
        seen = cap_moves(part, SCORE_FIT_MOVES, "ie500-learning-curve-score")
        on_fit = scores(target(seen), m.predict(seen))
        on_valid = scores(y_valid, m.predict(valid))
        row = {"moves": len(part), "games": part["game_id"].nunique()}
        for k in ("log_loss", "pr_auc"):
            row[f"{k}_valid"] = on_valid[k]
            row[f"{k}_fit"] = on_fit[k]
        row.update(m.info)
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        print(f"{len(part):>11,} moves: valid log loss {row['log_loss_valid']:.5f}, PR-AUC {row['pr_auc_valid']:.4f}; "
              f"fitting moves {row['log_loss_fit']:.5f}, {row['pr_auc_fit']:.4f} ({row['seconds']:.0f} s)")
    return pd.DataFrame(rows)


def draw_one(table, title):
    """Log loss and PR-AUC against the fitting moves, on the held-out games and on the fitting moves themselves."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, WIDTH / 2.8), layout="constrained")
    for ax, score, label in zip(axes, ("log_loss", "pr_auc"), ("log loss", "PR-AUC")):
        ax.plot(table["moves"], table[f"{score}_valid"], "o-", color=PART_COLOR["test"], ms=3, label="held-out games")
        ax.plot(table["moves"], table[f"{score}_fit"], "o--", color=PART_COLOR["train"], ms=3, label="fitting moves")
        log_axis(ax, table["moves"])
        ax.set_xlabel("fitting moves")
        ax.set_ylabel(label)
    axes[0].legend()
    fig.suptitle(title, color=INK)
    return fig


def log_axis(ax, moves):
    """A log x-axis of moves, labelled at the measured sizes in millions."""
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(moves, [f"{m / 1e6:.2g}M" for m in moves])


def draw_all(tables):
    """The held-out log loss and PR-AUC of every curve, one line per method and feature set; the legend below."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, WIDTH / 2.3), layout="constrained")
    for name, t in sorted(tables.items()):
        for ax, score in zip(axes, ("log_loss", "pr_auc")):
            ax.plot(t["moves"], t[f"{score}_valid"], "o-", ms=3, label=name.removesuffix("_engine").replace("_", " "))
    sizes = sorted({m for t in tables.values() for m in t["moves"]})
    for ax, label in zip(axes, ("held-out log loss", "held-out PR-AUC")):
        log_axis(ax, sizes)
        ax.set_xlabel("fitting moves")
        ax.set_ylabel(label)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=6)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=METHODS)
    ap.add_argument("--features", choices=FEATURE_SETS, default="engine")
    ap.add_argument("--sizes", nargs="+", default=SIZES, help="millions of fitting moves, or all")
    ap.add_argument("--device", default=None, help="cpu or cuda (xgboost only)")
    ap.add_argument("--max-games", type=int, default=None)
    ap.add_argument("--plot", action="store_true", help="only draw one figure of every curve made so far")
    args = ap.parse_args()

    if args.plot:
        tables = {p.stem: pd.read_csv(p) for p in sorted(OUT.glob("*.csv"))}
        if not tables:
            raise SystemExit(f"no learning curves in {OUT} yet")
        save(draw_all(tables), OUT / "figures", "learning_curves")
        print(f"{OUT / 'figures'}: learning_curves ({len(tables)} curves)")
        return
    if args.method is None:
        ap.error("--method is needed unless --plot")

    mod = method_module(args.method)
    params, source = settings_of(args.method, args.features)
    options = fit_options(args.method, args.device)
    cols = columns(args.features)
    fit_df, valid = folds(load("train", args.features, args.max_games))
    counts = move_counts(args.sizes, len(fit_df))
    print(f"{args.method} on {args.features}: settings from {source}; sizes {', '.join(f'{n:,}' for n in counts)}")
    table = curve(mod, fit_df, valid, cols, params, counts, options)
    name = f"{args.method}_{args.features}"
    OUT.mkdir(parents=True, exist_ok=True)
    table.assign(settings_from=source).to_csv(OUT / f"{name}.csv", index=False)
    save(draw_one(table, f"{args.method.replace('_', ' ')}, {args.features} features"), OUT / "figures", name)
    plt.close("all")
    print(f"{OUT}: {name}.csv, figures/{name}")


if __name__ == "__main__":
    main()
