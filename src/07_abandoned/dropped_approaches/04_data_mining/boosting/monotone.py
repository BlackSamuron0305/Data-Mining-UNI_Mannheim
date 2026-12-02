"""Dropped: monotone constraints in both boosting models. Worse: a direction true on average fails in some splits.

The 12 constrained features and the check behind them (rank correlation by decile and speed); the two fit hooks are
at the end of the file.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import RUNS_DIR, TARGET
from src.common.plot_style import INK, MUTED, WIDTH, save

MONOTONE = {
    "sf_share_blunder": 1,        # share of the legal moves that lose a lot: a harder position
    "sf_gap_2": 1,                # the best move stands out from the second: only one move holds
    "sf_n_close": -1,             # moves close to the best: many ways to stay safe
    "own_loss_recent": 1,
    "own_loss_mean": 1,
    "own_loss_max": 1,
    "own_inaccuracies": 1,
    "own_mistakes": 1,
    "opp_loss_recent": 1,
    "opp_mistakes": 1,
    "own_moves_since_error": -1,  # a calm stretch since the player's last error
    "mover_elo": -1,
}
# qualify by the numbers, but left free on purpose (see above)
TIME = ("clock", "clock_rel", "clock_diff", "own_last_spent", "own_spent_recent", "opp_last_spent")
DECILES = 10
MIN_STEPS = 8 / 9


def constraints(cols):
    """The constraints of the given feature columns, as {column: +1 or -1}."""
    return {c: MONOTONE[c] for c in cols if c in MONOTONE}


def decile_rates(x, y):
    """The blunder rate in each decile of x (ties split by order), lowest decile first."""
    ok = ~np.isnan(x)
    rank = pd.Series(x[ok]).rank(method="first")
    q = pd.qcut(rank, DECILES, labels=False).to_numpy()
    return pd.Series(y[ok]).groupby(q).mean().to_numpy()


def directions(df, cols, by="speed"):
    """One row per numeric feature: its rank correlation with blunders, the share of the steps between deciles that
    go the same way, whether the sign is the same in every group of `by`, and whether it qualifies."""
    y = df[TARGET].to_numpy(dtype=float)
    rows = []
    for c in cols:
        x = df[c].to_numpy(dtype=float)
        ok = ~np.isnan(x)
        if np.unique(x[ok]).size < DECILES:
            continue
        rho = spearmanr(x[ok], y[ok]).statistic
        steps = np.sign(np.diff(decile_rates(x, y)))
        agree = float(np.mean(steps == np.sign(rho)))
        signs = set()
        for _, g in df[ok].groupby(by, observed=True):
            signs.add(np.sign(spearmanr(g[c].to_numpy(dtype=float), g[TARGET].to_numpy(dtype=float)).statistic))
        same = len(signs) == 1
        rows.append({"feature": c, "spearman": rho, "steps_agreeing": agree, "same_sign_in_every_speed": same,
                     "qualifies": bool(agree >= MIN_STEPS - 1e-9 and same), "direction": int(np.sign(rho)),
                     "constrained": MONOTONE.get(c, 0), "left_free_on_purpose": c in TIME})
    return pd.DataFrame(rows).sort_values("spearman").reset_index(drop=True)


def decile_figure(df, features, by="speed"):
    """The blunder rate by decile of each feature, one line per group of `by`: the evidence for each direction."""
    cols = 3
    rows = int(np.ceil(len(features) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(WIDTH, WIDTH / 3.4 * rows), squeeze=False, sharex=True,
                             layout="constrained")
    groups = list(df.groupby(by, observed=True))
    for ax, c in zip(axes.flat, features):
        for name, g in groups:
            ax.plot(range(1, DECILES + 1), 100 * decile_rates(g[c].to_numpy(dtype=float),
                                                               g[TARGET].to_numpy(dtype=float)), lw=1, label=name)
        sign = MONOTONE.get(c)
        mark = {1: " (+)", -1: " (−)"}.get(sign, " (free)")
        ax.set_title(c.replace("_", " ") + mark, loc="left", color=MUTED if sign is None else INK)
    for ax in axes.flat[len(features):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("decile")
    for ax in axes[:, 0]:
        ax.set_ylabel("blunders (%)")
    axes.flat[0].legend(fontsize=6)
    return fig


def main():
    import importlib

    common = importlib.import_module("src.04_data_mining.common")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", choices=["context", "engine"], default="engine")
    ap.add_argument("--max-games", type=int, default=20000)
    args = ap.parse_args()

    cols = [c for c in common.columns(args.features) if c not in common.CATEGORICAL]
    df, _ = common.folds(common.load("train", cols + ["speed"], args.max_games))
    table = directions(df, cols)
    out = RUNS_DIR / "monotone"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "directions.csv", index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    q = table[table["qualifies"]]
    missing = sorted(set(q["feature"]) - set(MONOTONE) - set(TIME))
    wrong = sorted(set(MONOTONE) & set(table["feature"]) - set(q["feature"]))
    flipped = sorted(r.feature for r in q.itertuples() if r.feature in MONOTONE and r.direction != MONOTONE[r.feature])
    print(f"qualify but not constrained: {missing or 'none'}; constrained but do not qualify: {wrong or 'none'}; "
          f"constrained the other way: {flipped or 'none'}")
    shown = [c for c in table["feature"] if c in MONOTONE or c in TIME]
    save(decile_figure(df, shown), out / "figures", "monotone_deciles")
    plt.close("all")
    print(f"{out}: directions.csv, figures/monotone_deciles")


if __name__ == "__main__":
    main()


# How the boosting models took the constraints (fit(..., monotone=True)):
#
# gradient_boosting/train.py, a {column: sign} dict:
#     m = HistGradientBoostingClassifier(..., monotonic_cst=constraints(cols) if monotone else None, ...)
#
# xgboost/train.py, one entry per column in the columns' order (XGBoost keeps a name-keyed dict only until the
# fit ends):
#     signs = constraints(cols)
#     m = XGBClassifier(..., monotone_constraints=tuple(signs.get(c, 0) for c in cols) if monotone else None, ...)
