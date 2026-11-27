"""The figures and checks that explain the changes: monotone directions (monotone.py), paired differences
(05_evaluation/figures.py) and stopped trials in the tuning slices (tuning_plots.py)."""
import importlib

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

monotone = importlib.import_module("src.04_data_mining.monotone")
figures = importlib.import_module("src.05_evaluation.figures")
plots = importlib.import_module("src.04_data_mining.tuning_plots")


def moves(n=40000, seed=0):
    rng = np.random.default_rng(seed)
    up, down, bump = rng.random(n), rng.random(n), rng.random(n)
    logit = -3 + 1.5 * up - 1.5 * down + 3 * np.sin(np.pi * bump)
    return pd.DataFrame({"speed": rng.choice(["bullet", "blitz"], n), "up": up, "down": down, "bump": bump,
                         "few": rng.integers(0, 3, n).astype(float),
                         "blunder": rng.random(n) < 1 / (1 + np.exp(-logit))})


def test_directions_find_the_monotone_features_and_reject_the_bump():
    t = monotone.directions(moves(), ["up", "down", "bump", "few"]).set_index("feature")
    assert t.loc["up", "qualifies"] and t.loc["up", "direction"] == 1
    assert t.loc["down", "qualifies"] and t.loc["down", "direction"] == -1
    assert not t.loc["bump", "qualifies"]
    assert "few" not in t.index                     # too few distinct values for deciles


def test_decile_rates_rise_with_a_rising_feature():
    df = moves()
    rates = monotone.decile_rates(df["up"].to_numpy(), df["blunder"].to_numpy(dtype=float))
    assert len(rates) == monotone.DECILES and rates[-1] > rates[0]


def test_the_monotone_list_only_names_numeric_features_in_one_direction():
    assert set(monotone.MONOTONE.values()) <= {-1, 1}
    assert not set(monotone.MONOTONE) & set(monotone.TIME)
    assert monotone.constraints(["mover_elo", "speed", "clock"]) == {"mover_elo": -1}


def test_figures_draw(tmp_path):
    df = moves()
    fig = monotone.decile_figure(df, ["up", "down", "bump"])
    assert sum(ax.get_visible() for ax in fig.axes) == 3
    diff = pd.DataFrame([
        {"run": r, "reference": "ref", "score": s, "difference": d, "lo": d - .001, "hi": d + .001,
         "share_better": .5, "part": part}
        for part in ("valid", "test") for r, d in (("a", .002), ("b", -.003)) for s in ("log_loss", "pr_auc")])
    figures.differences(diff, "ref", tmp_path)
    assert (tmp_path / "paired_differences.png").exists()
    table = pd.DataFrame({"trial": range(6), "state": ["COMPLETE"] * 4 + ["PRUNED"] * 2,
                          "x": [.1, .2, .3, .4, .5, .6], "log_loss": [.2, .19, .18, .185, np.nan, np.nan]})
    fig = plots.slices(table, {"x": ("float", 0.0, 1.0, False)}, "log_loss")
    assert "2 trials stopped early" in fig._suptitle.get_text()
