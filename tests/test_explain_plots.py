"""The figures that explain the results: paired differences (05_evaluation/figures.py) and the stopped trials in the
tuning slices (tuning_plots.py)."""
import importlib

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

figures = importlib.import_module("src.05_evaluation.figures")
plots = importlib.import_module("src.04_data_mining.tuning_plots")


def test_figures_draw(tmp_path):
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
