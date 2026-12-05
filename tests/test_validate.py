"""Step 5: which runs validate.py draws, and its stop when two selections have other test games."""
import importlib

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

validate = importlib.import_module("src.05_evaluation.validate")
figures = importlib.import_module("src.05_evaluation.figures")


def test_ablation_runs_are_not_drawn_as_a_method():
    valid_loss = pd.Series({"bucket_rate/month": 0.20, "ablation/xgboost_engine_all": 0.150,
                            "xgboost/engine_tuned": 0.155, "xgboost/context": 0.160, "naive_bayes/engine": 0.18})
    drawn = validate.chosen(valid_loss, "bucket_rate/month", 6)
    assert drawn == ["bucket_rate/month", "xgboost/engine_tuned", "naive_bayes/engine"]


def test_ablation_runs_are_left_out_of_the_paired_differences(tmp_path, monkeypatch):
    rows = []
    for run, d in (("xgboost/context", 0.002), ("ablation/xgboost_engine_all", -0.001), ("bucket_rate/month", 0.05)):
        for score in ("log_loss", "pr_auc"):
            rows.append({"run": run, "reference": "ref", "score": score, "difference": d, "lo": d - .001,
                         "hi": d + .001, "share_better": .5, "part": "valid"})
    drawn = []
    monkeypatch.setattr(figures, "save", lambda fig, folder, name: drawn.append(fig))
    figures.differences(pd.DataFrame(rows), "ref", tmp_path)
    labels = [t.get_text() for t in drawn[0].axes[0].get_yticklabels()]
    assert labels == ["xgboost/context"]


def games_csv(folder, test_ids):
    folder.mkdir(parents=True)
    pd.DataFrame({"game_id": ["a", "b"] + test_ids, "split": ["train", "train"] + ["test"] * len(test_ids)}).to_csv(
        folder / "games.csv", index=False)


def test_two_selections_with_other_test_games_are_not_compared(tmp_path, monkeypatch):
    games_csv(tmp_path / "stratified", ["t1", "t2", "t3"])
    games_csv(tmp_path / "other", ["t1", "t2", "t4"])
    monkeypatch.setattr(validate, "SELECTION_ROOT", tmp_path)
    monkeypatch.setattr(validate, "SELECTION_DIR", tmp_path / "stratified")
    with pytest.raises(ValueError, match="other test games"):
        validate.other_runs(["other"])
