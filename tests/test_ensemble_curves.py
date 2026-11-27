"""Step 4: the ensemble of finished runs (ensemble.py) and the learning curves (learning_curves.py), on made-up moves."""
import importlib

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from src.common.metrics import move_loss

ensemble = importlib.import_module("src.04_data_mining.ensemble")
curves = importlib.import_module("src.04_data_mining.learning_curves")
xgb_train = importlib.import_module("src.04_data_mining.xgboost.train")


def members(n_games=600, plies=20, seed=0):
    """Moves with two signals and two 'runs': each sees one signal, so together they know more."""
    rng = np.random.default_rng(seed)
    n = n_games * plies
    a, b = rng.normal(size=n), rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-3 + a + b)))).astype(int)
    df = pd.DataFrame({"game_id": np.repeat([f"g{i:04d}" for i in range(n_games)], plies),
                       "ply": np.tile(np.arange(plies), n_games), "blunder": y})
    df["run/a"] = -3 + a + rng.normal(scale=.3, size=n)
    df["run/b"] = -3 + b + rng.normal(scale=.3, size=n)
    return df


def test_logit_is_the_inverse_of_the_sigmoid_and_safe_at_the_edges():
    p = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
    x = ensemble.logit(p)
    assert np.all(np.isfinite(x))
    assert np.allclose(1 / (1 + np.exp(-x[1:4])), p[1:4])


def test_stacking_beats_each_member_and_the_plain_mean():
    valid, test = members(), members(seed=1)
    runs = ["run/a", "run/b"]
    p_valid, p_test, weights, _ = ensemble.combine(valid, test, runs, "stack")
    p_mean = ensemble.combine(valid, test, runs, "mean")[1]
    y = test["blunder"].to_numpy()
    loss = move_loss(y, p_test).mean()
    for r in runs:
        assert loss < move_loss(y, 1 / (1 + np.exp(-test[r]))).mean()
        assert weights[r] > 0
    assert loss < move_loss(y, p_mean).mean()
    assert average_precision_score(y, p_test) > average_precision_score(y, test["run/a"])
    assert p_valid.shape == (len(valid),) and np.all((p_valid > 0) & (p_valid < 1))


def test_held_out_ensemble_scores_come_from_other_folds():
    valid = members()
    x, y, games = valid[["run/a", "run/b"]].to_numpy(), valid["blunder"].to_numpy(), valid["game_id"].to_numpy()
    out_of_fold = ensemble.cross_fitted(x, y, games)
    in_sample = ensemble.stacker(x, y).predict_proba(x)[:, 1]
    assert not np.allclose(out_of_fold, in_sample)
    # close, but the in-sample fit can only look better on the moves it was fitted on
    assert move_loss(y, in_sample).mean() <= move_loss(y, out_of_fold).mean() + 1e-9


def test_member_table_keeps_only_the_moves_every_run_predicted(tmp_path, monkeypatch):
    monkeypatch.setattr(ensemble, "RUNS_DIR", tmp_path)
    for run, plies in (("xgboost/a", [0, 1, 2]), ("neural_network/b", [1, 2, 3])):
        d = tmp_path / run
        d.mkdir(parents=True)
        pd.DataFrame({"game_id": "g1", "ply": plies, "blunder": False, "p": 0.1}).to_parquet(
            d / "predictions_valid.parquet")
    t = ensemble.member_table(["xgboost/a", "neural_network/b"], "valid")
    assert t["ply"].tolist() == [1, 2]
    assert ensemble.best_runs(["xgboost", "neural_network", "svm"]) == ["xgboost/a", "neural_network/b"]


def test_sizes_become_nested_move_counts():
    assert curves.move_counts(["0.25", "1", "all"], 600_000) == [250_000, 600_000]
    assert curves.move_counts(["2", "0.5"], 10_000_000) == [500_000, 2_000_000]


def test_a_curve_scores_every_size_on_held_out_and_fitting_moves():
    def moves(n_games, seed):
        r = np.random.default_rng(seed)
        n = n_games * 20
        a = r.normal(size=n).astype(np.float32)
        return pd.DataFrame({"game_id": np.repeat([f"g{seed}_{i:04d}" for i in range(n_games)], 20),
                             "ply": np.tile(np.arange(20), n_games), "a": a,
                             "blunder": r.random(n) < 1 / (1 + np.exp(-(-3 + 1.5 * a)))})

    fit_df, valid = moves(400, 0), moves(200, 1)
    table = curves.curve(xgb_train, fit_df, valid, ["a"], {"max_rounds": 100}, [1000, 4000, 8000])
    assert table["moves"].tolist() == [1000, 4000, 8000]
    assert {"log_loss_valid", "log_loss_fit", "pr_auc_valid", "pr_auc_fit", "iterations"} <= set(table.columns)
    # more moves, a better held-out score
    assert table["log_loss_valid"].iloc[-1] < table["log_loss_valid"].iloc[0]
    import matplotlib
    matplotlib.use("Agg")
    assert len(curves.draw_one(table, "test").axes) == 2
    assert len(curves.draw_all({"xgboost_engine": table, "random_forest_engine": table}).axes) == 2
