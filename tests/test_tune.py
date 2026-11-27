"""Step 4: the hyperparameter search (tune.py) on made-up moves, with a cheap made-up method."""
import importlib
import sys
import types

import numpy as np
import pandas as pd
import pytest

tune = importlib.import_module("src.04_data_mining.tune")
xgb_train = importlib.import_module("src.04_data_mining.xgboost.train")

FAKE = "fake_method"


class Constant:
    """A 'model' whose blunder probability is best when x is near 0.2."""

    def __init__(self, x, rate):
        self.x = x
        self.rate = rate
        self.info = {"x_seen": round(x, 3)}

    def predict(self, df):
        signal = df["a"].to_numpy() * (1 - abs(self.x - 0.2))
        logit = np.log(self.rate / (1 - self.rate)) + signal
        return 1 / (1 + np.exp(-logit))


def fake_fit(fit_df, valid_df, cols, x=0.5, report=None):
    if report is not None:
        for step in range(1, 11):
            report(step, (x - 0.2) ** 2 + 1 / step)
    return Constant(x, fit_df["blunder"].mean())


@pytest.fixture(autouse=True)
def fake_method():
    mod = types.ModuleType(f"src.04_data_mining.{FAKE}.train")
    mod.fit = fake_fit
    mod.DEFAULTS = {"x": 0.5}
    mod.SPACE = {"x": ("float", 0.0, 1.0, False)}
    mod.GRID = {"x": [0.1, 0.5]}
    sys.modules[mod.__name__] = mod
    yield mod
    del sys.modules[mod.__name__]


def moves(n_games=200, plies=20, seed=0):
    rng = np.random.default_rng(seed)
    n = n_games * plies
    a = rng.normal(size=n)
    y = rng.random(n) < 0.06 * np.exp(a) / np.exp(a).mean()
    return pd.DataFrame({"game_id": np.repeat([f"g{i:04d}" for i in range(n_games)], plies),
                         "ply": np.tile(np.arange(plies), n_games), "blunder": y,
                         "a": a.astype(np.float32), "b": rng.normal(size=n).astype(np.float32)})


def storage(tmp_path):
    return f"sqlite:///{(tmp_path / 'optuna.db').resolve().as_posix()}"


def test_paper_search_runs_every_trial_without_pruning(tmp_path):
    best, table = tune.tune(FAKE, moves(), moves(seed=1), ["a", "b"], "tpe", 8, "log_loss", tmp_path / "t.csv",
                            storage=storage(tmp_path), enqueue=[{"x": 0.5}])
    assert len(table) == 8 and (table["state"] == "COMPLETE").all()
    assert set(best) == {"x"}
    # the paper's search starts at random, not at the starting points
    assert table.loc[table["trial"] == 0, "x"].item() != 0.5
    assert {"log_loss", "pr_auc", "seconds", "x_seen"} <= set(table.columns)
    assert pd.read_csv(tmp_path / "t.csv").shape[0] == 8


def test_improved_search_starts_with_the_starting_points(tmp_path):
    points = [{"x": 0.5}, {"x": 0.3}]
    _, table = tune.tune(FAKE, moves(), moves(seed=1), ["a", "b"], "tpe", 6, "log_loss", tmp_path / "t.csv",
                         search="improved", storage=storage(tmp_path), enqueue=points)
    first = table.sort_values("trial")["x"].head(2).tolist()
    assert first == [0.5, 0.3]


def test_improved_search_stops_trials_that_fall_behind(tmp_path):
    _, table = tune.tune(FAKE, moves(), moves(seed=1), ["a", "b"], "tpe", 30, "log_loss", tmp_path / "t.csv",
                         search="improved", storage=storage(tmp_path))
    assert (table["state"] == "PRUNED").any()
    done = table[table["state"] == "COMPLETE"]
    # stopped trials lie further from the best x than the finished ones, on average
    stopped = table[table["state"] == "PRUNED"]
    assert (stopped["x"] - 0.2).abs().mean() > (done["x"] - 0.2).abs().mean()


def test_a_stopped_search_continues_where_it_was(tmp_path):
    args = (FAKE, moves(), moves(seed=1), ["a", "b"], "tpe")
    tune.tune(*args, 5, "log_loss", tmp_path / "t.csv", storage=storage(tmp_path))
    _, table = tune.tune(*args, 9, "log_loss", tmp_path / "t.csv", storage=storage(tmp_path))
    assert sorted(table["trial"]) == list(range(9))
    # asking again for the same number of trials runs none
    _, again = tune.tune(*args, 9, "log_loss", tmp_path / "t.csv", storage=storage(tmp_path))
    assert len(again) == 9


def test_starting_points_are_the_defaults_inside_the_search_space():
    points = tune.starting_points("xgboost", "engine", "engine_v2")
    assert points[0] == {k: v for k, v in xgb_train.DEFAULTS.items() if k in xgb_train.SPACE}
    assert "max_rounds" not in points[0]


def test_xgboost_reports_its_best_held_out_loss_every_50_rounds():
    calls = []
    fit_df, valid = moves(), moves(seed=1)
    m = xgb_train.fit(fit_df, valid, ["a", "b"], max_rounds=160, learning_rate=0.05,
                      report=lambda step, value: calls.append((step, value)))
    steps = [s for s, _ in calls]
    values = [v for _, v in calls]
    assert steps == [50, 100, 150][:len(steps)] and steps
    assert values == sorted(values, reverse=True)
    # the saved model carries no callback
    assert m.model.get_params()["callbacks"] is None
    assert np.all((m.predict(valid) > 0) & (m.predict(valid) < 1))


def test_refit_at_a_lower_learning_rate_allows_more_rounds():
    best = {"learning_rate": 0.1, "max_rounds": 3000, "min_child_weight": 10.0, "max_depth": 6}
    params = tune.refit_settings(best, xgb_train, lr_factor=0.5)
    assert params["learning_rate"] == pytest.approx(0.05)
    assert params["max_rounds"] == 6000
    assert params["min_child_weight"] == 10.0 and params["max_depth"] == 6
    assert best["learning_rate"] == 0.1          # the search's settings stay as they were


def test_count_settings_scale_and_keep_their_type():
    gb = importlib.import_module("src.04_data_mining.gradient_boosting.train")
    params = tune.refit_settings({"min_samples_leaf": 200, "learning_rate": 0.1}, gb, count_factor=4.2)
    assert params["min_samples_leaf"] == 840 and type(params["min_samples_leaf"]) is int
    params = tune.refit_settings({"min_child_weight": 10.0}, xgb_train, count_factor=2.5)
    assert params["min_child_weight"] == pytest.approx(25.0)
    # a method without COUNTS is left alone
    nb = importlib.import_module("src.04_data_mining.naive_bayes.train")
    assert tune.refit_settings({"var_smoothing": 0.01}, nb, count_factor=9) == {"var_smoothing": 0.01}


def test_device_only_for_methods_that_have_one():
    assert tune.fit_options("xgboost", "cuda") == {"device": "cuda"}
    assert tune.fit_options("random_forest", None) == {}
    with pytest.raises(SystemExit):
        tune.fit_options("random_forest", "cuda")


def test_tuning_figures_from_a_search(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    plots = importlib.import_module("src.04_data_mining.tuning_plots")
    import optuna
    _, table = tune.tune(FAKE, moves(), moves(seed=1), ["a", "b"], "tpe", 20, "log_loss", tmp_path / "t.csv",
                         search="improved", storage=storage(tmp_path))
    space = {"x": ("float", 0.0, 1.0, False)}
    assert plots.history(table, "log_loss", True).axes
    assert len(plots.slices(table, space, "log_loss").axes) == 1
    study = optuna.load_study(study_name=f"{FAKE}-improved-tpe-log_loss", storage=storage(tmp_path))
    assert plots.importance(study).axes
