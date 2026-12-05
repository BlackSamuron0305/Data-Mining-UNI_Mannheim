"""The hyperparameter search (tune.py) on made-up moves, with a cheap made-up method."""
import importlib
import json
import sys
import types

import numpy as np
import pandas as pd
import pytest

tune = importlib.import_module("src.04_data_mining.tuning.tune")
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


def test_wide_search_starts_with_the_starting_points(tmp_path):
    points = [{"x": 0.5}, {"x": 0.3}]
    _, table = tune.tune(FAKE, moves(), moves(seed=1), ["a", "b"], "tpe", 6, "log_loss", tmp_path / "t.csv",
                         space="wide", storage=storage(tmp_path), enqueue=points)
    first = table.sort_values("trial")["x"].head(2).tolist()
    assert first == [0.5, 0.3]


def test_wide_search_stops_trials_that_fall_behind(tmp_path):
    _, table = tune.tune(FAKE, moves(), moves(seed=1), ["a", "b"], "tpe", 30, "log_loss", tmp_path / "t.csv",
                         space="wide", storage=storage(tmp_path))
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
    points = tune.starting_points("xgboost", "engine", "engine_wide")
    assert points[0] == {k: v for k, v in xgb_train.DEFAULTS.items() if k in xgb_train.SPACE}
    assert "max_rounds" not in points[0]


def test_tuned_settings_are_the_saved_run_without_the_device(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tune, "RUNS_DIR", tmp_path)
    assert tune.tuned_settings("xgboost", "engine") == (xgb_train.DEFAULTS, "defaults")
    d = tmp_path / "xgboost" / "engine_tuned"
    d.mkdir(parents=True)
    saved = {"max_depth": 4, "gamma": 0, "device": "cuda"}
    (d / "run.json").write_text(json.dumps({"params": saved}), encoding="utf-8")
    params, source = tune.tuned_settings("xgboost", "engine")
    assert params == {**xgb_train.DEFAULTS, "max_depth": 4} and source == str(d)
    assert "gamma" in capsys.readouterr().out


def test_gradient_boosting_depth_setting():
    gb = importlib.import_module("src.04_data_mining.gradient_boosting.train")
    assert gb.depth("none") is None and gb.depth(None) is None and gb.depth("6") == 6
    m = gb.fit(moves(), moves(seed=1), ["a", "b"], max_iter=20, max_features=0.5, max_depth="4")
    assert m.model.max_depth == 4 and m.model.max_features == 0.5


@pytest.mark.parametrize("method", tune.METHODS)
def test_every_starting_point_lies_in_its_search_range(method):
    mod = tune.method_module(method)
    for space in ("paper", "wide"):
        searched = tune.space_of(mod, space)
        for point in tune.starting_points(method, "engine", "engine_wide", space):
            assert all(tune.in_range(searched[k], v) for k, v in point.items())


def test_in_range():
    assert tune.in_range(("float", 1e-3, 10.0, True), 0.5) and not tune.in_range(("float", 1e-3, 10.0, True), 0.0)
    assert not tune.in_range(("float", 0.1, 0.8, False), "sqrt") and tune.in_range(("cat", ["sqrt", "0.3"]), "sqrt")
    assert not tune.in_range(("int", 1, 5, False), True)


def test_models_with_extended_variants_have_a_wide_space():
    wide = [m for m in tune.METHODS if hasattr(tune.method_module(m), "WIDE")]
    assert wide == ["logistic_regression", "random_forest", "gradient_boosting",
                    "neural_network", "svm"]
    assert set(tune.space_of(xgb_train, "wide")) == set(xgb_train.SPACE)


def test_device_only_for_methods_that_have_one():
    assert tune.fit_options("xgboost", "cuda") == {"device": "cuda"}
    assert tune.fit_options("random_forest", None) == {}
    with pytest.raises(SystemExit):
        tune.fit_options("random_forest", "cuda")


def test_tuning_figures_from_a_search(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    plots = importlib.import_module("src.04_data_mining.tuning.plots")
    import optuna
    _, table = tune.tune(FAKE, moves(), moves(seed=1), ["a", "b"], "tpe", 20, "log_loss", tmp_path / "t.csv",
                         space="wide", storage=storage(tmp_path))
    space = {"x": ("float", 0.0, 1.0, False)}
    assert plots.history(table, "log_loss", True).axes
    assert len(plots.slices(table, space, "log_loss").axes) == 1
    study = optuna.load_study(study_name=tune.study_name(FAKE, "wide", "tpe", "log_loss"), storage=storage(tmp_path))
    assert plots.importance(study).axes


def test_study_names_match_the_runs_on_the_server():
    # the names of the searches in the optuna.db files of the runs on the server
    assert tune.study_name("random_forest", "wide", "tpe", "log_loss") == "random_forest-improved-wide-tpe-log_loss"
    assert tune.study_name("xgboost", "paper", "tpe", "log_loss") == "xgboost-paper-paper-tpe-log_loss"
