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
    study = optuna.load_study(study_name=tune.study_name(FAKE, "improved", "paper", "tpe", "log_loss"), storage=storage(tmp_path))
    assert plots.importance(study).axes


def test_wide_space_adds_the_wide_settings_and_starts_from_values_that_change_nothing():
    space = tune.space_of(xgb_train, "wide")
    assert {"gamma", "max_delta_step", "reg_alpha", "grow_policy", "max_leaves"} <= set(space)
    assert set(tune.space_of(xgb_train, "paper")) == set(xgb_train.SPACE)
    start = tune.starting_points("xgboost", "engine", "engine_v2", "wide")[0]
    # gamma 0 cannot sit on its log scale, so the sampler picks it; the other defaults are tried as they are
    assert "gamma" not in start and start["grow_policy"] == "depthwise" and start["learning_rate"] == 0.1


@pytest.mark.parametrize("method", tune.METHODS)
def test_every_starting_point_lies_in_its_search_range(method):
    mod = tune.method_module(method)
    for space in ("paper", "wide"):
        searched = tune.space_of(mod, space)
        for point in tune.starting_points(method, "engine", "engine_v2", space):
            assert all(tune.in_range(searched[k], v) for k, v in point.items())


def test_in_range():
    assert tune.in_range(("float", 1e-3, 10.0, True), 0.5) and not tune.in_range(("float", 1e-3, 10.0, True), 0.0)
    assert not tune.in_range(("float", 0.1, 0.8, False), "sqrt") and tune.in_range(("cat", ["sqrt", "0.3"]), "sqrt")
    assert not tune.in_range(("int", 1, 5, False), True)


def test_wide_settings_at_their_defaults_fit_the_same_model_as_before():
    fit_df, valid = moves(), moves(seed=1)
    plain = xgb_train.fit(fit_df, valid, ["a", "b"], max_rounds=60)
    wide = xgb_train.fit(fit_df, valid, ["a", "b"], max_rounds=60, gamma=0.0, max_delta_step=0.0, reg_alpha=0.0,
                         grow_policy="depthwise", max_leaves=37)   # max_leaves only counts with lossguide
    assert np.allclose(plain.predict(valid), wide.predict(valid))


def test_gradient_boosting_depth_setting():
    gb = importlib.import_module("src.04_data_mining.gradient_boosting.train")
    assert gb.depth("none") is None and gb.depth(None) is None and gb.depth("6") == 6
    m = gb.fit(moves(), moves(seed=1), ["a", "b"], max_iter=20, max_features=0.5, max_depth="4")
    assert m.model.max_depth == 4 and m.model.max_features == 0.5


def monotone_moves(seed=0):
    """Moves whose risk rises and then falls with sf_share_blunder, so that a free model bends."""
    rng = np.random.default_rng(seed)
    n = 20000
    share = rng.random(n)
    logit = -3 + 3 * np.sin(np.pi * share)
    df = moves(n_games=1000, plies=20, seed=seed)
    df["sf_share_blunder"] = share.astype(np.float32)
    df["blunder"] = rng.random(n) < 1 / (1 + np.exp(-logit))
    return df


@pytest.mark.parametrize("method", ["xgboost", "gradient_boosting"])
def test_monotone_constraints_hold(method):
    mod = importlib.import_module(f"src.04_data_mining.{method}.train")
    cols = ["sf_share_blunder", "b"]
    rounds = {"max_rounds": 200} if method == "xgboost" else {"max_iter": 200}
    grid = pd.DataFrame({"sf_share_blunder": np.linspace(0, 1, 50, dtype=np.float32),
                         "b": np.zeros(50, dtype=np.float32)})
    free = mod.fit(monotone_moves(), monotone_moves(1), cols, **rounds).predict(grid)
    tied = mod.fit(monotone_moves(), monotone_moves(1), cols, monotone=True, **rounds).predict(grid)
    assert np.any(np.diff(free) < -1e-6)                 # without constraints the risk falls again at the top
    assert np.all(np.diff(tied) >= -1e-9)                # with them it never falls


def test_monotone_only_for_the_boosting_models():
    assert tune.fit_options("xgboost", None, True) == {"monotone": True}
    with pytest.raises(SystemExit):
        tune.fit_options("random_forest", None, True)


def test_search_settings_are_the_search_s_not_the_refit_s(tmp_path):
    import json
    run = tmp_path / "run.json"
    run.write_text(json.dumps({"params": {"learning_rate": 0.05, "min_child_weight": 170.0},
                               "tuning": {"best_of_search": {"learning_rate": 0.1, "min_child_weight": 10.0}}}))
    assert tune.search_settings(run) == {"learning_rate": 0.1, "min_child_weight": 10.0}
    run.write_text(json.dumps({"params": {"learning_rate": 0.1}}))          # a paper run: only its params
    assert tune.search_settings(run) == {"learning_rate": 0.1}
