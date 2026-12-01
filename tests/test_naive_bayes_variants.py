"""Naive Bayes variants on artificial games; no monthly chess data is read."""
import importlib
import json
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import Pipeline

common = importlib.import_module("src.04_data_mining.common")
nb = importlib.import_module("src.04_data_mining.naive_bayes.train")
tune = importlib.import_module("src.04_data_mining.tune")


def moves(seed=0, n=4000, periodic=False):
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.2
    a = rng.normal(loc=np.where(y, 1.5, 0), scale=1, size=n)
    if periodic:
        a = rng.uniform(-np.pi, np.pi, size=n)
        y = rng.random(n) < np.where(np.sin(4 * a) > 0.5, 0.75, 0.05)
    return pd.DataFrame({
        "game_id": [f"g{seed}_{i // 20:04d}" for i in range(n)], "ply": np.arange(n) % 20,
        "fold": "train", "bucket": 0, "a": a, "noise": rng.normal(size=n), "blunder": y,
    })


def test_gaussian_default_matches_the_previous_reference():
    train, valid = moves(), moves(seed=1)
    cols = ["a", "noise"]
    old = Pipeline([("prep", common.numeric_prep(cols, common.scaler("quantile"))),
                    ("nb", GaussianNB(var_smoothing=1e-2))]).fit(train[cols], train["blunder"])
    new = nb.fit(train, valid, cols)
    np.testing.assert_allclose(new.predict(valid), old.predict_proba(valid[cols])[:, 1])
    assert new.columns == cols and new.calibrator is None


def test_discretisation_learns_a_periodic_pattern():
    train, valid = moves(periodic=True), moves(seed=1, periodic=True)
    gaussian = nb.fit(train, valid, ["a"], transform="standard")
    discrete = nb.fit(train, valid, ["a"], variant="discrete", n_bins=30)
    loss = lambda m: float(nb.move_loss(valid["blunder"], m.predict(valid)).mean())
    assert loss(discrete) < loss(gaussian) - 0.1


def test_discrete_codes_reserve_missing_unknown_and_binary_values():
    train = pd.DataFrame({"clock": np.arange(40, dtype=float), "binary": [0, 1] * 20,
                          "speed": pd.Categorical(["blitz", "bullet"] * 20)})
    prep = nb.DiscreteFeatures(5).fit(train)
    test = pd.DataFrame({"clock": [np.nan, -10, 100], "binary": [np.nan, 0, 1],
                         "speed": [None, "rapid", "blitz"]})
    x = prep.transform(test)
    assert x[0].tolist() == [0, 0, 0]
    assert x[1, 1] == 2 and x[2, 1] == 3
    assert x[1, 2] == 1 and x[2, 2] >= 2
    assert np.all(x >= 0) and np.all(x < prep.min_categories_)
    assert prep.get_feature_names_out().tolist() == list(train.columns)


def test_all_missing_numeric_feature_can_handle_a_new_value():
    prep = nb.DiscreteFeatures(5).fit(pd.DataFrame({"missing": [np.nan] * 20}))
    assert prep.transform(pd.DataFrame({"missing": [np.nan, 3.0]})).ravel().tolist() == [0, 1]
    assert prep.min_categories_.tolist() == [2]


def test_discrete_features_accept_nullable_pandas_numbers():
    frame = pd.DataFrame({"clock": pd.Series([2.0, 3.0, None], dtype="Float32"),
                          "binary": pd.Series([0, 1, None], dtype="Int64")})
    prep = nb.DiscreteFeatures(2).fit(frame)
    codes = prep.transform(frame)
    assert codes[2].tolist() == [0, 0]
    assert np.all(codes >= 0) and np.all(codes < prep.min_categories_)


def test_bin_edges_use_observed_fitting_values_and_weights():
    train = pd.DataFrame({"clock": [1.0, 2, 3, 4, 5, 6, np.nan]})
    weights = np.array([1, 1, 1, 10, 10, 10, 100], dtype=float)
    prep = nb.DiscreteFeatures(2).fit(train, sample_weight=weights)
    before = prep.binners_["clock"].bin_edges_[0].copy()
    assert before[0] == 1 and before[-1] == 6 and before[1] >= 4
    prep.transform(pd.DataFrame({"clock": [-1000, np.nan, 1000]}))
    np.testing.assert_array_equal(prep.binners_["clock"].bin_edges_[0], before)


def test_laplace_smoothing_handles_values_a_class_never_saw():
    train = moves(n=1200)
    train["speed"] = pd.Categorical(np.where(train["blunder"], "bullet", "blitz"))
    m = nb.fit(train, None, ["speed"], variant="discrete", alpha=1)
    valid = train.iloc[:10].assign(speed=lambda d: pd.Categorical(["rapid"] * len(d)))
    p = m.predict(valid)
    assert np.isfinite(p).all() and np.all((p > 0) & (p < 1))
    assert np.isfinite(m.model["nb"].feature_log_prob_[0]).all()


def test_forward_selection_reduces_duplicate_evidence():
    train, valid = moves(n=6000), moves(seed=1, n=4000)
    for df in (train, valid):
        df["duplicate"] = df["a"]
    cols = ["a", "duplicate", "noise"]
    full = nb.fit(train, valid, cols, transform="standard", var_smoothing=1e-3)
    selected = nb.fit(train, valid, cols, transform="standard", var_smoothing=1e-3, select_features=True,
                      selection_min_gain=0.005)
    assert selected.columns == ["a"]
    assert selected.history[0]["kept"] and not selected.history[-1]["kept"]
    assert nb.move_loss(valid["blunder"], selected.predict(valid)).mean() < nb.move_loss(
        valid["blunder"], full.predict(valid)).mean()


@pytest.mark.parametrize("variant", nb.VARIANTS)
def test_selection_can_choose_a_categorical_feature(variant):
    train, valid = moves(n=2000), moves(seed=1, n=1500)
    for df in (train, valid):
        df["speed"] = pd.Categorical(np.where(df["blunder"], "bullet", "blitz"))
    m = nb.fit(train, valid, ["noise", "speed"], variant=variant, select_features=True,
               selection_max_features=1)
    assert m.columns == ["speed"] and np.isfinite(m.predict(valid)).all()


def test_selection_keeps_numeric_missing_indicators_together():
    train = moves(n=1200)
    train.loc[0, "a"] = np.nan
    cols = ["a", "noise"]
    prep = nb.preprocessing("gaussian", cols, "standard", 20).fit(train[cols])
    groups = nb.feature_groups(prep, cols, "gaussian")
    assert len(groups["a"]) == 2 and len(groups["noise"]) == 1
    assert set(groups["a"]) | set(groups["noise"]) == set(range(len(prep.get_feature_names_out())))


@pytest.mark.parametrize("variant", nb.VARIANTS)
def test_fit_preserves_input_frames_and_rows(variant):
    train, valid = moves(n=1200), moves(seed=1, n=600)
    before = train.copy(deep=True)
    m = nb.fit(train, valid, ["a", "noise"], variant=variant, select_features=True)
    assert len(m.predict(valid)) == len(valid)
    pd.testing.assert_frame_equal(train, before)


def test_discrete_counts_match_weighted_class_totals_in_batches():
    train = moves(n=4000)
    sample, weights = common.downsample(train, 1800)
    m = nb.fit(sample, None, ["a", "noise"], variant="discrete", sample_weight=weights, batch_rows=127)
    assert isinstance(m.model["nb"], CategoricalNB)
    assert np.exp(m.model["nb"].class_log_prior_[1]) == pytest.approx(train["blunder"].mean())
    np.testing.assert_allclose(m.model["nb"].class_count_, [(~train["blunder"]).sum(), train["blunder"].sum()])


@pytest.mark.parametrize("variant", nb.VARIANTS)
def test_holdout_and_isotonic_use_identical_underlying_fits(variant):
    train, valid = moves(), moves(seed=1)
    options = {"variant": variant, "select_features": True, "selection_max_features": 1}
    raw = nb.fit(train, valid, ["a", "noise"], calibration="holdout", **options)
    calibrated = nb.fit(train, valid, ["a", "noise"], calibration="isotonic", **options)
    assert raw.columns == calibrated.columns and raw.calibrator is None and calibrated.calibrator is not None
    assert raw.info["fit_rows"] == calibrated.info["fit_rows"] < len(train)
    np.testing.assert_allclose(raw.model.predict_proba(valid[raw.columns]),
                               calibrated.model.predict_proba(valid[calibrated.columns]))
    fit_part, cal_part = common.calibration_split(train)
    assert raw.info["fit_games"] == fit_part["game_id"].nunique()
    assert calibrated.info["calibration_games"] == cal_part["game_id"].nunique()


def test_calibration_game_targets_do_not_influence_feature_selection():
    train, valid = moves(), moves(seed=1)
    _, cal = common.calibration_split(train)
    changed = train.copy()
    rows = changed["game_id"].isin(cal["game_id"])
    changed.loc[rows, "blunder"] = ~changed.loc[rows, "blunder"]
    options = {"calibration": "isotonic", "select_features": True, "transform": "standard"}
    first = nb.fit(train, valid, ["a", "noise"], **options)
    second = nb.fit(changed, valid, ["a", "noise"], **options)
    assert first.columns == second.columns and first.history == second.history
    np.testing.assert_allclose(first.model.predict_proba(valid[first.columns]),
                               second.model.predict_proba(valid[second.columns]))


def test_calibrated_model_and_artifacts_round_trip(tmp_path):
    train, valid = moves(), moves(seed=1)
    m = nb.fit(train, valid, ["a", "noise"], variant="discrete", select_features=True,
               calibration="isotonic", batch_rows=41)
    nb.save_artifacts(m, tmp_path)
    assert pd.read_csv(tmp_path / "selected_columns.csv")["column"].tolist() == m.columns
    assert (tmp_path / "selection.csv").is_file() and (tmp_path / "bin_edges.csv").is_file()
    joblib.dump(m, tmp_path / "model.joblib")
    back = joblib.load(tmp_path / "model.joblib")
    np.testing.assert_allclose(back.predict(valid), m.predict(valid))
    assert back.predict_batch == 41


def test_active_search_space_uses_discrete_parameters_and_selection():
    options = {"variant": "discrete", "select_features": True, "n_bins": 20}
    assert set(tune.space_of(nb, "wide", options)) == {"alpha", "selection_max_features"}
    assert set(tune.space_of(nb, "wide", {})) == {"transform", "var_smoothing"}
    assert set(tune.grid_of(nb, {"variant": "discrete"})) == {"n_bins", "alpha"}


def test_tuning_a_discrete_variant_preserves_fixed_options(tmp_path):
    options = {"variant": "discrete", "n_bins": 20, "select_features": True, "selection_max_features": 1}
    best, table = tune.tune(nb.METHOD, moves(n=1000), moves(seed=1, n=500), ["a", "noise"], "tpe", 2,
                            "log_loss", tmp_path / "t.csv", options=options, space="wide")
    assert best["variant"] == "discrete" and best["n_bins"] == 20
    assert table["variant"].eq("discrete").all() and table["n_bins"].eq(20).all()
    assert "alpha" in best and table["state"].eq("COMPLETE").all()


@pytest.mark.parametrize("options", [{"variant": "wrong"}, {"calibration": "wrong"}, {"alpha": 0},
                                     {"n_bins": 1}, {"var_smoothing": 0}, {"batch_rows": 0}])
def test_bad_options_fail_before_fitting(options):
    with pytest.raises(ValueError):
        nb.fit(moves(n=100), None, ["a", "noise"], **options)


def test_selection_rejects_missing_validation_and_overlapping_games():
    train = moves(n=200)
    with pytest.raises(ValueError, match="validation data"):
        nb.fit(train, None, ["a"], select_features=True)
    with pytest.raises(ValueError, match="overlap"):
        nb.fit(train, train.iloc[100:], ["a"], select_features=True)


def test_new_cli_variant_requires_a_separate_name(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["naive_bayes", "--variant", "discrete"])
    with pytest.raises(SystemExit) as exc:
        nb.main()
    assert exc.value.code == 2


def test_cli_writes_small_artificial_runs_and_selection_artifacts(tmp_path, monkeypatch):
    data, runs = tmp_path / "data", tmp_path / "runs"
    data.mkdir()
    train = pd.concat([moves(n=1200), moves(seed=1, n=600).assign(fold="valid")], ignore_index=True)
    train.to_parquet(data / "train.parquet")
    moves(seed=2, n=600).to_parquet(data / "test.parquet")
    monkeypatch.setattr(common, "TRANSFORMATION_DIR", data)
    monkeypatch.setattr(common, "RUNS_DIR", runs)
    monkeypatch.setattr(sys, "argv", ["naive_bayes", "--variant", "discrete", "--select-features",
                                      "--calibration", "isotonic", "--name", "smoke"])
    common.table_columns.cache_clear()
    try:
        nb.main()
        folder = runs / nb.METHOD / "smoke"
        assert (folder / "model.joblib").is_file() and (folder / "selection.csv").is_file()
        assert json.loads((folder / "run.json").read_text())["params"]["variant"] == "discrete"
    finally:
        common.table_columns.cache_clear()
