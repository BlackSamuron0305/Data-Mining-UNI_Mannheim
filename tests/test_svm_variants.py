"""SVM variants and calibration on artificial games, without monthly data."""
import copy
import importlib
import json
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import SGDClassifier

common = importlib.import_module("src.04_data_mining.common")
svm = importlib.import_module("src.04_data_mining.svm.train")
tune = importlib.import_module("src.04_data_mining.tune")


def moves(seed=0, n=2000, xor=False):
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(-2, 2, size=(2, n))
    probability = np.where(a * b > 0, 0.9, 0.1) if xor else 1 / (1 + np.exp(-(-2 + 1.5 * a)))
    return pd.DataFrame({"game_id": [f"g{seed}_{i // 20:04d}" for i in range(n)],
                         "ply": np.arange(n) % 20, "fold": "train", "bucket": 0,
                         "a": a, "b": b, "blunder": rng.random(n) < probability})


def old_reference(train, valid, alpha=1e-3, epochs=5):
    fit_df, cal = common.split_games(train, 0.2, "ie500-platt")
    prep = common.numeric_prep(["a", "b"])
    x = prep.fit_transform(fit_df[["a", "b"]])
    y = common.target(fit_df)
    order = np.random.default_rng(svm.SEED).permutation(len(y))
    x, y = x[order], y[order]
    x_cal, x_valid = prep.transform(cal[["a", "b"]]), prep.transform(valid[["a", "b"]])
    counts = np.bincount(y)
    model = SGDClassifier(loss="hinge", alpha=alpha, learning_rate="optimal", random_state=svm.SEED,
                          class_weight={0: len(y) / (2 * counts[0]), 1: len(y) / (2 * counts[1])})
    best, best_map, best_loss = None, None, np.inf
    for _ in range(epochs):
        model.partial_fit(x, y, classes=[0, 1])
        mapping = svm.platt(model.decision_function(x_cal), common.target(cal))
        p = mapping.predict_proba(model.decision_function(x_valid).reshape(-1, 1))[:, 1]
        loss = float(svm.move_loss(valid["blunder"], p).mean())
        if loss < best_loss - 1e-6:
            best, best_map, best_loss = copy.deepcopy(model), mapping, loss
    return svm.PlattSVM(prep, best, best_map)


def test_legacy_linear_defaults_match_the_previous_training_procedure():
    train, valid = moves(), moves(seed=1)
    old = old_reference(train, valid)
    new = svm.fit(train, valid, ["a", "b"], alpha=1e-3, max_epochs=5, patience=10)
    np.testing.assert_allclose(new.predict(valid), old.predict_proba(valid[["a", "b"]])[:, 1], atol=1e-6)
    assert new.info["kernel"] == "linear" and new.info["mode"] == "legacy"


def test_rbf_approximation_learns_a_nonlinear_pattern():
    train, valid = moves(n=3000, xor=True), moves(seed=1, n=1500, xor=True)
    options = {"mode": "stream", "alpha": 1e-3, "average": True, "class_weight": "none",
               "batch_rows": 300, "max_epochs": 12, "patience": 5}
    linear = svm.fit(train, valid, ["a", "b"], **options)
    rbf = svm.fit(train, valid, ["a", "b"], kernel="rbf", gamma=0.5, n_components=256, **options)
    loss = lambda m: float(svm.move_loss(valid["blunder"], m.predict(valid)).mean())
    assert loss(rbf) < loss(linear) - 0.05


def test_rbf_transforms_only_batches_and_prepares_on_fitting_games(monkeypatch):
    train, valid = moves(n=1200), moves(seed=1, n=400)
    seen = []
    transform = RBFSampler.transform

    def record(self, x):
        seen.append(len(x))
        return transform(self, x)

    monkeypatch.setattr(RBFSampler, "transform", record)
    m = svm.fit(train, valid, ["a", "b"], kernel="rbf", n_components=64, alpha=1e-3,
                batch_rows=127, prep_moves=400, max_epochs=3)
    m.predict(valid)
    assert max(seen) <= 127 and m.predict_batch == 127
    fit_df, _ = common.calibration_split(train, salt="ie500-platt")
    part = common.cap_moves(fit_df, 400, "ie500-svm-prep")
    scale = m.model.prep["numeric"].named_transformers_["num"][1]
    np.testing.assert_allclose(scale.mean_, part[["a", "b"]].mean())
    assert m.info["prep_fit_rows"] == len(part)


@pytest.mark.parametrize("scale", ["standard", "minmax", "quantile"])
def test_scaling_and_unknown_categories_give_finite_predictions(scale):
    train, valid = moves(n=1200), moves(seed=1, n=400)
    train["speed"] = pd.Categorical(["blitz"] * len(train))
    valid["speed"] = pd.Categorical(["rapid"] * len(valid))
    train.loc[0, "a"] = np.nan
    valid.loc[0, "b"] = np.nan
    m = svm.fit(train, valid, ["a", "b", "speed"], mode="stream", transform=scale,
                max_epochs=2, alpha=1e-3, batch_rows=100)
    p = m.predict(valid)
    assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))


def test_class_costs_are_separate_from_sampling_correction():
    y = np.array([0, 0, 1])
    weights = np.array([4.0, 4.0, 1.0])
    assert svm.class_weights(y, class_weight="none", sample_weight=weights) is None
    assert svm.class_weights(y, balanced=False) is None
    assert svm.class_weights(y, class_weight=5) == {0: 1.0, 1: 5.0}
    balanced = svm.class_weights(y, class_weight="balanced", sample_weight=weights)
    assert balanced[0] == pytest.approx(9 / 16) and balanced[1] == pytest.approx(9 / 2)


def test_internal_sampling_keeps_calibration_unsampled(monkeypatch):
    train, valid = moves(n=2000), moves(seed=1, n=500)
    raw_fit, raw_cal = common.calibration_split(train, salt="ie500-platt")
    calls = []
    original = svm.platt

    def record(d, y, sample_weight=None):
        calls.append((y.copy(), sample_weight))
        return original(d, y, sample_weight)

    monkeypatch.setattr(svm, "platt", record)
    m = svm.fit(train, valid, ["a", "b"], mode="stream", alpha=1e-3, max_epochs=2,
                downsample_moves=800, batch_rows=200)
    assert m.info["original_svm_rows"] == len(raw_fit) and m.info["svm_rows"] == 800
    assert m.info["calibration_rows"] == len(raw_cal) and m.info["downsampled"]
    expected = svm.class_weights(common.target(raw_fit))
    assert m.model.svm.class_weight == pytest.approx(expected)
    for y, weights in calls:
        np.testing.assert_array_equal(y, common.target(raw_cal))
        assert weights is None


def test_external_weights_are_aligned_for_fitting_and_calibration(monkeypatch):
    train, valid = moves(n=1200), moves(seed=1, n=400)
    weights = np.arange(len(train), dtype=float) / len(train) + 1
    _, cal = common.calibration_split(train, salt="ie500-platt")
    want = weights[train["game_id"].isin(cal["game_id"])]
    seen = []
    original = svm.platt

    def record(d, y, sample_weight=None):
        seen.append(sample_weight.copy())
        return original(d, y, sample_weight)

    monkeypatch.setattr(svm, "platt", record)
    m = svm.fit(train, valid, ["a", "b"], sample_weight=weights, max_epochs=2, alpha=1e-3)
    for got in seen:
        np.testing.assert_array_equal(got, want)
    assert np.isfinite(m.predict(valid)).all()


def test_sampling_keeps_the_same_training_only_preprocessing():
    train, valid = moves(n=2000), moves(seed=1, n=500)
    options = {"mode": "stream", "prep_moves": 400, "max_epochs": 2, "alpha": 1e-3, "class_weight": "none"}
    reference = svm.fit(train, valid, ["a", "b"], fit_moves=800, **options)
    sampled = svm.fit(train, valid, ["a", "b"], downsample_moves=800, **options)
    first = reference.model.prep.named_transformers_["num"][1]
    second = sampled.model.prep.named_transformers_["num"][1]
    np.testing.assert_allclose(first.mean_, second.mean_)
    np.testing.assert_allclose(first.scale_, second.scale_)
    assert reference.info["prep_fit_rows"] == sampled.info["prep_fit_rows"]
    assert reference.info["svm_rows"] == sampled.info["svm_rows"] == 800
    assert reference.info["sampling"] == "uniform" and sampled.info["sampling"] == "weighted"


def test_platt_and_isotonic_select_the_same_underlying_svm():
    train, valid = moves(), moves(seed=1)
    options = {"mode": "stream", "average": True, "alpha": 1e-3, "max_epochs": 6, "batch_rows": 200}
    raw = svm.fit(train, valid, ["a", "b"], calibration="platt", **options)
    iso = svm.fit(train, valid, ["a", "b"], calibration="isotonic", **options)
    assert raw.info["best_epoch"] == iso.info["best_epoch"]
    np.testing.assert_allclose(raw.model.svm.coef_, iso.model.svm.coef_)
    np.testing.assert_allclose(raw.model.decision_function(valid[["a", "b"]]),
                               iso.model.decision_function(valid[["a", "b"]]))
    assert raw.model.isotonic is None and iso.model.isotonic is not None


def test_pruning_reports_the_actual_calibration_modes_log_loss():
    train, valid = moves(n=1200), moves(seed=1, n=500)
    reports = []
    m = svm.fit(train, valid, ["a", "b"], calibration="isotonic", max_epochs=3, alpha=1e-3,
                report=lambda epoch, loss: reports.append((epoch, loss)))
    assert len(reports) == len(m.history)
    for (_, loss), row in zip(reports, m.history):
        assert loss == row["log_loss_valid"]
    best = m.history[m.info["best_epoch"] - 1]
    assert float(svm.move_loss(valid["blunder"], m.predict(valid)).mean()) == pytest.approx(best["log_loss_valid"])


def test_averaged_sgd_is_enabled_without_changing_other_options():
    m = svm.fit(moves(n=1000), moves(seed=1, n=400), ["a", "b"], average=True, max_epochs=2, alpha=1e-3)
    assert m.model.svm.average is True and m.model.svm.loss == "hinge"


def test_old_platt_objects_without_isotonic_still_predict():
    valid = moves(seed=1, n=400)
    m = svm.fit(moves(n=1000), valid, ["a", "b"], max_epochs=2, alpha=1e-3)
    expected = m.predict(valid)
    del m.model.isotonic
    np.testing.assert_allclose(m.predict(valid), expected)


def test_rbf_model_and_artifacts_round_trip(tmp_path):
    train, valid = moves(n=1000), moves(seed=1, n=400)
    m = svm.fit(train, valid, ["a", "b"], kernel="rbf", n_components=64, calibration="isotonic",
                average=True, max_epochs=2, alpha=1e-3, batch_rows=127)
    svm.save_artifacts(m, tmp_path)
    assert len(pd.read_csv(tmp_path / "coefficients.csv")) == 64
    assert len(pd.read_csv(tmp_path / "class_costs.csv")) == 2
    joblib.dump(m, tmp_path / "model.joblib")
    back = joblib.load(tmp_path / "model.joblib")
    np.testing.assert_allclose(back.predict(valid), m.predict(valid))
    assert back.predict(valid.iloc[:0]).shape == (0,)


def test_search_space_excludes_unused_kernel_and_fixed_parameters():
    assert set(tune.space_of(svm, "wide", {})) == {"alpha", "transform", "class_weight", "average"}
    options = {"kernel": "rbf", "n_components": 64, "average": True}
    assert set(tune.space_of(svm, "wide", options)) == {"alpha", "gamma", "transform", "class_weight"}
    assert "n_components" not in tune.grid_of(svm, options)


def test_fixed_rbf_tuning_options_are_preserved(tmp_path):
    options = {"kernel": "rbf", "n_components": 32, "gamma": 0.5, "average": True, "transform": "standard",
               "class_weight": "none", "max_epochs": 2, "batch_rows": 100}
    best, table = tune.tune(svm.METHOD, moves(n=1000), moves(seed=1, n=400), ["a", "b"], "tpe", 2,
                            "log_loss", tmp_path / "t.csv", options=options, space="wide")
    assert best["kernel"] == "rbf" and best["n_components"] == 32
    assert table["kernel"].eq("rbf").all() and table["state"].eq("COMPLETE").all()


@pytest.mark.parametrize("options", [{"kernel": "wrong"}, {"mode": "wrong"}, {"calibration": "wrong"},
                                     {"alpha": 0}, {"gamma": 0}, {"n_components": 0}, {"batch_rows": 0},
                                     {"class_weight": -1}, {"kernel": "rbf", "mode": "legacy"}, {"fit_moves": 0}])
def test_bad_options_fail_before_training(options):
    with pytest.raises(ValueError):
        svm.fit(moves(n=200), moves(seed=1, n=100), ["a", "b"], **options)


def test_rejects_overlapping_games_and_double_sampling_correction():
    train = moves(n=200)
    with pytest.raises(ValueError, match="overlap"):
        svm.fit(train, train.iloc[100:], ["a", "b"])
    with pytest.raises(ValueError, match="not both"):
        svm.fit(train, moves(seed=1, n=100), ["a", "b"], sample_weight=np.ones(len(train)), downsample_moves=100)


def test_rejects_two_internal_training_caps():
    with pytest.raises(ValueError, match="not both"):
        svm.fit(moves(n=200), moves(seed=1, n=100), ["a", "b"], fit_moves=100, downsample_moves=100)


def test_tuning_internal_sampling_uses_full_refit_input(tmp_path, monkeypatch):
    data, runs = tmp_path / "data", tmp_path / "runs"
    data.mkdir()
    pd.concat([moves(n=1000), moves(seed=1, n=400).assign(fold="valid")], ignore_index=True).to_parquet(data / "train.parquet")
    moves(seed=2, n=400).to_parquet(data / "test.parquet")
    monkeypatch.setattr(common, "TRANSFORMATION_DIR", data)
    monkeypatch.setattr(common, "RUNS_DIR", runs)
    monkeypatch.setattr(tune, "RUNS_DIR", runs)
    limits = {**tune.TUNING["refit_max_moves"], "svm": 100}
    monkeypatch.setitem(tune.TUNING, "refit_max_moves", limits)
    options = {"mode": "stream", "downsample_moves": 400, "max_epochs": 2, "alpha": 0.001,
               "class_weight": "none", "batch_rows": 100}
    monkeypatch.setattr(sys, "argv", ["tune", "--method", "svm", "--trials", "1", "--cv", "0",
                                      "--fit-options", json.dumps(options), "--name", "smoke"])
    common.table_columns.cache_clear()
    try:
        tune.main()
        folder = runs / "svm" / "smoke"
        info = json.loads((folder / "run.json").read_text())
        assert info["tuning"]["method_sampling"] is True
        assert info["original_svm_rows"] > 100 and info["svm_rows"] == 400
        assert (folder / "coefficients.csv").is_file() and (folder / "class_costs.csv").is_file()
    finally:
        common.table_columns.cache_clear()
