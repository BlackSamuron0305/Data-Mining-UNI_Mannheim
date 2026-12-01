"""Neural-network experiments on small artificial games, without the real monthly tables."""
import copy
import importlib
import json
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

common = importlib.import_module("src.04_data_mining.common")
mlp = importlib.import_module("src.04_data_mining.neural_network.train")
tune = importlib.import_module("src.04_data_mining.tune")


def moves(seed=0, n=800):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=(2, n))
    p = 1 / (1 + np.exp(-(-1.5 + 1.5 * a)))
    return pd.DataFrame({"game_id": [f"g{seed}_{i // 10:04d}" for i in range(n)], "ply": np.arange(n) % 10,
                         "fold": "train", "bucket": 0, "a": a, "b": b, "blunder": rng.random(n) < p})


def small_fit(train=None, valid=None, **options):
    params = {"hidden": "8", "batch_size": 64, "max_epochs": 4, "patience": 5}
    params.update(options)
    return mlp.fit(moves() if train is None else train, moves(seed=1, n=300) if valid is None else valid,
                   ["a", "b"], **params)


def test_default_algorithm_matches_the_original_single_seed_reference():
    train, valid = moves(), moves(seed=1, n=300)
    prep = common.numeric_prep(["a", "b"])
    x = prep.fit_transform(train[["a", "b"]]).astype(np.float32)
    xv = prep.transform(valid[["a", "b"]]).astype(np.float32)
    net = MLPClassifier(hidden_layer_sizes=(8,), activation="relu", solver="adam", alpha=1e-4,
                        learning_rate_init=1e-3, batch_size=64, shuffle=True, random_state=mlp.SEED)
    best, best_loss, best_epoch = None, np.inf, None
    for epoch in range(1, 5):
        net.partial_fit(x, common.target(train), classes=[0, 1])
        loss = float(mlp.move_loss(valid["blunder"], net.predict_proba(xv)[:, 1]).mean())
        if loss < best_loss - 1e-6:
            best, best_loss, best_epoch = copy.deepcopy(net), loss, epoch
    fitted = small_fit(train, valid)
    np.testing.assert_allclose(fitted.predict(valid), best.predict_proba(xv)[:, 1], atol=1e-7)
    assert fitted.info["best_epoch"] == best_epoch
    assert fitted.info["mode"] == "legacy" and isinstance(fitted.model["mlp"], MLPClassifier)
    assert fitted.model["mlp"].solver == "adam" and fitted.info["seeds"] == [mlp.SEED]


def test_artificial_signal_is_learned():
    train, valid = moves(n=1600), moves(seed=1, n=600)
    fitted = small_fit(train, valid, hidden="16", learning_rate=0.01, max_epochs=18)
    loss = float(mlp.move_loss(valid["blunder"], fitted.predict(valid)).mean())
    prior_loss = float(mlp.move_loss(valid["blunder"], np.full(len(valid), train["blunder"].mean())).mean())
    assert loss < prior_loss - 0.04


@pytest.mark.parametrize("transform", ["standard", "quantile", "minmax"])
def test_scaling_handles_missing_values_and_unknown_categories(transform):
    train, valid = moves(), moves(seed=1, n=300)
    train["speed"] = pd.Categorical(["blitz"] * len(train))
    valid["speed"] = pd.Categorical(["rapid"] * len(valid))
    train.loc[0, "a"] = np.nan
    valid.loc[0, "b"] = np.nan
    fitted = mlp.fit(train, valid, ["a", "b", "speed"], hidden="8", batch_size=64,
                     max_epochs=2, transform=transform)
    p = fitted.predict(valid)
    assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))


def test_streaming_transforms_batches_and_uses_only_original_fitting_games(monkeypatch):
    train, valid = moves(), moves(seed=1, n=300).assign(a=10000)
    sizes = []
    original = mlp.numeric_prep

    def prep_factory(*args):
        prep = original(*args)
        transform = prep.transform

        def record(x):
            sizes.append(len(x))
            return transform(x)

        prep.transform = record
        return prep

    monkeypatch.setattr(mlp, "numeric_prep", prep_factory)
    fitted = small_fit(train, valid, mode="stream", prep_moves=200, batch_rows=97)
    fitted.predict(valid)
    assert max(sizes) <= 97 and fitted.predict_batch == 97
    part = common.cap_moves(train, 200, "ie500-mlp-prep")
    np.testing.assert_allclose(fitted.model["prep"].named_transformers_["num"][1].mean_, part[["a", "b"]].mean())
    assert fitted.info["prep_fit_rows"] == len(part)


def test_streamed_weights_follow_shuffled_rows_and_preserve_the_original_class_totals(monkeypatch):
    train, valid = moves(), moves(seed=1, n=300)
    weights = np.arange(len(train), dtype=float) / len(train) + 1
    calls = []
    original = MLPClassifier.partial_fit
    reference = common.numeric_prep(["a", "b"]).fit(train[["a", "b"]])

    def record(self, x, y, sample_weight=None, classes=None):
        # Recover a row by its unique artificial a value, independently of the trainer's shuffle.
        raw_a = x[:, 0] * reference.named_transformers_["num"][1].scale_[0] + reference.named_transformers_["num"][1].mean_[0]
        positions = np.abs(train["a"].to_numpy()[:, None] - raw_a[None, :]).argmin(axis=0)
        np.testing.assert_allclose(sample_weight, weights[positions])
        np.testing.assert_array_equal(y, common.target(train)[positions])
        calls.extend(positions.tolist())
        return original(self, x, y, sample_weight=sample_weight, classes=classes)

    monkeypatch.setattr(MLPClassifier, "partial_fit", record)
    fitted = small_fit(train, valid, mode="stream", batch_rows=97, prep_moves=2000,
                       sample_weight=weights, max_epochs=2)
    assert sorted(calls) == sorted(list(range(len(train))) * 2)
    assert fitted.info["effective_fit_weight"] == pytest.approx(weights.sum())


def test_zero_weight_rows_are_not_sent_to_adam():
    train = moves()
    weights = np.ones(len(train))
    weights[::3] = 0
    fitted = small_fit(train, mode="stream", batch_rows=97, sample_weight=weights)
    assert fitted.info["fit_rows"] == np.count_nonzero(weights)
    assert np.isfinite(fitted.predict(moves(seed=1, n=200))).all()


def test_sampling_happens_after_calibration_split_and_uses_matching_preprocessing(monkeypatch):
    train, valid = moves(n=1200), moves(seed=1, n=300)
    raw_train, cal = common.calibration_split(train)
    seen = []
    original = mlp.calibrate

    def record(fitted, fit_df, cal_df, sample_weight=None):
        assert not set(fit_df["game_id"]) & set(cal_df["game_id"])
        np.testing.assert_array_equal(cal_df["game_id"], cal["game_id"])
        assert sample_weight is None
        seen.append(len(cal_df))
        return original(fitted, fit_df, cal_df, sample_weight=sample_weight)

    monkeypatch.setattr(mlp, "calibrate", record)
    params = {"calibration": "isotonic", "prep_moves": 200, "batch_rows": 100, "max_epochs": 2}
    sampled = small_fit(train, valid, downsample_moves=500, **params)
    uniform = small_fit(train, valid, fit_moves=500, **params)
    assert seen and sampled.info["calibration_rows"] == len(cal)
    assert sampled.info["original_fit_rows"] == len(raw_train) and sampled.info["fit_rows"] == 500
    assert uniform.info["fit_rows"] == 500
    assert sampled.info["effective_fit_weight"] == pytest.approx(len(raw_train))
    np.testing.assert_allclose(sampled.model["prep"].named_transformers_["num"][1].mean_,
                               uniform.model["prep"].named_transformers_["num"][1].mean_)


def test_external_weights_remain_aligned_when_calibration_and_uniform_cap_are_combined(monkeypatch):
    train, valid = moves(n=1200), moves(seed=1, n=300)
    weights = np.arange(len(train), dtype=float) / len(train) + 1
    raw_train, cal = common.calibration_split(train)
    uniform = common.cap_moves(raw_train, 500, "ie500-mlp-uniform")
    seen = []
    original = mlp.calibrate

    def record(fitted, fit_df, cal_df, sample_weight=None):
        np.testing.assert_allclose(sample_weight, weights[train["game_id"].isin(cal["game_id"])])
        seen.append(True)
        return original(fitted, fit_df, cal_df, sample_weight=sample_weight)

    monkeypatch.setattr(mlp, "calibrate", record)
    fitted = small_fit(train, valid, calibration="isotonic", fit_moves=500, sample_weight=weights)
    assert seen
    assert fitted.info["effective_fit_weight"] == pytest.approx(weights[train["game_id"].isin(uniform["game_id"])].sum())


def test_holdout_and_isotonic_keep_the_same_underlying_networks():
    train, valid = moves(n=1000), moves(seed=1, n=300)
    params = {"seeds": "42,43", "mode": "stream", "batch_rows": 100, "max_epochs": 3}
    raw = small_fit(train, valid, calibration="holdout", **params)
    calibrated = small_fit(train, valid, calibration="isotonic", **params)
    assert raw.info["seed_runs"] == calibrated.info["seed_runs"]
    assert raw.info["best_epoch"] == calibrated.info["best_epoch"]
    assert raw.calibrator is None and calibrated.calibrator is not None
    np.testing.assert_allclose(raw.model.predict_proba(valid[["a", "b"]]),
                               calibrated.model.predict_proba(valid[["a", "b"]]))


def test_seed_average_is_the_arithmetic_mean_and_seeds_are_reproducible():
    train, valid = moves(), moves(seed=1, n=300)
    fitted = small_fit(train, valid, seeds="42,43,44")
    ensemble = fitted.model["mlp"]
    assert isinstance(ensemble, mlp.SeedAverage) and len(ensemble.networks) == 3
    x = fitted.model["prep"].transform(valid[["a", "b"]]).astype(np.float32)
    expected = np.mean([net.predict_proba(x)[:, 1].astype(float) for net in ensemble.networks], axis=0)
    np.testing.assert_allclose(fitted.predict(valid), expected)
    assert any(not np.allclose(ensemble.networks[0].coefs_[0], net.coefs_[0]) for net in ensemble.networks[1:])
    repeated = small_fit(train, valid, seeds="42,43,44")
    np.testing.assert_allclose(repeated.predict(valid), expected)


def test_adam_rate_change_preserves_moments_and_reduces_the_actual_next_update():
    x = np.array([[-1, 0], [1, 0], [-0.5, 1], [0.5, 1]], dtype=np.float32)
    y = np.array([0, 1, 0, 1])
    original = MLPClassifier(hidden_layer_sizes=(4,), solver="adam", batch_size=4, random_state=42)
    original.partial_fit(x, y, classes=[0, 1])
    slower = copy.deepcopy(original)
    t = slower._optimizer.t
    moments = [m.copy() for m in slower._optimizer.ms + slower._optimizer.vs]
    before = [a.copy() for a in original.coefs_ + original.intercepts_]
    mlp.set_adam_rate(slower, original.learning_rate_init * 0.2)
    assert slower._optimizer.t == t
    for old, new in zip(moments, slower._optimizer.ms + slower._optimizer.vs):
        np.testing.assert_array_equal(old, new)
    original.partial_fit(x, y)
    slower.partial_fit(x, y)
    for old, fast, slow in zip(before, original.coefs_ + original.intercepts_, slower.coefs_ + slower.intercepts_):
        np.testing.assert_allclose(slow - old, 0.2 * (fast - old), atol=1e-7)
    assert slower._optimizer.t == original._optimizer.t


def test_plateau_schedule_reduces_the_rate_then_stops_without_losing_the_best_checkpoint(monkeypatch):
    def constant(prep, net, df, cols, batch_rows, transformed=None):
        return np.full(len(df), 0.4)

    monkeypatch.setattr(mlp, "probabilities", constant)
    fitted = small_fit(lr_schedule="plateau", lr_patience=1, patience=4, learning_rate=0.001,
                       min_learning_rate=0.00025, lr_factor=0.5, max_epochs=12)
    rows = fitted.model.seed_history_
    assert [row["learning_rate"] for row in rows] == [0.001, 0.001, 0.0005, 0.00025, 0.00025]
    assert rows[-1]["stopped"] and fitted.info["seed_runs"][0]["lr_reductions"] == 2
    assert fitted.info["best_epoch"] == 1 and fitted.model["mlp"].t_ == 800


def test_reporting_evaluates_the_complete_calibrated_ensemble():
    valid = moves(seed=1, n=300)
    calls = []
    fitted = small_fit(valid=valid, seeds="42,43", calibration="isotonic",
                       report=lambda epoch, loss: calls.append((epoch, loss)))
    assert len(calls) == len(fitted.history)
    for (epoch, loss), row in zip(calls, fitted.history):
        assert epoch == row["epoch"] and loss == row["log_loss_valid"]
    chosen = fitted.history[fitted.info["best_epoch"] - 1]
    assert float(mlp.move_loss(valid["blunder"], fitted.predict(valid)).mean()) == pytest.approx(chosen["log_loss_valid"])


def test_pruning_exception_stops_the_fit_immediately():
    import optuna
    calls = []

    def report(epoch, loss):
        calls.append(epoch)
        raise optuna.TrialPruned("artificial pruning check")

    with pytest.raises(optuna.TrialPruned):
        small_fit(seeds="42,43", report=report)
    assert calls == [1]


def test_seeds_stop_independently_and_stopped_seeds_still_contribute(monkeypatch):
    calls = {42: 0, 43: 0}

    def controlled(prep, net, df, cols, batch_rows, transformed=None):
        seed = net.random_state
        calls[seed] += 1
        return np.full(len(df), 0.4 if seed == 42 else 0.5 - 0.02 * calls[seed])

    monkeypatch.setattr(mlp, "probabilities", controlled)
    fitted = small_fit(seeds="42,43", patience=2, max_epochs=6)
    assert calls == {42: 3, 43: 6}
    assert fitted.history[2]["active_seeds"] == 1 and len(fitted.history) == 6
    assert [run["best_epoch"] for run in fitted.info["seed_runs"]] == [1, 6]
    assert len(fitted.model["mlp"].networks) == 2


def test_sampling_weights_change_the_learned_probability():
    train, valid = moves().assign(a=0.0, b=0.0), moves(seed=1, n=300).assign(a=0.0, b=0.0)
    params = {"learning_rate": 0.02, "max_epochs": 20, "patience": 25}
    raw = small_fit(train, valid, **params)
    # Evaluate each training objective on validation rows drawn from its own artificial distribution.
    weighted_valid = valid.copy()
    weighted_valid["blunder"] = np.arange(len(valid)) % 3 != 0
    weighted = small_fit(train, weighted_valid, sample_weight=np.where(train["blunder"], 5.0, 1.0), **params)
    assert weighted.predict(valid).mean() > raw.predict(valid).mean() + 0.2


def test_saved_seed_ensemble_and_calibration_round_trip(tmp_path):
    valid = moves(seed=1, n=300)
    fitted = small_fit(valid=valid, seeds="42,43", calibration="isotonic", mode="stream", batch_rows=97)
    mlp.save_artifacts(fitted, tmp_path)
    runs = pd.read_csv(tmp_path / "seeds.csv")
    assert runs["seed"].tolist() == [42, 43]
    assert len(pd.read_csv(tmp_path / "seed_history.csv")) == sum(runs["epochs"])
    joblib.dump(fitted, tmp_path / "model.joblib")
    loaded = joblib.load(tmp_path / "model.joblib")
    np.testing.assert_allclose(loaded.predict(valid), fitted.predict(valid))
    assert loaded.predict(valid.iloc[:0]).shape == (0,)


def test_fixed_options_and_conditional_tuning_ranges():
    assert "batch_size" in tune.space_of(mlp) and "batch_size" in tune.grid_of(mlp)
    assert "lr_factor" not in tune.space_of(mlp, "wide")
    options = tune.fit_options(mlp.METHOD, overrides={"seeds": "42,43", "transform": "quantile",
                                                    "lr_schedule": "plateau", "batch_size": 64})
    space = tune.space_of(mlp, "wide", options)
    assert "lr_factor" in space and "transform" not in space and "batch_size" not in space
    assert "batch_size" not in tune.grid_of(mlp, options)


def test_tuning_batch_choices_respect_the_streaming_block_size():
    options = {"mode": "stream", "batch_rows": 1200}
    assert tune.space_of(mlp, "wide", options)["batch_size"][1] == [256, 1024]
    assert tune.grid_of(mlp, options)["batch_size"] == [256, 1024]
    with pytest.raises(ValueError, match="batch_rows"):
        small_fit(mode="stream", batch_rows=32)


def test_small_tuning_preserves_fixed_network_options(tmp_path):
    options = {"seeds": "42,43", "hidden": "8", "transform": "standard", "batch_size": 64, "max_epochs": 2}
    best, table = tune.tune(mlp.METHOD, moves(), moves(seed=1, n=300), ["a", "b"], "tpe", 2,
                            "log_loss", tmp_path / "t.csv", options=options, space="wide")
    assert best["seeds"] == "42,43" and best["batch_size"] == 64
    assert table["state"].eq("COMPLETE").all() and table["seeds"].map(lambda v: v == [42, 43]).all()


@pytest.mark.parametrize("options", [{"mode": "wrong"}, {"transform": "wrong"}, {"calibration": "wrong"},
                                     {"lr_schedule": "wrong"}, {"batch_rows": 0}, {"batch_size": 0},
                                     {"hidden": "0-8"}, {"hidden": "bad"}, {"seeds": "42,42"},
                                     {"seeds": "-1"}, {"seeds": ""}, {"seeds": [True]},
                                     {"alpha": -1}, {"alpha": float("nan")}, {"learning_rate": 0},
                                     {"lr_factor": 1}, {"min_learning_rate": 0.1},
                                     {"lr_schedule": "plateau", "lr_patience": 5},
                                     {"fit_moves": 0}, {"fit_moves": 500, "downsample_moves": 500}])
def test_bad_options_fail_before_training(options):
    with pytest.raises(ValueError):
        small_fit(**options)


def test_rejects_overlapping_games_held_out_fits_and_invalid_weights():
    train = moves()
    with pytest.raises(ValueError, match="overlap"):
        small_fit(train, train.iloc[:100])
    with pytest.raises(ValueError, match="fold=train"):
        small_fit(train.assign(fold="valid"))
    for weights in (np.ones(3), np.full(len(train), -1), np.full(len(train), np.nan), np.zeros(len(train))):
        with pytest.raises(ValueError, match="sample_weight"):
            small_fit(train, sample_weight=weights)
    with pytest.raises(ValueError, match="not both"):
        small_fit(train, sample_weight=np.ones(len(train)), downsample_moves=500)


def test_shared_calibration_respects_weights_and_rejects_invalid_class_weights():
    train, cal = common.calibration_split(moves())
    net = small_fit(train)
    weights = np.where(cal["blunder"], 4.0, 1.0)
    corrected = common.calibrate(net, train, cal, sample_weight=weights)
    reference = importlib.import_module("sklearn.isotonic").IsotonicRegression(out_of_bounds="clip").fit(
        net.predict(cal), common.target(cal), sample_weight=weights)
    np.testing.assert_allclose(corrected.predict(cal), reference.predict(net.predict(cal)))
    for bad in (np.ones(3), np.where(cal["blunder"], 0.0, 1.0), np.full(len(cal), -1.0)):
        with pytest.raises(ValueError, match="calibration sample_weight"):
            common.calibrate(net, train, cal, sample_weight=bad)


def test_tuning_internal_sampling_bypasses_global_refit_cap_and_exports_seed_artifacts(tmp_path, monkeypatch):
    data, runs = tmp_path / "data", tmp_path / "runs"
    data.mkdir()
    pd.concat([moves(), moves(seed=1, n=300).assign(fold="valid")], ignore_index=True).to_parquet(data / "train.parquet")
    moves(seed=2, n=300).to_parquet(data / "test.parquet")
    monkeypatch.setattr(common, "TRANSFORMATION_DIR", data)
    monkeypatch.setattr(common, "RUNS_DIR", runs)
    monkeypatch.setattr(tune, "RUNS_DIR", runs)
    monkeypatch.setitem(tune.TUNING, "refit_max_moves", {**tune.TUNING["refit_max_moves"], "neural_network": 100})
    options = {"hidden": "8", "batch_size": 64, "downsample_moves": 400, "max_epochs": 2,
               "calibration": "isotonic", "seeds": "42,43", "batch_rows": 100}
    monkeypatch.setattr(sys, "argv", ["tune", "--method", "neural_network", "--trials", "1", "--cv", "0",
                                      "--fit-options", json.dumps(options), "--name", "smoke"])
    common.table_columns.cache_clear()
    try:
        tune.main()
        folder = runs / "neural_network" / "smoke"
        info = json.loads((folder / "run.json").read_text())
        assert info["tuning"]["method_sampling"] is True
        assert info["original_fit_rows"] > 100 and info["fit_rows"] == 400
        assert (folder / "seeds.csv").is_file() and (folder / "seed_history.csv").is_file()
        assert (folder / "history.csv").is_file()
    finally:
        common.table_columns.cache_clear()


def test_direct_cli_requires_a_name_for_a_new_variant(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["mlp", "--transform", "quantile"])
    with pytest.raises(SystemExit, match="2"):
        mlp.main()
