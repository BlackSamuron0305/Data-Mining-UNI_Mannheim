"""Logistic variants on known nonlinear signals and small made-up games."""
import importlib
import json
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline

common = importlib.import_module("src.04_data_mining.common")
lr = importlib.import_module("src.04_data_mining.logistic_regression.train")
tune = importlib.import_module("src.04_data_mining.tune")


def moves(seed=0, n=3000, signal="linear"):
    r = np.random.default_rng(seed)
    a, b = r.uniform(-2, 2, size=(2, n))
    logit = -2 + 1.5 * a
    if signal == "curved":
        logit = -3 + 2.5 * a ** 2
    elif signal == "interaction":
        logit = -2 + 3 * a * b
    return pd.DataFrame({
        "game_id": [f"g{seed}_{i // 20:04d}" for i in range(n)], "ply": np.arange(n) % 20,
        "fold": "train", "bucket": 0, "a": a.astype(np.float32), "b": b.astype(np.float32),
        "blunder": r.random(n) < 1 / (1 + np.exp(-logit)),
    })


def test_default_matches_the_previous_linear_reference():
    train, valid = moves(), moves(seed=1)
    old = Pipeline([("prep", common.numeric_prep(["a", "b"])),
                    ("lr", LogisticRegression(C=1, max_iter=2000, random_state=lr.SEED))])
    old.fit(train[["a", "b"]], common.target(train))
    new = lr.fit(train, valid, ["a", "b"])
    np.testing.assert_allclose(new.predict(valid), old.predict_proba(valid[["a", "b"]])[:, 1], atol=1e-5)
    assert new.info["variant"] == "linear" and new.model["lr"].solver == "lbfgs"


def test_splines_learn_a_curved_effect_the_linear_model_misses():
    train, valid = moves(signal="curved"), moves(seed=1, signal="curved")
    linear = lr.fit(train, valid, ["a", "b"])
    splines = lr.fit(train, valid, ["a", "b"], variant="splines")
    assert log_loss(valid["blunder"], splines.predict(valid)) < log_loss(valid["blunder"], linear.predict(valid)) - 0.1


def test_products_learn_an_interaction_the_linear_model_misses():
    train, valid = moves(signal="interaction"), moves(seed=1, signal="interaction")
    linear = lr.fit(train, valid, ["a", "b"])
    interactions = lr.fit(train, valid, ["a", "b"], variant="interactions", interaction_top=2)
    assert log_loss(valid["blunder"], interactions.predict(valid)) < log_loss(valid["blunder"], linear.predict(valid)) - 0.1
    assert "interaction__a*b" in interactions.model["prep"].get_feature_names_out()


@pytest.mark.parametrize("variant", lr.VARIANTS)
def test_features_and_names_handle_missing_binary_and_unknown_categories(variant):
    train = moves(n=1200)
    train["speed"] = pd.Categorical(["blitz"] * len(train))
    train["binary"] = (np.arange(len(train)) % 2).astype(np.float32)
    train["material"] = np.where(np.arange(len(train)) < 1100, 0, np.arange(len(train)) % 3).astype(np.float32)
    train["empty"] = np.nan
    train.loc[0, "a"] = np.nan
    cols = ["a", "b", "speed", "binary", "material", "empty"]
    prep = lr.LogisticFeatures(variant, n_knots=10, interaction_top=2).fit(common.features(train, cols), train["blunder"])
    valid = train.iloc[:50].copy()
    valid["speed"] = pd.Categorical(["rapid"] * len(valid))
    valid["a"] = np.nan
    x = prep.transform(common.features(valid, cols))
    names = prep.get_feature_names_out()
    assert x.shape == (len(valid), len(names)) and np.isfinite(x).all()
    assert "num__binary" in names and not any(str(n).startswith("spline__binary") for n in names)
    assert len(set(names)) == len(names)


def test_scaling_and_interaction_selection_use_fitting_data_only():
    train, valid = moves(), moves(seed=1)
    changed = valid.copy().assign(a=1e6, b=-1e6, blunder=lambda d: ~d["blunder"])
    first = lr.fit(train, valid, ["a", "b"], variant="combined", interaction_top=2)
    again = lr.fit(train, changed, ["a", "b"], variant="combined", interaction_top=2)
    np.testing.assert_allclose(first.predict(valid), again.predict(valid))
    prep = first.model["prep"]
    np.testing.assert_allclose(prep.scaler_.mean_, train[["a", "b"]].mean(), atol=1e-6)
    assert prep.interaction_columns_ == ["a", "b"]


def test_interaction_selection_chooses_the_training_signal():
    train = moves(n=8000)
    train["c"] = np.random.default_rng(10).normal(size=len(train))
    prep = lr.LogisticFeatures("interactions", interaction_top=2).fit(train[["a", "b", "c"]], train["blunder"])
    assert "a" in prep.interaction_columns_ and len(prep.interaction_columns_) == 2


def test_elastic_net_shrinks_coefficients_and_retains_named_features():
    train, valid = moves(), moves(seed=1)
    m = lr.fit(train, valid, ["a", "b"], variant="combined", C=0.05, l1_ratio=0.8, interaction_top=2)
    assert m.model["lr"].solver == "saga" and m.model["lr"].l1_ratio == 0.8
    assert np.any(m.model["lr"].coef_[0] == 0)
    assert len(m.model["prep"].get_feature_names_out()) == m.model["lr"].coef_.shape[1]


@pytest.mark.parametrize("transform", ["standard", "quantile", "minmax"])
def test_scaling_options_give_finite_probabilities(transform):
    train, valid = moves(n=1200), moves(seed=1, n=600)
    m = lr.fit(train, valid, ["a", "b"], variant="splines", transform=transform)
    p = m.predict(valid)
    assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))


def test_logistic_fit_applies_inverse_selection_weights():
    train = moves(n=3000).assign(a=0.0, b=0.0)
    sample, weights = common.downsample(train, 1000)
    m = lr.fit(sample, None, ["a", "b"], sample_weight=weights)
    assert m.predict(sample).mean() == pytest.approx(train["blunder"].mean(), abs=1e-3)


def test_sgd_transforms_batches_and_fits_preprocessing_on_training_games(monkeypatch):
    train, valid = moves(n=1600), moves(seed=1, n=600)
    seen = []
    transform = lr.LogisticFeatures.transform

    def record(self, x):
        seen.append(len(x))
        return transform(self, x)

    monkeypatch.setattr(lr.LogisticFeatures, "transform", record)
    reports = []
    m = lr.fit(train, valid, ["a", "b"], variant="combined", solver="sgd", sgd_alpha=1e-2,
               batch_rows=127, prep_moves=600, max_epochs=5, report=lambda step, loss: reports.append((step, loss)))
    assert max(seen) <= 127 and isinstance(m.model["lr"], SGDClassifier)
    assert m.info["best_epoch"] == min(m.history, key=lambda h: h["log_loss_valid"])["epoch"]
    assert len(reports) == len(m.history)
    part = common.cap_moves(train, 600, "ie500-logistic-prep")
    np.testing.assert_allclose(m.model["prep"].scaler_.mean_, part[["a", "b"]].mean(), atol=1e-6)
    assert float(lr.move_loss(valid["blunder"], m.predict(valid)).mean()) == pytest.approx(
        min(h["log_loss_valid"] for h in m.history), abs=1e-6)


def test_sgd_keeps_weights_aligned_when_shuffling(monkeypatch):
    train, valid = moves(n=1200), moves(seed=1, n=300)
    weights = np.arange(len(train), dtype=float) / len(train) + 1
    seen = []
    partial_fit = SGDClassifier.partial_fit

    def record(self, x, y, **kwargs):
        seen.extend(kwargs["sample_weight"])
        return partial_fit(self, x, y, **kwargs)

    monkeypatch.setattr(SGDClassifier, "partial_fit", record)
    m = lr.fit(train, valid, ["a", "b"], solver="sgd", sgd_alpha=1e-2, sample_weight=weights,
               batch_rows=200, max_epochs=2)
    np.testing.assert_allclose(sorted(seen), sorted(np.tile(weights, m.info["epochs"])))


def test_calibration_preserves_the_logistic_prediction_batch_limit():
    train, valid = moves(), moves(seed=1)
    raw, calibrated = common.fit_calibrated(lr.fit, train, valid, ["a", "b"], max_moves=1800, batch_rows=31)
    assert raw.model is calibrated.model and raw.predict_batch == calibrated.predict_batch == 31
    assert np.isfinite(calibrated.predict(valid)).all()


def test_named_coefficients_and_model_survive_saving(tmp_path):
    train, valid = moves(), moves(seed=1)
    m = lr.fit(train, valid, ["a", "b"], variant="combined", interaction_top=2)
    lr.save_artifacts(m, tmp_path)
    coef = pd.read_csv(tmp_path / "coefficients.csv", index_col=0)
    assert set(coef.index) == set(m.model["prep"].get_feature_names_out())
    assert pd.read_csv(tmp_path / "interaction_columns.csv")["column"].tolist() == ["a", "b"]
    joblib.dump(m, tmp_path / "model.joblib")
    back = joblib.load(tmp_path / "model.joblib")
    np.testing.assert_allclose(back.predict(valid), m.predict(valid))


@pytest.mark.parametrize("options", [{"variant": "wrong"}, {"n_knots": 1}, {"interaction_top": 1},
                                     {"solver": "wrong"}, {"l1_ratio": 2}, {"C": 0}, {"batch_rows": 0}])
def test_invalid_model_options_fail_early(options):
    with pytest.raises(ValueError):
        lr.fit(moves(n=100), moves(seed=1, n=100), ["a", "b"], **options)


def test_sgd_requires_validation_data():
    with pytest.raises(ValueError, match="validation"):
        lr.fit(moves(n=100), None, ["a", "b"], solver="sgd")


def test_active_search_space_matches_variant_solver_and_fixed_parameters():
    assert set(tune.space_of(lr, "wide", {"variant": "linear"})) == {"C", "transform", "l1_ratio"}
    options = {"variant": "combined", "solver": "sgd", "transform": "standard", "l1_ratio": 0.5}
    assert set(tune.space_of(lr, "wide", options)) == {"sgd_alpha", "n_knots", "interaction_top"}
    assert tune.grid_of(lr, options) == {"sgd_alpha": [1e-5, 1e-4, 1e-3]}


def test_fixed_fit_options_are_validated():
    assert tune.fit_options(lr.METHOD, overrides={"variant": "splines"}) == {"variant": "splines"}
    for bad in ([1], {"unknown": 1}, {"sample_weight": 1}, {"report": None}):
        with pytest.raises(ValueError):
            tune.fit_options(lr.METHOD, overrides=bad)


def test_tuning_a_fixed_variant_records_and_restores_its_options(tmp_path):
    train, valid = moves(n=800), moves(seed=1, n=400)
    db = f"sqlite:///{tmp_path / 'optuna.db'}"
    options = {"variant": "splines", "n_knots": 5}
    best, table = tune.tune(lr.METHOD, train, valid, ["a", "b"], "tpe", 2, "log_loss", tmp_path / "tuning.csv",
                            storage=db, options=options)
    assert best["variant"] == "splines" and best["n_knots"] == 5
    assert table["variant"].eq("splines").all()
    with pytest.raises(ValueError, match="different fixed"):
        tune.tune(lr.METHOD, train, valid, ["a", "b"], "tpe", 3, "log_loss", tmp_path / "tuning.csv",
                  storage=db, options={"variant": "interactions"})


def test_sgd_grid_search_tunes_alpha_instead_of_unused_C(tmp_path):
    best, table = tune.tune(lr.METHOD, moves(n=600), moves(seed=1, n=300), ["a", "b"], "grid", 1, "log_loss",
                            tmp_path / "tuning.csv", options={"solver": "sgd", "max_epochs": 2, "batch_rows": 100})
    assert best["solver"] == "sgd" and table["solver"].eq("sgd").all()
    assert best["sgd_alpha"] in [1e-5, 1e-4, 1e-3]


@pytest.mark.parametrize("entry", [lr, tune])
def test_changed_cli_variants_require_their_own_run_name(entry, monkeypatch):
    args = ["train", "--variant", "splines"] if entry is lr else [
        "tune", "--method", lr.METHOD, "--fit-options", json.dumps({"variant": "splines"})]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as exc:
        entry.main()
    assert exc.value.code == 2


def test_tuning_cli_saves_artifacts_from_small_parquet_tables(tmp_path, monkeypatch):
    data, runs = tmp_path / "data", tmp_path / "runs"
    data.mkdir()
    train = pd.concat([moves(n=800), moves(seed=1, n=400).assign(fold="valid")], ignore_index=True)
    train.to_parquet(data / "train.parquet")
    moves(seed=2, n=400).to_parquet(data / "test.parquet")
    monkeypatch.setattr(common, "TRANSFORMATION_DIR", data)
    monkeypatch.setattr(common, "RUNS_DIR", runs)
    monkeypatch.setattr(tune, "RUNS_DIR", runs)
    monkeypatch.setattr(sys, "argv", ["tune", "--method", lr.METHOD, "--trials", "1", "--cv", "0",
                                      "--fit-options", '{"variant":"combined","interaction_top":2}',
                                      "--name", "smoke"])
    common.table_columns.cache_clear()
    try:
        tune.main()
        folder = runs / lr.METHOD / "smoke"
        assert (folder / "coefficients.csv").is_file()
        assert (folder / "interaction_columns.csv").is_file()
        assert (folder / "predictions_valid.parquet").is_file()
        assert json.loads((folder / "run.json").read_text())["params"]["variant"] == "combined"
    finally:
        common.table_columns.cache_clear()
