"""The variants of the Model Improvement Study that held, on small made-up games with a known signal."""
import importlib

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss

common = importlib.import_module("src.04_data_mining.common")
lr = importlib.import_module("src.04_data_mining.logistic_regression.train")
svm = importlib.import_module("src.04_data_mining.svm.train")
nn = importlib.import_module("src.04_data_mining.neural_network.train")
forest = importlib.import_module("src.04_data_mining.random_forest.train")
tune = importlib.import_module("src.04_data_mining.tune")

COLS = ["a", "b"]


def moves(seed=0, n=3000, signal="linear"):
    """n moves in games of 20; the blunder risk depends on a (linear), a squared (curved) or a times b."""
    r = np.random.default_rng(seed)
    a, b = r.uniform(-2, 2, size=(2, n))
    logit = {"linear": -2 + 1.5 * a, "curved": -3 + 2.5 * a ** 2, "interaction": -2 + 3 * a * b,
             "xor": np.where(a * b > 0, 2.2, -2.2)}[signal]
    return pd.DataFrame({"game_id": [f"g{seed}_{i // 20:04d}" for i in range(n)], "ply": np.arange(n) % 20,
                         "fold": "train", "bucket": 0, "a": a.astype(np.float32), "b": b.astype(np.float32),
                         "blunder": r.random(n) < 1 / (1 + np.exp(-logit))})


def loss(m, df):
    return log_loss(df["blunder"], m.predict(df))


def test_downsampling_keeps_every_blunder_and_the_class_totals():
    df = moves()
    sample, w = common.downsample(df, 1500)
    assert len(sample) == 1500 and sample["blunder"].sum() == df["blunder"].sum()
    y = common.target(sample)
    assert w[y == 1].sum() == y.sum()
    assert w[y == 0].sum() == pytest.approx((~df["blunder"]).sum())
    assert common.downsample(df, 10_000)[0] is df


def test_calibration_split_keeps_whole_games_apart():
    fit, cal = common.calibration_split(moves(), 0.2)
    assert not set(fit["game_id"]) & set(cal["game_id"])
    assert 0.1 < len(cal) / (len(fit) + len(cal)) < 0.3


def test_isotonic_calibration_maps_probabilities_without_refitting_the_model():
    train, cal = common.calibration_split(moves(), 0.2)
    m = lr.fit(train, None, COLS)
    c = common.calibrate(m, cal)
    assert c.model is m.model and c.info["calibration_rows"] == len(cal)
    p = c.predict(moves(seed=1))
    assert ((p >= 0) & (p <= 1)).all() and not np.allclose(p, m.predict(moves(seed=1)))


@pytest.mark.parametrize("variant,signal", [("splines", "curved"), ("interactions", "interaction"),
                                            ("combined", "curved"), ("combined", "interaction")])
def test_logistic_variants_learn_the_shape_the_linear_model_misses(variant, signal):
    train, valid = moves(signal=signal), moves(seed=1, signal=signal)
    linear = lr.fit(train, valid, COLS)
    m = lr.fit(train, valid, COLS, variant=variant, interaction_top=2)
    assert loss(m, valid) < loss(linear, valid) - 0.05


def test_logistic_search_space_follows_the_fixed_variant():
    assert set(lr.search_space("wide", {"variant": "linear"})) == {"C"}
    assert set(lr.search_space("wide", {"variant": "splines"})) == {"C", "n_knots"}
    assert set(lr.search_space("wide", {"variant": "combined"})) == {"C", "n_knots", "interaction_top"}


def test_svm_rbf_learns_a_pattern_the_linear_svm_cannot():
    train, valid = moves(n=4000, signal="xor"), moves(seed=1, n=4000, signal="xor")
    linear = svm.fit(train, valid, COLS, alpha=1e-3, max_epochs=5)
    rbf = svm.fit(train, valid, COLS, alpha=1e-4, kernel="rbf", gamma=0.5, n_components=200, max_epochs=5,
                  batch_rows=500)
    assert loss(rbf, valid) < loss(linear, valid) - 0.1


@pytest.mark.parametrize("options", [{"downsample_moves": 1500}, {"transform": "minmax", "class_weight": 3.0,
                                                                  "average": True}])
def test_svm_variants_give_probabilities(options):
    train, valid = moves(), moves(seed=1)
    m = svm.fit(train, valid, COLS, alpha=1e-3, max_epochs=3, **options)
    p = m.predict(valid)
    assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()
    if "downsample_moves" in options:
        assert m.info["fit_rows"] <= 1500


def test_svm_class_weights():
    y = np.array([0] * 90 + [1] * 10)
    assert svm.class_weights(y) == pytest.approx({0: 100 / 180, 1: 100 / 20})
    assert svm.class_weights(y, class_weight="none") is None
    assert svm.class_weights(y, class_weight=3.0) == {0: 1.0, 1: 3.0}


def test_network_seed_average_is_the_mean_of_its_networks():
    train, valid = moves(), moves(seed=1)
    m = nn.fit(train, valid, COLS, hidden="8", max_epochs=3, seeds="1,2")
    nets = m.model["mlp"].networks
    x = m.model[:-1].transform(common.features(valid, COLS))
    mean = np.mean([net.predict_proba(x)[:, 1] for net in nets], axis=0)
    np.testing.assert_allclose(m.predict(valid), mean, atol=1e-12)
    assert [s["seed"] for s in m.info["seed_runs"]] == [1, 2]


def test_adam_rate_change_keeps_the_optimizer_state():
    train = moves()
    m = nn.fit(train, moves(seed=1), COLS, hidden="8", max_epochs=1)
    net = m.model["mlp"]
    moments = [v.copy() for v in net._optimizer.ms]
    nn.set_adam_rate(net, net.learning_rate_init / 4)
    assert net._optimizer.learning_rate_init == net.learning_rate_init
    assert all(np.array_equal(a, b) for a, b in zip(moments, net._optimizer.ms))


@pytest.mark.parametrize("options", [{"lr_schedule": "plateau", "lr_patience": 1, "transform": "quantile"},
                                     {"downsample_moves": 1500}, {"calibration": "isotonic"}])
def test_network_variants_give_probabilities(options):
    train, valid = moves(), moves(seed=1)
    m = nn.fit(train, valid, COLS, hidden="8", max_epochs=4, batch_rows=500, **options)
    p = m.predict(valid)
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    if "calibration" in options:
        assert m.calibrator is not None and m.info["calibration_rows"] > 0


def test_downsampled_forest_keeps_every_blunder_and_its_rate():
    train, valid = moves(), moves(seed=1)
    n_blunders = int(train["blunder"].sum())
    m = forest.fit(train, valid, COLS, downsample_moves=n_blunders + 1000, grow=True, min_samples_leaf=20,
                   max_samples=0.5)
    assert m.info["fit_rows"] == n_blunders + 1000
    assert abs(m.predict(valid).mean() - valid["blunder"].mean()) < 0.03


def test_fit_options_must_be_settings_of_the_method():
    assert tune.fit_options("logistic_regression", None, {"variant": "splines"}) == {"variant": "splines"}
    with pytest.raises(ValueError, match="transform"):
        tune.fit_options("logistic_regression", None, {"transform": "quantile"})
