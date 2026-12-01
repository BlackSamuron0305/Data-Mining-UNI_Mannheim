"""The forest's variants of a kept run: the same games with isotonic calibration on unseen games, and downsampling."""
import importlib

import numpy as np
import pandas as pd

forest = importlib.import_module("src.04_data_mining.random_forest.train")
common = importlib.import_module("src.04_data_mining.common")


def moves(n_games=400, plies=20, seed=0):
    rng = np.random.default_rng(seed)
    n = n_games * plies
    a, b = rng.normal(size=n), rng.normal(size=n)
    risk = -3 + 1.2 * a + 0.8 * (b > 0.5)
    return pd.DataFrame({"game_id": np.repeat([f"g{seed}_{i:04d}" for i in range(n_games)], plies),
                         "ply": np.tile(np.arange(plies), n_games), "a": a.astype(np.float32),
                         "b": b.astype(np.float32), "blunder": rng.random(n) < 1 / (1 + np.exp(-risk))})


SETTINGS = {"n_estimators": 30, "min_samples_leaf": 20, "max_samples": 0.5}


def test_fit_moves_takes_the_same_games_as_the_refit_of_tune():
    fit_df = moves()
    m = forest.fit(fit_df, None, ["a", "b"], fit_moves=3000, **SETTINGS)
    assert m.info["fit_rows"] == len(common.cap_moves(fit_df, 3000, "ie500-refit"))


def test_calibration_uses_games_the_forest_did_not_see():
    fit_df, valid = moves(), moves(seed=1)
    plain = forest.fit(fit_df, None, ["a", "b"], fit_moves=3000, **SETTINGS)
    cal = forest.fit(fit_df, None, ["a", "b"], fit_moves=3000, calibration="isotonic", **SETTINGS)
    # same moves for the trees as the plain run; the calibration comes from the other games
    assert cal.info["fit_rows"] == plain.info["fit_rows"]
    assert cal.info["calibration_rows"] > 0
    p = cal.predict(valid)
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    assert not np.allclose(p, plain.predict(valid))


def test_calibration_without_unseen_games_splits_off_a_fifth_of_the_games():
    fit_df = moves()
    cal = forest.fit(fit_df, None, ["a", "b"], calibration="isotonic", **SETTINGS)
    assert 0.1 * len(fit_df) < cal.info["calibration_rows"] < 0.3 * len(fit_df)


def test_downsampling_keeps_every_blunder_and_passes_the_weights_to_a_growing_forest():
    fit_df, valid = moves(), moves(seed=1)
    n_blunders = int(fit_df["blunder"].sum())
    m = forest.fit(fit_df, valid, ["a", "b"], downsample_moves=n_blunders + 1000, grow=True, min_samples_leaf=20,
                   max_samples=0.5)
    assert m.info["fit_rows"] == n_blunders + 1000
    p = m.predict(valid)
    # weighted non-blunders keep the blunder rate of the data, so the mean probability stays near it
    assert abs(p.mean() - valid["blunder"].mean()) < 0.03
