"""Calibration and sampling on made-up games, without the monthly data or a chess engine."""
import importlib
import time

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.metrics import log_loss
from sklearn.preprocessing import MinMaxScaler, StandardScaler

common = importlib.import_module("src.04_data_mining.common")
encoding = importlib.import_module("src.03_transformation.encoding")


def moves(seed=0, n_games=400, plies=20):
    rng = np.random.default_rng(seed)
    n = n_games * plies
    score = rng.choice([0.05, 0.1, 0.2, 0.4], size=n)
    return pd.DataFrame({
        "game_id": np.repeat([f"g{seed}_{i:04d}" for i in range(n_games)], plies),
        "ply": np.tile(np.arange(plies), n_games), "fold": "train", "score": score,
        "blunder": rng.random(n) < score,
    })


class Overconfident:
    """A deliberately wrong probability scale on a known, discrete risk."""

    def predict_proba(self, x):
        p = np.clip(2 * x["score"].to_numpy() + 0.1, 0.001, 0.999)
        return np.column_stack([1 - p, p])


def test_calibration_split_keeps_whole_games_and_all_rows():
    df = moves()
    before = df.copy(deep=True)
    train, cal = common.calibration_split(df)
    assert not set(train["game_id"]) & set(cal["game_id"])
    assert len(train) + len(cal) == len(df)
    assert 0.1 < len(cal) / len(df) < 0.3
    assert train["blunder"].nunique() == cal["blunder"].nunique() == 2
    again_train, again_cal = common.calibration_split(df.sample(frac=1, random_state=2))
    assert set(train["game_id"]) == set(again_train["game_id"])
    assert set(cal["game_id"]) == set(again_cal["game_id"])
    pd.testing.assert_frame_equal(df, before)


@pytest.mark.parametrize("frac", [0, 1, -0.1, 1.1])
def test_calibration_split_rejects_invalid_fractions(frac):
    with pytest.raises(ValueError, match="fraction"):
        common.calibration_split(moves(), frac)


def test_calibration_split_rejects_missing_ids_or_a_single_class():
    with pytest.raises(ValueError, match="game_id"):
        common.calibration_split(moves().assign(game_id=None))
    with pytest.raises(ValueError, match="both classes"):
        common.calibration_split(moves().assign(blunder=False))


@pytest.mark.parametrize("helper", [common.calibration_split, common.downsample])
def test_training_helpers_reject_validation_rows(helper):
    with pytest.raises(ValueError, match="fold=train"):
        helper(moves().assign(fold="valid"))


@pytest.mark.parametrize("bad", [None, 2, "yes"])
def test_sampling_rejects_nonbinary_or_missing_targets(bad):
    df = moves()
    df["blunder"] = df["blunder"].astype(object)
    df.loc[0, "blunder"] = bad
    with pytest.raises(ValueError, match="binary"):
        common.downsample(df, 2500)


def test_downsampling_keeps_every_blunder_and_recovers_class_totals():
    df = moves().set_axis(np.arange(100, 100 + len(moves())))
    before = df.copy(deep=True)
    sample, weights = common.downsample(df, 2500)
    assert len(sample) == len(weights) == 2500
    assert isinstance(sample.index, pd.RangeIndex)
    want = set(map(tuple, df.loc[df["blunder"], common.KEYS].to_numpy()))
    got = set(map(tuple, sample.loc[sample["blunder"], common.KEYS].to_numpy()))
    assert want == got
    y = common.target(sample)
    assert np.all(weights[y == 1] == 1)
    assert np.all(weights[y == 0] > 1)
    assert np.sum(weights[y == 0]) == pytest.approx((~df["blunder"]).sum())
    assert np.average(y, weights=weights) == pytest.approx(df["blunder"].mean())
    pd.testing.assert_frame_equal(df, before)


def test_downsampling_is_reproducible_with_a_seed():
    df = moves()
    first, w = common.downsample(df, 2500, seed=7)
    again, w_again = common.downsample(df, 2500, seed=7)
    other, _ = common.downsample(df, 2500, seed=8)
    pd.testing.assert_frame_equal(first, again)
    np.testing.assert_array_equal(w, w_again)
    assert not first[common.KEYS].equals(other[common.KEYS])


@pytest.mark.parametrize("cap", [None, 8000, 9000])
def test_downsampling_without_a_cap_keeps_every_row(cap):
    df = moves()
    sample, weights = common.downsample(df, cap)
    pd.testing.assert_frame_equal(sample, df)
    np.testing.assert_array_equal(weights, np.ones(len(df)))


@pytest.mark.parametrize("cap", [0, -1, True, 100.5])
def test_downsampling_rejects_invalid_caps(cap):
    with pytest.raises(ValueError, match="positive integer"):
        common.downsample(moves(), cap)


def test_downsampling_rejects_a_cap_that_would_remove_blunders():
    df = moves()
    with pytest.raises(ValueError, match="every blunder"):
        common.downsample(df, int(df["blunder"].sum()))
    with pytest.raises(ValueError, match="both blunders"):
        common.downsample(df.assign(blunder=True))
    with pytest.raises(ValueError, match="nonempty"):
        common.downsample(df.iloc[:0])


def test_isotonic_changes_probabilities_without_changing_the_model():
    train, cal = common.calibration_split(moves())
    raw = common.Fitted(Overconfident(), ["score"], info={"variant": "raw"})
    calibrated = common.calibrate(raw, train, cal)
    valid = moves(seed=1)
    assert calibrated.model is raw.model
    assert raw.calibrator is None and raw.info == {"variant": "raw"}
    assert calibrated.info["calibration_rows"] == len(cal)
    assert log_loss(valid["blunder"], calibrated.predict(valid)) < log_loss(valid["blunder"], raw.predict(valid))
    ordered = valid.sort_values("score")
    assert np.all(np.diff(calibrated.predict(ordered)) >= 0)


def test_calibration_rejects_game_overlap_even_with_different_moves():
    df = moves()
    with pytest.raises(ValueError, match="overlap"):
        common.calibrate(common.Fitted(Overconfident(), ["score"]), df[df["ply"] < 10], df[df["ply"] >= 10])


def test_calibration_rejects_held_out_rows_or_repeated_calibration():
    train, cal = common.calibration_split(moves())
    raw = common.Fitted(Overconfident(), ["score"])
    with pytest.raises(ValueError, match="fold=train"):
        common.calibrate(raw, train, cal.assign(fold="valid"))
    with pytest.raises(ValueError, match="both blunders"):
        common.calibrate(raw, train, cal.assign(blunder=False))
    with pytest.raises(ValueError, match="already"):
        common.calibrate(common.calibrate(raw, train, cal), train, cal)


def test_calibration_prediction_handles_batches_empty_data_and_unseen_scores(monkeypatch):
    train, cal = common.calibration_split(moves())
    fitted = common.calibrate(common.Fitted(Overconfident(), ["score"]), train, cal)
    valid = moves(seed=1).iloc[:100].copy()
    valid.loc[0, "score"], valid.loc[1, "score"] = -10, 10
    whole = fitted.predict(valid)
    monkeypatch.setattr(common, "PREDICT_BATCH", 7)
    np.testing.assert_allclose(fitted.predict(valid), whole)
    assert np.isfinite(whole).all() and np.all((whole >= 0) & (whole <= 1))
    assert fitted.predict(valid.iloc[:0]).shape == (0,)


def test_calibrated_model_round_trips_through_save_run(tmp_path, monkeypatch):
    train, cal = common.calibration_split(moves())
    m = common.calibrate(common.Fitted(Overconfident(), ["score"]), train, cal)
    valid = moves(seed=1).iloc[:100]
    monkeypatch.setattr(common, "RUNS_DIR", tmp_path)
    d = common.save_run("fake", "isotonic", {}, common.predictions(m, {"valid": valid}), time.time(),
                        model=m, extra=m.info)
    back = joblib.load(d / "model.joblib")
    np.testing.assert_allclose(back.predict(valid), m.predict(valid))
    stored = pd.read_parquet(d / "predictions_valid.parquet")
    np.testing.assert_allclose(stored["p"], m.predict(valid))


def test_old_fitted_objects_without_a_calibrator_still_predict():
    m = common.Fitted(Overconfident(), ["score"])
    want = m.predict(moves())
    del m.calibrator
    np.testing.assert_allclose(m.predict(moves()), want)


def test_calibrated_fit_passes_weights_and_keeps_calibration_unsampled():
    seen = {}

    def fit(fit_df, valid_df, cols, sample_weight=None):
        seen.update(df=fit_df.copy(), weights=sample_weight.copy())
        model = DummyClassifier(strategy="prior").fit(fit_df[cols], common.target(fit_df), sample_weight=sample_weight)
        return common.Fitted(model, cols)

    df = moves()
    train, cal = common.calibration_split(df)
    raw, corrected = common.fit_calibrated(fit, df, moves(seed=1).assign(fold="valid"), ["score"], max_moves=2500)
    assert len(seen["df"]) == len(seen["weights"]) == 2500
    assert not set(seen["df"]["game_id"]) & set(cal["game_id"])
    assert np.average(seen["df"]["blunder"], weights=seen["weights"]) == pytest.approx(train["blunder"].mean())
    assert raw.model.class_prior_[1] == pytest.approx(train["blunder"].mean())
    assert corrected.model is raw.model and corrected.info["calibration_rows"] == len(cal)
    assert raw.info["original_fit_rows"] == len(train)


def test_calibrated_fit_does_not_silently_drop_weights():
    def unweighted_fit(fit_df, valid_df, cols):
        return common.Fitted(Overconfident(), cols)

    with pytest.raises(TypeError, match="sample_weight"):
        common.fit_calibrated(unweighted_fit, moves(), moves(seed=1), ["score"], max_moves=2500)


def test_calibrated_fit_rejects_validation_game_overlap_before_training():
    def fit(*args, **kwargs):
        pytest.fail("must reject overlapping games before fitting")

    df = moves()
    with pytest.raises(ValueError, match="validation games overlap"):
        common.fit_calibrated(fit, df, df.iloc[:20], ["score"])


def test_scaler_names_and_minmax_training_range():
    assert isinstance(encoding.scaler(), StandardScaler)
    m = encoding.scaler("minmax").fit([[10.0], [20.0], [30.0]])
    assert isinstance(m, MinMaxScaler)
    np.testing.assert_allclose(m.transform([[10.0], [20.0], [30.0]]).ravel(), [-1, 0, 1])
    assert m.transform([[40.0]])[0, 0] == pytest.approx(2)
    with pytest.raises(ValueError, match="unknown scaler"):
        encoding.scaler("minmx")


@pytest.mark.parametrize("scale", [None, "standard", "quantile", "minmax"])
def test_numeric_prep_accepts_scaler_names_and_keeps_missing_values_finite(scale):
    df = moves().rename(columns={"score": "clock"})
    df["speed"] = pd.Categorical(["blitz"] * len(df), categories=["blitz", "bullet"])
    df.loc[0, "clock"] = np.nan
    prep = common.numeric_prep(["clock", "speed"], scale).fit(df)
    x = prep.transform(df)
    assert x.shape[0] == len(df) and np.isfinite(x).all()
    test = df.iloc[:2].copy()
    test["speed"] = pd.Categorical(["rapid"] * len(test))
    test["clock"] = np.nan
    assert np.isfinite(prep.transform(test)).all()


def test_numeric_prep_still_accepts_a_scaler_object():
    df = moves()
    prep = common.numeric_prep(["score"], MinMaxScaler(feature_range=(-1, 1))).fit(df)
    np.testing.assert_allclose(prep.transform(df).min(), -1)
    np.testing.assert_allclose(prep.transform(df).max(), 1)
