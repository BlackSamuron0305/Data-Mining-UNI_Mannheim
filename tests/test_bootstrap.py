"""Step 5: intervals and paired differences from resampling whole games (bootstrap.py)."""
import importlib

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from src.common.metrics import move_loss

bootstrap = importlib.import_module("src.05_evaluation.bootstrap")

# resamples
N = 200
BINS = 5000


def moves(n_games=400, plies=20, rate=0.06):
    """Made-up test moves: a blunder flag, the game of every move and a signal the runs can see."""
    rng = np.random.default_rng(1)
    n = n_games * plies
    signal = rng.normal(size=n)
    y = (rng.random(n) < rate * np.exp(signal) / np.exp(signal).mean()).astype(float)
    games = np.repeat([f"g{i:04d}" for i in range(n_games)], plies)
    return y, games, signal


def runs(y, signal):
    """A good run (sees the signal), a weaker one (sees it with noise) and the constant rate as the baseline."""
    rng = np.random.default_rng(2)
    good = 1 / (1 + np.exp(-(np.log(y.mean() / (1 - y.mean())) + signal)))
    weak = 1 / (1 + np.exp(-(np.log(y.mean() / (1 - y.mean())) + 0.5 * signal + rng.normal(size=len(y)))))
    return {"base": np.full(len(y), y.mean()), "good": good, "weak": weak}


@pytest.fixture(scope="module")
def resampled():
    y, games, signal = moves()
    preds = runs(y, signal)
    est, res = bootstrap.resample(y, games, preds, N, BINS)
    return y, games, preds, est, res


def test_estimates_are_the_scores_on_all_moves(resampled):
    y, _, preds, est, res = resampled
    for run, p in preds.items():
        assert est[run]["log_loss"] == pytest.approx(move_loss(y, p).mean())
        assert est[run]["pr_auc"] == pytest.approx(average_precision_score(y, p))
        assert len(res[run]["log_loss"]) == N and len(res[run]["pr_auc"]) == N


def test_intervals_hold_the_estimate_and_the_gain_against_the_baseline(resampled):
    _, _, _, est, res = resampled
    iv = bootstrap.interval_rows(est, res, "base").set_index(["run", "score"])
    assert set(iv.index.get_level_values("score")) == {"log_loss", "pr_auc", "log_loss_gain"}
    for run in est:
        for score in ("log_loss", "pr_auc"):
            r = iv.loc[(run, score)]
            assert r["lo"] <= r["estimate"] <= r["hi"]
    gain = iv.loc[("good", "log_loss_gain")]
    assert gain["estimate"] == pytest.approx(est["base"]["log_loss"] - est["good"]["log_loss"])
    assert iv.loc[("base", "log_loss_gain"), "estimate"] == 0


def test_intervals_wrapper_matches_the_two_steps(resampled):
    y, games, preds, est, res = resampled
    direct = bootstrap.intervals(y, games, preds, "base", N, BINS)
    pd.testing.assert_frame_equal(direct, bootstrap.interval_rows(est, res, "base"))


def test_without_a_baseline_there_is_no_gain(resampled):
    _, _, _, est, res = resampled
    iv = bootstrap.interval_rows(est, res, None)
    assert set(iv["score"]) == {"log_loss", "pr_auc"}


def test_differences_are_paired_and_signed_run_minus_reference(resampled):
    _, _, _, est, res = resampled
    diff = bootstrap.differences(est, res, "good").set_index(["run", "score"])
    assert "good" not in diff.index.get_level_values("run")
    for run in ("base", "weak"):
        for score in ("log_loss", "pr_auc"):
            r = diff.loc[(run, score)]
            assert r["difference"] == pytest.approx(est[run][score] - est["good"][score])
            assert r["lo"] <= r["difference"] <= r["hi"]
    # the weaker run is clearly worse: higher log loss, lower PR-AUC, in (nearly) every resample
    weak_ll = diff.loc[("weak", "log_loss")]
    weak_ap = diff.loc[("weak", "pr_auc")]
    assert weak_ll["lo"] > 0 and weak_ll["share_better"] < 0.05
    assert weak_ap["hi"] < 0 and weak_ap["share_better"] < 0.05


def test_pairing_is_narrower_than_two_separate_intervals(resampled):
    _, _, _, est, res = resampled
    iv = bootstrap.interval_rows(est, res, None).set_index(["run", "score"])
    diff = bootstrap.differences(est, res, "good").set_index(["run", "score"])
    paired = diff.loc[("weak", "pr_auc"), "hi"] - diff.loc[("weak", "pr_auc"), "lo"]
    separate = sum(iv.loc[(run, "pr_auc"), "hi"] - iv.loc[(run, "pr_auc"), "lo"] for run in ("good", "weak"))
    assert paired < separate


def test_a_run_against_its_copy_gets_the_same_resamples_and_differs_by_nothing(resampled):
    y, games, preds, _, _ = resampled
    est, res = bootstrap.resample(y, games, {"good": preds["good"], "copy": preds["good"].copy()}, 50, BINS)
    for score in ("log_loss", "pr_auc"):
        assert np.array_equal(res["good"][score], res["copy"][score])
    diff = bootstrap.differences(est, res, "good")
    assert (diff[["difference", "lo", "hi", "share_better"]] == 0).all().all()


def test_resamples_keep_the_moves_of_a_game_together():
    """Every game holds the same moves: drawing whole games always gives the same scores, drawing single moves would
    not (the share of blunders would change)."""
    n_games, plies = 50, 10
    y = np.tile(np.r_[1.0, np.zeros(plies - 1)], n_games)
    p = np.tile(np.r_[0.3, 0.3, np.full(plies - 2, 0.1)], n_games)
    games = np.repeat([f"g{i:02d}" for i in range(n_games)], plies)
    est, res = bootstrap.resample(y, games, {"run": p}, 50)
    for score in ("log_loss", "pr_auc"):
        assert np.allclose(res["run"][score], est["run"][score])
