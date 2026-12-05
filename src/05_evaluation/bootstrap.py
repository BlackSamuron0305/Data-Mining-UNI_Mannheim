"""95% intervals of log loss, log-loss gain and PR-AUC, from resampling whole games (used by validate.py).

Every run sees the same resamples, so two runs can also be compared in pairs: the difference of their scores on
each resample gives a much narrower interval than two overlapping intervals of the runs on their own.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score

from src.config import SEED
from src.common.metrics import f32, move_loss

CHUNK = 100


def draws(n_games: int, n: int, seed: int = SEED):
    """Blocks of resamples: how often every game is drawn (resamples x games)."""
    rng = np.random.default_rng(seed)
    for start in range(0, n, CHUNK):
        c = min(CHUNK, n - start)
        rows = []
        for _ in range(c):
            rows.append(np.bincount(rng.integers(0, n_games, n_games), minlength=n_games))
        yield np.stack(rows).astype(np.float64)


def steps(p: np.ndarray, bins: int) -> np.ndarray:
    """Step of every prediction: its distinct value, or one of `bins` quantile steps if there are more."""
    u = np.unique(p)
    if len(u) <= bins:
        return np.searchsorted(u, p)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)[1:-1]))
    return np.searchsorted(edges, p, side="right")


def binned_ap(pos: np.ndarray, moves: np.ndarray) -> np.ndarray:
    """Average precision from blunders and moves per step (steps x resamples, lowest step first)."""
    tp = np.cumsum(pos[::-1], axis=0)
    flagged = np.cumsum(moves[::-1], axis=0)
    prec = np.divide(tp, flagged, out=np.zeros_like(tp), where=flagged > 0)
    return (pos[::-1] * prec).sum(axis=0) / tp[-1]


def per_game(codes: np.ndarray, values: np.ndarray, n_games: int) -> np.ndarray:
    return np.bincount(codes, weights=values, minlength=n_games)


SCORES = ("log_loss", "pr_auc")
LOWER_IS_BETTER = {"log_loss"}


def resample(y: np.ndarray, games: np.ndarray, preds: dict[str, np.ndarray], n: int,
             bins: int = 5000) -> tuple[dict, dict]:
    """Log loss and PR-AUC of every run on all moves and on each of n resamples of whole games.

    bins: the most steps of the predictions for the PR-AUC of the resamples. Returns (estimates, resampled):
    estimates[run][score] on all moves, resampled[run][score] one value per resample. Every run gets the same
    resamples, in the same order.
    """
    codes, uniq = pd.factorize(games)
    g = len(uniq)
    y = np.asarray(y, dtype=float)
    moves_g = per_game(codes, np.ones(len(y)), g)

    estimates, resampled = {}, {}
    for run, p in preds.items():
        loss_g = per_game(codes, move_loss(y, p), g)
        s = steps(f32(p), bins)
        k = int(s.max()) + 1
        pos_m = sparse.csr_matrix((y, (s, codes)), shape=(k, g))
        all_m = sparse.csr_matrix((np.ones(len(y)), (s, codes)), shape=(k, g))
        exact = float(average_precision_score(y, p))
        # shift the binned PR-AUC so that it matches the exact one on all moves
        shift = exact - binned_ap(np.asarray(pos_m.sum(axis=1)), np.asarray(all_m.sum(axis=1)))[0]

        got = {"log_loss": [], "pr_auc": []}
        for w in draws(g, n):
            got["log_loss"].append(w @ loss_g / (w @ moves_g))
            wt = np.ascontiguousarray(w.T)
            got["pr_auc"].append(binned_ap(pos_m @ wt, all_m @ wt) + shift)
        estimates[run] = {"log_loss": loss_g.sum() / len(y), "pr_auc": exact}
        resampled[run] = {score: np.concatenate(vals) for score, vals in got.items()}
    return estimates, resampled


def interval_rows(estimates: dict, resampled: dict, base: str | None) -> pd.DataFrame:
    """One row per run and score: the estimate on all moves and its 95% interval; log_loss_gain against base."""
    rows = []
    for run in estimates:
        est = dict(estimates[run])
        got = dict(resampled[run])
        if base is not None:
            est["log_loss_gain"] = estimates[base]["log_loss"] - estimates[run]["log_loss"]
            got["log_loss_gain"] = resampled[base]["log_loss"] - resampled[run]["log_loss"]
        for score, vals in got.items():
            lo, hi = np.nanpercentile(vals, [2.5, 97.5])
            rows.append({"run": run, "score": score, "estimate": est[score], "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def intervals(y: np.ndarray, games: np.ndarray, preds: dict[str, np.ndarray], base: str | None, n: int,
              bins: int) -> pd.DataFrame:
    """One row per run and score: the estimate on all moves and its 95% interval."""
    return interval_rows(*resample(y, games, preds, n, bins), base)


def differences(estimates: dict, resampled: dict, reference: str) -> pd.DataFrame:
    """Every other run minus the reference, on all moves and paired on the same resamples.

    One row per run and score: the difference (run - reference), its 95% interval and the share of resamples in
    which the run is better (lower log loss, higher PR-AUC). An interval that leaves out 0 is a difference larger
    than the chance of which games were drawn.
    """
    rows = []
    for run in estimates:
        if run == reference:
            continue
        for score in SCORES:
            d = resampled[run][score] - resampled[reference][score]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            better = d < 0 if score in LOWER_IS_BETTER else d > 0
            rows.append({"run": run, "reference": reference, "score": score,
                         "difference": estimates[run][score] - estimates[reference][score], "lo": lo, "hi": hi,
                         "share_better": float(better[~np.isnan(d)].mean())})
    return pd.DataFrame(rows)
