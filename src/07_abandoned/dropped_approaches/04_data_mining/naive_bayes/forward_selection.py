"""Dropped: forward feature selection for naive Bayes. Worse: its 8 features lost more than independence cost."""
import numpy as np

from src.common.metrics import move_loss


def forward_select(x_fit, y_fit, x_valid, y_valid, groups, model, max_features=10, min_gain=1e-4):
    """The best first feature, then each addition that lowers the held-out log loss by min_gain.

    groups: the columns of the prepared inputs that belong to each original feature; model() a fresh GaussianNB.
    Run on 100,000 fitting and 100,000 held-out moves (whole games).
    """
    selected, remaining, best = [], list(groups), np.inf
    while remaining and len(selected) < max_features:
        losses = {}
        for c in remaining:
            idx = [i for f in selected + [c] for i in groups[f]]
            p = model().fit(x_fit[:, idx], y_fit).predict_proba(x_valid[:, idx])[:, 1]
            losses[c] = float(move_loss(y_valid, p).mean())
        c = min(losses, key=losses.get)
        if selected and losses[c] > best - min_gain:
            break
        selected.append(c)
        remaining.remove(c)
        best = losses[c]
    return selected
