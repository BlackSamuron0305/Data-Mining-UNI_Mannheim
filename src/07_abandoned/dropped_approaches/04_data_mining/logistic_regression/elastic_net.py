"""Dropped: elastic net for logistic regression. No effect: the search chose l1_ratio 0, plain L2, for 33 features."""
from sklearn.linear_model import LogisticRegression

from src.config import SEED

L1_RATIO = ("float", 0.0, 1.0, False)   # searched beside C with tune.py --space wide


def model(C=1.0, l1_ratio=0.0):
    """The logistic regression of logistic_regression/train.py with an L1 share in the penalty."""
    return LogisticRegression(C=C, l1_ratio=l1_ratio, solver="saga" if l1_ratio > 0 else "lbfgs", max_iter=2000,
                              random_state=SEED)
