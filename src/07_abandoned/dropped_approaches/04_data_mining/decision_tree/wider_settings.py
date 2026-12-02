"""Dropped: the tree's entropy, minimum gain, shrinkage and pruning. Worse: a leaf cap tuned on 1M moves underfit.

Best-first growth itself stayed, for the readable 16-leaf tree (decision_tree/train.py, max_leaf_nodes).
"""
from sklearn.tree import DecisionTreeClassifier

from src.common.buckets import SHRINK
from src.config import SEED

DEFAULTS = {"max_depth": 8, "min_samples_leaf": 1000, "criterion": "gini", "min_impurity_decrease": 0.0,
            "max_leaf_nodes": 0, "shrink": SHRINK, "ccp_alpha": 0.0}
WIDE = {"criterion": ("cat", ["gini", "log_loss"]), "min_impurity_decrease": ("float", 1e-7, 1e-3, True),
        "max_leaf_nodes": ("int", 16, 4096, True), "shrink": ("float", 1.0, 1000.0, True),
        "ccp_alpha": ("float", 1e-7, 1e-4, True)}


def tree(max_depth=8, min_samples_leaf=1000, criterion="gini", min_impurity_decrease=0.0, max_leaf_nodes=0,
         ccp_alpha=0.0):
    """The tree the wider fit() grew; shrink went to ShrunkTree in decision_tree/train.py."""
    return DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf, criterion=criterion,
                                  min_impurity_decrease=min_impurity_decrease, max_leaf_nodes=max_leaf_nodes or None,
                                  ccp_alpha=ccp_alpha, random_state=SEED)
