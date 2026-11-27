"""Step 4: the decision tree's new settings and readable rules, and the random forest's growing and extra trees."""
import importlib
import re

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.tree import export_text

tree = importlib.import_module("src.04_data_mining.decision_tree.train")
forest = importlib.import_module("src.04_data_mining.random_forest.train")
tune = importlib.import_module("src.04_data_mining.tune")


def moves(n_games=300, plies=20, seed=0):
    rng = np.random.default_rng(seed)
    n = n_games * plies
    a, b = rng.normal(size=n), rng.normal(size=n)
    risk = -3 + 1.2 * a + 0.8 * (b > 0.5) + 0.6 * a * (b > 0)
    return pd.DataFrame({"game_id": np.repeat([f"g{seed}_{i:04d}" for i in range(n_games)], plies),
                         "ply": np.tile(np.arange(plies), n_games), "a": a.astype(np.float32),
                         "b": b.astype(np.float32), "blunder": rng.random(n) < 1 / (1 + np.exp(-risk))})


def test_tree_defaults_fit_the_paper_tree_and_wide_settings_reach_the_tree():
    fit_df = moves()
    plain = tree.fit(fit_df, None, ["a", "b"], 4, 100)
    assert plain.model.tree.criterion == "gini" and plain.model.tree.max_leaf_nodes is None
    wide = tree.fit(fit_df, None, ["a", "b"], 6, 100, criterion="log_loss", min_impurity_decrease=1e-5,
                    max_leaf_nodes=12, shrink=5, ccp_alpha=1e-6)
    t = wide.model.tree
    assert (t.criterion, t.min_impurity_decrease, t.max_leaf_nodes, t.ccp_alpha) == ("log_loss", 1e-5, 12, 1e-6)
    assert wide.info["leaves"] <= 12
    assert set(tree.WIDE) <= set(tune.space_of(tree, "wide"))


def test_less_shrinkage_keeps_leaf_rates_closer_to_their_own_counts():
    fit_df = moves()
    strong = tree.fit(fit_df, None, ["a", "b"], 6, 50, shrink=5000).model
    weak = tree.fit(fit_df, None, ["a", "b"], 6, 50, shrink=1).model
    raw = weak.tree.tree_.value[:, 0, 1]
    assert np.abs(weak.node_p - raw).max() < np.abs(strong.node_p - raw).max()


@pytest.mark.parametrize("leaves", [None, 16])
def test_rules_give_every_leaf_its_own_moves_also_for_a_best_first_tree(leaves):
    fit_df = moves()
    m = tree.fit(fit_df, None, ["a", "b"], None if leaves else 4, 50, max_leaf_nodes=leaves or 0).model
    text = tree.rules(m, ["a", "b"])
    ours = [int(x.replace(",", "")) for x in re.findall(r"\(([\d,]+) moves\)", text)]
    # export_text with weights prints each leaf's move counts in the same order as the rules
    weights = export_text(m.tree, feature_names=["a", "b"], show_weights=True, decimals=2)
    theirs = [round(sum(float(w) for w in ws.split(","))) for ws in re.findall(r"weights: \[([^\]]+)\]", weights)]
    assert ours == theirs and len(ours) == m.tree.get_n_leaves()


def test_a_growing_forest_stops_when_the_held_out_loss_stops_falling():
    fit_df, valid = moves(), moves(seed=1)
    steps = []
    m = forest.fit(fit_df, valid, ["a", "b"], min_samples_leaf=20, grow=True,
                   report=lambda n, loss: steps.append((n, loss)))
    trees = len(m.model.estimators_)
    assert trees % forest.GROW_STEP == 0 and trees <= forest.MAX_TREES
    assert [n for n, _ in steps] == [h["trees"] for h in m.history]
    assert m.info["trees"] == trees
    # the summed tree probabilities are the forest's own
    frame = forest.tree_features(valid, ["a", "b"])
    x = frame.to_numpy(dtype=np.float32)
    own = m.model.predict_proba(frame)[:, 1]
    summed = np.mean([t.predict_proba(x)[:, 1] for t in m.model.estimators_], axis=0)
    assert np.allclose(own, summed)


def test_a_fixed_forest_ignores_the_tuner_and_extra_trees_are_extra():
    fit_df, valid = moves(), moves(seed=1)
    called = []
    m = forest.fit(fit_df, valid, ["a", "b"], n_estimators=30, report=lambda n, loss: called.append(n))
    assert not called and isinstance(m.model, RandomForestClassifier) and len(m.model.estimators_) == 30
    e = forest.fit(fit_df, valid, ["a", "b"], n_estimators=30, extra=True, criterion="log_loss", max_features=0.5)
    assert isinstance(e.model, ExtraTreesClassifier) and e.model.criterion == "log_loss"


def test_the_wide_forest_space_searches_shares_as_numbers():
    space = tune.space_of(forest, "wide")
    assert space["max_features"][0] == "float" and space["grow"] == ("cat", [True])
    assert tune.space_of(forest, "paper")["max_features"][0] == "cat"
