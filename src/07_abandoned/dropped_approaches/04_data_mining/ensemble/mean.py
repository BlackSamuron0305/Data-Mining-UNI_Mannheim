"""Dropped: the averaged ensemble. Worse than the stack, which weighs its members by how good they are."""
import numpy as np


def mean_of_log_odds(x_valid, x_test):
    """The averaged ensemble's probabilities on the held-out and the test moves, from the members' log-odds (one
    column per member)."""
    return 1 / (1 + np.exp(-x_valid.mean(axis=1))), 1 / (1 + np.exp(-x_test.mean(axis=1)))
