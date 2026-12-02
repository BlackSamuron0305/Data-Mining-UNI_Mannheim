"""Dropped: refit at half the learning rate, count settings checked at refit size. No gain: tuned settings carried over.

tune.py --refit-lr-factor 0.5 and --check-counts (count settings as tuned, times the square root of the ratio of
moves, times the ratio; the best on the held-out games kept).
"""
import math

ROUNDS = ("max_rounds", "max_iter")   # the boosting settings that cap the rounds
# settings in moves, per method (they were COUNTS in each train.py)
COUNTS = {"xgboost": ("min_child_weight",), "gradient_boosting": ("min_samples_leaf",),
          "decision_tree": ("min_samples_leaf",), "random_forest": ("min_samples_leaf",)}


def refit_settings(best, defaults, counts=(), lr_factor=1.0, count_factor=1.0):
    """The settings of the refit: the learning rate times lr_factor, with as many more rounds allowed, and the
    settings that count moves times count_factor."""
    params = dict(best)
    if lr_factor != 1 and "learning_rate" in params:
        params["learning_rate"] = params["learning_rate"] * lr_factor
        for k in ROUNDS:
            if k in params:
                params[k] = int(math.ceil(params[k] / lr_factor))
    if count_factor != 1:
        for k in counts:
            if k in params:
                value = params[k] * count_factor
                params[k] = int(round(value)) if type(defaults[k]) is int else float(value)
    return params


def count_factors(refit_moves, tune_moves):
    """The count settings the check tried: as tuned, times the square root of the ratio, times the ratio."""
    ratio = refit_moves / tune_moves
    if ratio <= 1.5:
        return [1.0]
    return [1.0, math.sqrt(ratio), ratio]


# In tune.py's main(), the refit became a loop over count_factors(...), each candidate fitted on the refit moves and
# scored on the held-out games; the best was kept and the table of all of them went into run.json under
# tuning.refit.count_check.
