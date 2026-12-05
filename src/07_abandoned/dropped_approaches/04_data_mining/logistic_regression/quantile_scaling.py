"""Dropped: logistic regression on quantile-scaled inputs. Worse: ranks flatten the long tails a linear model reads."""
import importlib

encoding = importlib.import_module("src.03_transformation.encoding")

# logistic_regression/train.py scaled the numbers with this instead of encoding.scaler("standard"), run as:
#   tune --method logistic_regression --space wide --fit-options '{"variant": "linear", "transform": "quantile"}'
QUANTILE = encoding.scaler("quantile")
