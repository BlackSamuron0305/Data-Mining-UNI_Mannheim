"""Dropped: naive Bayes on binned inputs. Ranked better, but 33 multiplied bin rates push p to 0 or 1."""
import numpy as np
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OrdinalEncoder

from src.config import SEED

# searched with ALPHA, the Laplace smoothing
N_BINS = ("int", 10, 30, False)
ALPHA = ("float", 1e-2, 10.0, True)


class Bins:
    """One code per feature: missing 0, unknown 1, then the quantile bin (numbers) or the category (categories)."""

    def __init__(self, n_bins=20, categorical=()):
        self.n_bins = n_bins
        self.categorical = categorical

    def fit(self, x, y=None):
        self.cols = list(x.columns)
        self.cat_cols = [c for c in x if c in self.categorical]
        self.binners = {}
        self.min_categories = np.zeros(len(self.cols), dtype=np.int64)
        for i, c in enumerate(self.cols):
            if c in self.cat_cols:
                continue
            values = x[c].to_numpy(dtype=np.float64, na_value=np.nan)
            observed = values[~np.isnan(values)].reshape(-1, 1)
            self.binners[c] = KBinsDiscretizer(n_bins=self.n_bins, encode="ordinal", strategy="quantile",
                                               random_state=SEED).fit(observed)
            self.min_categories[i] = int(self.binners[c].n_bins_[0]) + 2
        if self.cat_cols:
            self.encoder = OrdinalEncoder(dtype=np.int32, handle_unknown="use_encoded_value", unknown_value=-1,
                                          encoded_missing_value=-2).fit(x[self.cat_cols].astype(object))
            for j, c in enumerate(self.cat_cols):
                self.min_categories[self.cols.index(c)] = len(self.encoder.categories_[j]) + 2
        return self

    def transform(self, x):
        out = np.zeros((len(x), len(self.cols)), dtype=np.int32)
        for c, binner in self.binners.items():
            values = x[c].to_numpy(dtype=np.float64, na_value=np.nan)
            observed = ~np.isnan(values)
            out[observed, self.cols.index(c)] = binner.transform(values[observed].reshape(-1, 1)).ravel() + 2
        if self.cat_cols:
            codes = self.encoder.transform(x[self.cat_cols].astype(object)) + 2
            out[:, [self.cols.index(c) for c in self.cat_cols]] = codes
        return out


def model(bins, alpha=1.0):
    """Categorical naive Bayes over the codes, with Laplace smoothing alpha."""
    return Pipeline([("bins", bins), ("nb", CategoricalNB(alpha=alpha, min_categories=bins.min_categories))])
