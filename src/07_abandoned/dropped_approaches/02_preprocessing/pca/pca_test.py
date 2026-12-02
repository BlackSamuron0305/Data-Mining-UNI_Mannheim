"""Dropped: PCA. It lowered logistic regression at every size and left plain naive Bayes below our tuned one.

Logistic regression (the C of its tuned run) and plain Gaussian naive Bayes, without PCA and with 5, 10, 20 or 95 % of
the variance in components, fitted on about 3 million training moves (whole games).

Usage:  uv run python -m src.07_abandoned.dropped_approaches.02_preprocessing.pca.pca_test
Output: results/results.csv next to this file
"""
import importlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline

from src.config import DATA, SEED

common = importlib.import_module("src.04_data_mining.common")
RUNS = DATA / "04_data_mining" / "stratified"
OUT = Path(__file__).parent / "results"
FIT_MOVES = 3_000_000
COMPONENTS = [None, 5, 10, 20, 0.95]     # None: no PCA; 0.95: as many components as 95% of the variance needs


def tuned_c(features):
    run = json.loads((RUNS / "logistic_regression" / f"{features}_tuned" / "run.json").read_text(encoding="utf-8"))
    return run["params"]["C"]


def model(kind, cols, k, c):
    steps = [("prep", common.numeric_prep(cols))]
    if k is not None:
        steps.append(("pca", PCA(n_components=k, random_state=SEED)))
    if kind == "logistic_regression":
        steps.append(("m", LogisticRegression(C=c, max_iter=2000, random_state=SEED)))
    else:
        steps.append(("m", GaussianNB()))
    return Pipeline(steps)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for features in ("context", "engine"):
        cols = common.columns(features)
        train = common.load("train", features)
        fit_df, valid_df = common.folds(train)
        fit_df = common.cap_moves(fit_df, FIT_MOVES)
        test_df = common.load("test", features)
        parts = {"valid": valid_df, "test": test_df}
        c = tuned_c(features)
        for kind in ("logistic_regression", "naive_bayes"):
            for k in COMPONENTS:
                t0 = time.time()
                m = model(kind, cols, k, c)
                m.fit(common.features(fit_df, cols), common.target(fit_df))
                used = m["pca"].n_components_ if k is not None else m["prep"].transform(
                    common.features(fit_df.head(1), cols)).shape[1]
                row = {"features": features, "model": kind, "pca": "none" if k is None else str(k),
                       "columns_used": int(used)}
                for part, df in parts.items():
                    p = m.predict_proba(common.features(df, cols))[:, 1]
                    y = common.target(df)
                    row[f"pr_auc_{part}"] = average_precision_score(y, p)
                    row[f"log_loss_{part}"] = log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))
                row["seconds"] = round(time.time() - t0, 1)
                rows.append(row)
                print(row, flush=True)
        del train, fit_df, valid_df, test_df
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "results.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
