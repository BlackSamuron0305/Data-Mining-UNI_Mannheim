"""The changes of the Model Change Log that held, each tested against the paper's run of its method (the ensemble
against its best member), by the criterion written before the run, on the held-out games.

Usage:  uv run python -m src.04_data_mining.decide [--features engine] [--bootstrap 1000]

A change is kept if, on the held-out games, its paired difference against its reference favours it in log loss or in
PR-AUC with a 95% interval that leaves out 0, and the other score is not clearly worse (its interval does not lie
wholly on the worse side). Changes whose runs do not exist yet are listed as missing. The changes that failed this
test are recorded in the change log, not here.

Writes data/05_evaluation/<selection>/decisions.csv and decisions.md (a table to copy into the change log),
figures/decisions (the intervals of every change) and methods_ranges.tex (the search ranges of every method, for the
paper's methods table).
"""
import argparse
import importlib
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import KEYS, RUNS_DIR, TARGET, VALIDATION_DIR
from src.common.metrics import move_loss
from src.common.plot_style import INK, MUTED, PART_COLOR, WIDTH, save
from .tune import METHODS, method_module, space_of

bootstrap = importlib.import_module("src.05_evaluation.bootstrap")

BOOTSTRAP_BINS = 5000
BEST_SINGLE = "best single run"     # the ensemble's reference: the best run of its members by held-out log loss

# change (as in the change log), the run it is about, its reference; {F} is the feature set
CHANGES = [
    ("Gradient boosting: wider settings", "gradient_boosting/{F}_wide", "gradient_boosting/{F}_tuned"),
    ("Random forest: wider settings, growing", "random_forest/{F}_wide", "random_forest/{F}_tuned"),
    ("Ensemble, stacked", "ensemble/stack", BEST_SINGLE),
    ("Random forest: downsampled", "random_forest/{F}_wide_downsampled", "random_forest/{F}_wide"),
    ("Random forest: isotonic calibration", "random_forest/{F}_wide_calibrated", "random_forest/{F}_wide"),
    ("Logistic regression: products", "logistic_regression/{F}_interactions", "logistic_regression/{F}_linear"),
    ("Logistic regression: quantile scaling", "logistic_regression/{F}_quantile", "logistic_regression/{F}_linear"),
    ("Logistic regression: elastic net", "logistic_regression/{F}_elastic", "logistic_regression/{F}_linear"),
    ("Logistic regression: splines", "logistic_regression/{F}_splines", "logistic_regression/{F}_linear"),
    ("Logistic regression: splines and products", "logistic_regression/{F}_combined",
     "logistic_regression/{F}_linear"),
    ("Naive Bayes: isotonic calibration", "naive_bayes/{F}_calibrated", "naive_bayes/{F}_tuned"),
    ("Naive Bayes: discretised", "naive_bayes/{F}_discrete", "naive_bayes/{F}_tuned"),
    ("Naive Bayes: forward selection", "naive_bayes/{F}_selection", "naive_bayes/{F}_tuned"),
    ("SVM: isotonic calibration", "svm/{F}_isotonic", "svm/{F}_tuned"),
    ("SVM: downsampled", "svm/{F}_downsampled", "svm/{F}_tuned"),
    ("SVM: scaling, class weights, averaging", "svm/{F}_linear_wide", "svm/{F}_tuned"),
    ("SVM: RBF approximation", "svm/{F}_rbf", "svm/{F}_tuned"),
    ("Network: isotonic calibration", "neural_network/{F}_calibrated", "neural_network/{F}_tuned"),
    ("Network: downsampled", "neural_network/{F}_downsampled", "neural_network/{F}_tuned"),
    ("Network: five seeds averaged", "neural_network/{F}_seeds", "neural_network/{F}_tuned"),
    ("Network: learning-rate decay, wider search", "neural_network/{F}_plateau", "neural_network/{F}_tuned"),
]


def held_out(runs):
    """The held-out moves every given run predicted: keys, blunder and one column of probabilities per run."""
    out = None
    for run in runs:
        df = pd.read_parquet(RUNS_DIR / run / "predictions_valid.parquet", columns=KEYS + [TARGET, "p"])
        df = df.rename(columns={"p": run})
        out = df if out is None else out.merge(df.drop(columns=TARGET), on=KEYS, how="inner")
    return out


def best_single(members):
    """The member with the lowest held-out log loss."""
    loss = {}
    for run in members:
        df = pd.read_parquet(RUNS_DIR / run / "predictions_valid.parquet", columns=[TARGET, "p"])
        loss[run] = float(move_loss(df[TARGET], df["p"]).mean())
    return min(loss, key=loss.get)


def verdict(ll, ap):
    """Keep or drop by the change log's criterion, from the log-loss and PR-AUC differences (run minus reference)
    with their 95% intervals."""
    better = ll["hi"] < 0 or ap["lo"] > 0
    worse = ll["lo"] > 0 or ap["hi"] < 0
    if better and not worse:
        return "Keep"
    return "Drop"


def decide(changes, n_boot):
    """One row per change whose runs exist: both differences with intervals, and the verdict; then the missing."""
    pairs, missing = [], []
    for change, run, ref in changes:
        if ref == BEST_SINGLE:
            path = RUNS_DIR / run / "run.json"
            if not path.exists():
                missing.append(change)
                continue
            ref = best_single(json.loads(path.read_text(encoding="utf-8"))["members"])
        if (RUNS_DIR / run / "predictions_valid.parquet").exists() and \
                (RUNS_DIR / ref / "predictions_valid.parquet").exists():
            pairs.append((change, run, ref))
        else:
            missing.append(change)
    rows = []
    if pairs:
        runs = list(dict.fromkeys(r for _, run, ref in pairs for r in (run, ref)))
        moves = held_out(runs)
        preds = {r: moves[r].to_numpy() for r in runs}
        est, resampled = bootstrap.resample(moves[TARGET].to_numpy(), moves["game_id"].to_numpy(), preds, n_boot,
                                            BOOTSTRAP_BINS)
        for change, run, ref in pairs:
            row = {"change": change, "run": run, "reference": ref, "moves": len(moves)}
            got = {}
            for score in ("log_loss", "pr_auc"):
                d = resampled[run][score] - resampled[ref][score]
                lo, hi = np.nanpercentile(d, [2.5, 97.5])
                got[score] = {"difference": est[run][score] - est[ref][score], "lo": lo, "hi": hi}
                row[f"{score}_difference"], row[f"{score}_lo"], row[f"{score}_hi"] = got[score].values()
            row["decision"] = verdict(got["log_loss"], got["pr_auc"])
            rows.append(row)
    return pd.DataFrame(rows), missing


def markdown(table, missing):
    """The decisions as a table for the change log."""
    lines = ["| Change | Run against reference | Log loss (95% interval) | PR-AUC (95% interval) | Decision |",
             "| --- | --- | --- | --- | --- |"]
    for r in table.itertuples():
        lines.append(f"| {r.change} | `{r.run}` against `{r.reference}` | {r.log_loss_difference:+.4f} "
                     f"({r.log_loss_lo:+.4f} to {r.log_loss_hi:+.4f}) | {r.pr_auc_difference:+.4f} "
                     f"({r.pr_auc_lo:+.4f} to {r.pr_auc_hi:+.4f}) | {r.decision} |")
    if missing:
        lines += ["", "Not run yet: " + "; ".join(missing) + "."]
    return "\n".join(lines) + "\n"


def figure(table):
    """Each change's paired differences with 95% intervals; right of 0 favours the change."""
    n = len(table)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 0.8 + 0.24 * n), sharey=True, layout="constrained")
    for ax, score, label, flip in zip(axes, ("log_loss", "pr_auc"), ("log loss", "PR-AUC"), (-1, 1)):
        for i, r in enumerate(table.itertuples()):
            lo, hi = sorted((flip * getattr(r, f"{score}_lo"), flip * getattr(r, f"{score}_hi")))
            color = PART_COLOR["train"] if r.decision == "Keep" else MUTED
            ax.plot([lo, hi], [i, i], color=color, lw=1.6)
            ax.plot(flip * getattr(r, f"{score}_difference"), i, "o", color=color, ms=3.5)
        ax.axvline(0, color=INK, lw=.8)
        ax.set_xlabel(f"{label}: better →")
    axes[0].set_yticks(range(n), table["change"])
    axes[0].invert_yaxis()
    fig.suptitle("Each change against its own reference, held-out games (blue: kept)", color=MUTED, fontsize=7)
    return fig


NAMES = {"naive_bayes": "Naive Bayes", "logistic_regression": "Logistic regression", "svm": "Linear SVM",
         "decision_tree": "Decision tree", "random_forest": "Random forest", "gradient_boosting": "Gradient boosting",
         "xgboost": "XGBoost", "neural_network": "Neural network"}


def tex_number(v):
    """A range end as the paper writes it: small powers of ten as 10^k, thousands with a comma."""
    if 0 < v < 0.01 and v == 10.0 ** round(np.log10(v)):
        return f"$10^{{{int(round(np.log10(v)))}}}$"
    if v >= 1000:
        return f"{v:,.0f}"
    return f"{v:g}"


def tex_ranges(space):
    """One setting's search range as text for the methods table."""
    parts = []
    for k, spec in space.items():
        name = k.replace("_", " ")
        if spec[0] == "cat":
            parts.append(f"{name}: " + ", ".join(str(v).replace("_", " ") for v in spec[1]))
        else:
            parts.append(f"{name} {tex_number(spec[1])}--{tex_number(spec[2])}" + (" (log)" if spec[3] else ""))
    return "; ".join(parts)


def methods_ranges():
    """LaTeX rows of every method's search ranges: the paper's, and what --space wide adds."""
    rows = []
    for method in METHODS:
        mod = method_module(method)
        wide = {k: v for k, v in space_of(mod, "wide").items() if k not in mod.SPACE or mod.SPACE[k] != v}
        text = tex_ranges(mod.SPACE)
        if wide:
            text += " \\\\\n    \\quad wide adds & " + tex_ranges(wide)
        rows.append(f"    {NAMES[method]} & {text} \\\\")
    return "\n".join(rows) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="engine")
    ap.add_argument("--bootstrap", type=int, default=1000, help="resamples of the held-out games")
    args = ap.parse_args()

    changes = [(c, run.format(F=args.features), ref.format(F=args.features)) for c, run, ref in CHANGES]
    table, missing = decide(changes, args.bootstrap)
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    (VALIDATION_DIR / "methods_ranges.tex").write_text(methods_ranges(), encoding="utf-8")
    text = markdown(table, missing)
    (VALIDATION_DIR / "decisions.md").write_text(text, encoding="utf-8")
    print(text)
    if len(table):
        table.to_csv(VALIDATION_DIR / "decisions.csv", index=False)
        save(figure(table), VALIDATION_DIR / "figures", "decisions")
        plt.close("all")
    print(f"{VALIDATION_DIR}: decisions.md, decisions.csv, figures/decisions, methods_ranges.tex")


if __name__ == "__main__":
    main()
