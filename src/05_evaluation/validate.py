"""Validation - score every training run on the same moves.

Usage:  uv run python -m src.05_evaluation.validate [--with SELECTION ...] [--best RUN] [--reference RUN]
            [--bootstrap N]

Scores every run in data/04_data_mining/<selection>/ on its own moves and on the moves that every run predicted, against the baseline
bucket_rate/month, and writes the tables, intervals, figures and error analysis to data/05_evaluation/<selection>/.
The intervals come with paired differences: every run minus the reference run (default: the best run) on the same
resampled games, for the held-out training games (choose on these) and the test games (report these), in
differences.csv.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.config import CFG, RUNS_DIR, RUNS_ROOT, SELECTION, SELECTION_DIR, SELECTION_ROOT, VALIDATION_DIR
from src.config import KEYS, TARGET
from src.common.server import ensure
from src.common.metrics import best_cutoff, calibration, decisions, move_loss, operating_points, scores, top_name
from . import bootstrap, errors, figures, report_assets
from .groups import DIMENSIONS, SOURCE, aligned, bands, positions

EV = CFG["evaluation"]
PARTS = ("valid", "test")
K = EV["top_share"]
TOP = top_name(K)
SHOWN = ["log_loss", "log_loss_gain", "brier_skill_vs_baseline", "roc_auc", "pr_auc", "ece",
         "accuracy", "precision", "recall", "f1", "f05", "mcc", "balanced_accuracy",
         f"precision_{TOP}", f"recall_{TOP}", f"lift_{TOP}"]


def find_runs(runs_dir: Path | None = None, label: str = "") -> dict[str, dict]:
    if runs_dir is None:
        runs_dir = RUNS_DIR
    runs = {}
    for meta in sorted(runs_dir.glob("*/*/run.json")):
        info = json.loads(meta.read_text(encoding="utf-8"))
        name = f"{meta.parent.parent.name}/{meta.parent.name}"
        if label:
            name = f"{label}:{name}"
        runs[name] = {"dir": meta.parent, **info}
    return runs


def test_games(selection_dir: Path) -> set[str]:
    step = f"the selection (uv run python -m src.01_selection.sampling.select --run {selection_dir.name})"
    path = ensure(selection_dir / "games.csv", step)
    g = pd.read_csv(path, usecols=["game_id", "split"])
    return set(g.loc[g["split"] == "test", "game_id"])


def other_runs(specs: list[str]) -> dict[str, dict]:
    """The runs of the selections given with --with, if they have the same test games as this one."""
    out = {}
    if not specs:
        return out
    mine = test_games(SELECTION_DIR)
    for label in specs:
        theirs = test_games(SELECTION_ROOT / label)
        if theirs != mine:
            raise ValueError(f"{label} has other test games than {SELECTION} ({len(theirs ^ mine):,} differ): the "
                             "runs cannot be compared.")
        runs_dir = RUNS_ROOT / label
        runs = find_runs(runs_dir, label)
        if not runs:
            raise FileNotFoundError(f"no runs in {runs_dir}")
        out.update(runs)
    return out


def baseline_of(runs: dict) -> str | None:
    if "bucket_rate/month" in runs:
        return "bucket_rate/month"
    for r in runs:
        if r.startswith("bucket_rate/"):
            return r
    return None


def predictions(info: dict, part: str) -> pd.DataFrame:
    df = pd.read_parquet(info["dir"] / f"predictions_{part}.parquet", columns=KEYS + [TARGET, "p"])
    df["p"] = df["p"].astype(np.float32)
    return df


def common_moves(runs: dict, part: str) -> pd.DataFrame | None:
    """One row per move that every run predicted: keys, blunder and one column of predictions per run."""
    out = None
    for run, info in runs.items():
        df = predictions(info, part).rename(columns={"p": run})
        if out is None:
            out = df
        else:
            out = out.merge(df.drop(columns=TARGET), on=KEYS, how="inner")
    return out


def cutoffs(runs: dict) -> tuple[dict[str, float], dict[str, float]]:
    """Per run: the cut-off with the highest F1 and the log loss, both on its own valid moves."""
    cut = {}
    loss = {}
    for run, info in runs.items():
        v = predictions(info, "valid")
        cut[run] = best_cutoff(v[TARGET], v["p"])
        loss[run] = float(move_loss(v[TARGET], v["p"]).mean())
    return cut, loss


def chosen(valid_loss: pd.Series, base: str | None, n: int) -> list[str]:
    """The baseline and the best run of every method by valid log loss, the best n methods (no ablation runs)."""
    rest = valid_loss.drop(base, errors="ignore")
    best_of_method = {}
    for run, loss in rest.items():
        method = run.rsplit("/", 1)[0]
        if method == "ablation":
            continue
        if method not in best_of_method or loss < rest[best_of_method[method]]:
            best_of_method[method] = run
    best_runs = [best_of_method[m] for m in sorted(best_of_method)]
    picked = rest[best_runs].sort_values().index[:n].tolist()
    if base is not None:
        return [base] + picked
    return picked


def subgroup_scores(common: pd.DataFrame, runs: list[str], base: str | None) -> pd.DataFrame:
    """Scores of the runs per subgroup (at least evaluation.min_moves moves)."""
    rows = []
    for dim in DIMENSIONS:
        if dim not in common:
            continue
        for group, g in common.groupby(dim, observed=True):
            if len(g) < EV["min_moves"] or not 0 < g[TARGET].mean() < 1:
                continue
            y = g[TARGET].to_numpy(dtype=float)
            b = np.nan
            if base is not None:
                b = move_loss(y, g[base]).mean()
            for run in runs:
                ll = move_loss(y, g[run]).mean()
                ap = average_precision_score(y, g[run])
                rows.append({"run": run, "dimension": dim, "group": str(group), "moves": len(g),
                             "rate": y.mean(), "mean_p": float(g[run].mean()), "log_loss": ll,
                             "gain_pct": 100 * (b - ll) / b, "pr_auc": ap, "pr_auc_over_rate": ap / y.mean()})
    return pd.DataFrame(rows)


def score_part(runs: dict, part: str, base: str | None, cut: dict) -> tuple[list, list, list, pd.DataFrame]:
    """Scores of every run on one part: on its own moves and on the common moves."""
    results, by_speed, cal = [], [], []
    for run_name, info in runs.items():
        df = predictions(info, part)
        row = {"run": run_name, "part": part, "moves_on": "own"}
        row.update(scores(df[TARGET], df["p"]))
        row.update(decisions(df[TARGET], df["p"], cut[run_name], K))
        results.append(row)

    common = common_moves(runs, part)
    if part == "test":
        pos = positions(part, SOURCE, common["game_id"])
    else:
        pos = positions(part, ["speed"], common["game_id"])
    if pos is not None:
        pos = aligned(common, pos)
        if set(SOURCE) <= set(pos.columns):
            common = common.join(bands(pos))
        else:
            common = common.join(pos[["speed"]])

    y = common[TARGET].to_numpy()
    b = None
    if base is not None:
        b = scores(y, common[base])
    for run_name in runs:
        s = scores(y, common[run_name])
        if b is not None:
            s["log_loss_gain"] = b["log_loss"] - s["log_loss"]
            s["brier_skill_vs_baseline"] = 1 - s["brier"] / b["brier"]
        row = {"run": run_name, "part": part, "moves_on": "common"}
        row.update(s)
        row.update(decisions(y, common[run_name], cut[run_name], K))
        results.append(row)
        c = calibration(y, common[run_name].to_numpy(dtype=float))
        cal.append(c.assign(run=run_name, part=part))
        if "speed" in common:
            for speed, g in common.groupby("speed", observed=True):
                speed_row = {"run": run_name, "part": part, "speed": speed}
                speed_row.update(scores(g[TARGET], g[run_name]))
                by_speed.append(speed_row)
    return results, by_speed, cal, common


def fmt(v) -> str:
    if pd.isna(v):
        return ""
    return f"{v:.4f}"


def table(res: pd.DataFrame, part: str) -> list[str]:
    t = res[(res["part"] == part) & (res["moves_on"] == "common")].sort_values("log_loss")
    lines = [f"## {part} ({int(t['moves'].iloc[0]):,} moves, blunder rate {100 * t['rate'].iloc[0]:.2f}%)", "",
             "| run | " + " | ".join(SHOWN) + " |", "|:--|" + "--:|" * len(SHOWN)]
    for _, r in t.iterrows():
        values = [fmt(r.get(c, np.nan)) for c in SHOWN]
        lines.append(f"| {r['run']} | " + " | ".join(values) + " |")
    lines.append("")
    return lines


def interval_table(iv: pd.DataFrame, order: list[str]) -> list[str]:
    cols = []
    for c in ("log_loss", "log_loss_gain", "pr_auc"):
        if c in set(iv["score"]):
            cols.append(c)
    lines = ["| run | " + " | ".join(cols) + " |", "|:--|" + "--:|" * len(cols)]
    w = iv.set_index(["run", "score"])
    for run in order:
        values = []
        for c in cols:
            values.append(f"{w.loc[(run, c), 'estimate']:.4f} ({w.loc[(run, c), 'lo']:.4f} to "
                          f"{w.loc[(run, c), 'hi']:.4f})")
        lines.append(f"| {run} | " + " | ".join(values) + " |")
    return lines


def difference_table(diff: pd.DataFrame, order: list[str]) -> list[str]:
    """Paired differences against the reference: run - reference with its 95% interval and the share better."""
    lines = ["| run | log loss difference | better in | PR-AUC difference | better in |", "|:--|--:|--:|--:|--:|"]
    w = diff.set_index(["run", "score"])
    for run in order:
        if (run, "log_loss") not in w.index:
            continue
        values = []
        for score in bootstrap.SCORES:
            r = w.loc[(run, score)]
            values.append(f"{r['difference']:+.4f} ({r['lo']:+.4f} to {r['hi']:+.4f})")
            values.append(f"{r['share_better']:.0%}")
        lines.append(f"| {run} | " + " | ".join(values) + " |")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--with", dest="others", action="append", default=[], metavar="SELECTION",
                    help="also score the runs of another selection, e.g. stratified_balanced (test part only)")
    ap.add_argument("--best", metavar="RUN", help="the run of the error analysis, e.g. gradient_boosting/context "
                    "(default: the lowest valid log loss)")
    ap.add_argument("--reference", metavar="RUN", help="the run every other run is compared with in pairs, e.g. "
                    "xgboost/engine_tuned (default: the best run)")
    ap.add_argument("--bootstrap", type=int, metavar="N", help=f"resamples of the held-out and test games for the "
                    f"intervals and paired differences (default {EV['bootstrap']}; 0 = none)")
    args = ap.parse_args()
    run(args.others, args.best, args.bootstrap, args.reference)


def run(others: list[str] | None = None, best: str | None = None, n_boot: int | None = None,
        reference: str | None = None) -> None:
    others = others or []
    if n_boot is None:
        n_boot = EV["bootstrap"]
    runs = find_runs()
    if not runs:
        raise FileNotFoundError(f"no runs in {RUNS_DIR}: train a model first (README.md)")
    runs.update(other_runs(others))
    if best is not None and best not in runs:
        raise ValueError(f"--best {best!r} is not a run; runs: {', '.join(runs)}")
    if reference is not None and reference not in runs:
        raise ValueError(f"--reference {reference!r} is not a run; runs: {', '.join(runs)}")

    if others:
        # the other folders have other training games: only the test part can be compared
        parts = ("test",)
        labels = others
        out_dir = VALIDATION_DIR / ("with_" + "_".join(labels))
    else:
        parts = PARTS
        out_dir = VALIDATION_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    base = baseline_of(runs)
    cut, own_valid_loss = cutoffs(runs)
    results, by_speed, cal = [], [], []
    commons = {}
    for part in parts:
        r, s, c, commons[part] = score_part(runs, part, base, cut)
        results += r
        by_speed += s
        cal += c
    # from here on, common holds the common test moves
    common = commons["test"]
    y = common[TARGET].to_numpy()

    res = pd.DataFrame(results)
    res.to_csv(out_dir / "results.csv", index=False)
    pd.DataFrame(by_speed).to_csv(out_dir / "by_speed.csv", index=False)
    pd.concat(cal, ignore_index=True).to_csv(out_dir / "calibration.csv", index=False)

    vc = res[(res["part"] == "valid") & (res["moves_on"] == "common")]
    if len(vc):
        valid_loss = vc.set_index("run")["log_loss"]
    else:
        # --with: the other selections have other held-out games, so choose among this selection's runs only
        mine = {}
        for r, loss in own_valid_loss.items():
            if ":" not in r:
                mine[r] = loss
        valid_loss = pd.Series(mine)
    drawn = chosen(valid_loss, base, EV["plot_runs"])
    by_flag = best is not None
    if best is None:
        best = valid_loss.idxmin()

    if reference is None:
        reference = best
    iv = None
    diff = None
    if n_boot > 0:
        # paired differences on both parts: choose between runs on valid, report test
        diffs = []
        for part, moves in commons.items():
            preds = {}
            for r in runs:
                preds[r] = moves[r].to_numpy()
            est, resampled = bootstrap.resample(moves[TARGET].to_numpy(), moves["game_id"].to_numpy(), preds, n_boot)
            if part == "test":
                iv = bootstrap.interval_rows(est, resampled, base)
                iv.to_csv(out_dir / "intervals.csv", index=False)
            diffs.append(bootstrap.differences(est, resampled, reference).assign(part=part))
            del resampled
        diff = pd.concat(diffs, ignore_index=True)
        diff.to_csv(out_dir / "differences.csv", index=False)
        (out_dir / "figures").mkdir(parents=True, exist_ok=True)
        figures.differences(diff, reference, out_dir / "figures")
    del commons
    sub = None
    if "phase" in common:
        sub = subgroup_scores(common, drawn, base)
        sub.to_csv(out_dir / "by_subgroup.csv", index=False)
    drawn_preds = {}
    for r in drawn:
        drawn_preds[r] = common[r].to_numpy()
    figs = figures.draw(y, drawn_preds, base, cut, sub, K, out_dir / "figures")
    del common

    op_frames = []
    best_v = None
    best_t = None
    for r in dict.fromkeys([best] + drawn):
        v_df = predictions(runs[r], "valid")
        t_df = predictions(runs[r], "test")
        op_r = operating_points(v_df[TARGET], v_df["p"], t_df[TARGET], t_df["p"])
        op_r.insert(0, "run", r)
        op_frames.append(op_r)
        if r == best:
            best_v, best_t = v_df, t_df
    op_all = pd.concat(op_frames, ignore_index=True)
    op_all.to_csv(out_dir / "operating_points.csv", index=False)
    best_op_df = op_all[op_all["run"] == best].copy()

    own = best_t.copy()
    pos = positions("test", SOURCE + errors.FEATURES)
    if pos is not None:
        own = own.join(aligned(own, pos))
        if set(SOURCE) <= set(own.columns):
            own = own.drop(columns="speed").join(bands(own))
    errors.analyse(best, own, cut[best], out_dir / "errors")
    del own, pos

    cut_f1_best = best_cutoff(best_v[TARGET], best_v["p"], "f1")
    cut_f05_best = best_cutoff(best_v[TARGET], best_v["p"], "f0.5")
    figures.operating_points_metrics(
        best_t[TARGET].to_numpy(), best_t["p"].to_numpy(), cut_f1_best, cut_f05_best, best_op_df, out_dir / "figures"
    )
    figs.append("operating_points_metrics")
    if others and figures.stratified_vs_balanced(res, iv, out_dir / "figures", SELECTION, others[0]):
        figs.append("stratified_vs_balanced")
    for tree_cand in (
        RUNS_DIR / "decision_tree" / "engine_rules" / "model.joblib",
        RUNS_DIR / "decision_tree" / "engine_depth4" / "model.joblib",
        RUNS_DIR / "decision_tree" / "engine" / "model.joblib",
        RUNS_DIR / "decision_tree" / "context" / "model.joblib",
    ):
        if tree_cand.exists() and figures.tree_depth4(tree_cand, out_dir / "figures"):
            figs.append("tree_depth4")
            break
    if figures.error_profile(out_dir / "errors" / "by_subgroup.csv", out_dir / "errors" / "cells.csv", out_dir / "figures"):
        figs.append("error_profile")
    if figures.error_profile_paper(out_dir / "errors" / "cells.csv", out_dir / "figures"):
        figs.append("error_profile_paper")

    tables = report_assets.export(res, iv, best_op_df, out_dir)

    lines = ["# Validation of every run", "",
             f"Baseline: {base or 'none (train bucket_rate first)'}. Scores on the moves that every run predicted "
             "(common); choose on valid, report test. log_loss_gain > 0 and brier_skill_vs_baseline > 0: better "
             f"than the baseline. f1, f05 and mcc at the run's cut-off, chosen on its own valid moves; recall_{TOP} and "
             f"lift_{TOP}: blunders caught among the {100 * K:g}% riskiest moves, and how many times the blunder "
             "rate they have.", ""]
    if others:
        lines += [f"Runs of other selections: {', '.join(others)}. Same test games as {SELECTION}, other training "
                  "games, so only the test part is scored.", ""]
    for part in reversed(parts):
        lines += table(res, part)
    if iv is not None:
        test_common = res[(res["part"] == "test") & (res["moves_on"] == "common")]
        order = test_common.sort_values("log_loss")["run"].tolist()
        lines += [f"## 95% intervals (test, {n_boot:,} resamples of whole games)", ""]
        lines += interval_table(iv, order) + [""]
        for part in parts:
            d = diff[diff["part"] == part]
            if not len(d):
                continue
            use = "choose on these" if part == "valid" else "report these"
            lines += [f"## Paired differences against {reference} ({part}, {n_boot:,} resamples; {use})", "",
                      "Run minus reference: a negative log-loss and a positive PR-AUC difference favour the run. An "
                      "interval that leaves out 0 is a difference larger than the chance of which games were "
                      "drawn; \"better in\" is the share of resamples in which the run is better.", ""]
            lines += difference_table(d, order) + [""]

    t = res[(res["run"] == best) & (res["part"] == "test") & (res["moves_on"] == "own")].iloc[0]
    how = "Chosen with --best" if by_flag else "Lowest valid log loss"
    lines += [f"## Best run: {best}", "",
              f"{how}. On its "
              f"own test moves at the cut-off {t['cutoff']:.4f}: {t['flagged']:.1%} flagged, accuracy {t['accuracy']:.1%}, "
              f"recall {t['recall']:.1%}, precision {t['precision']:.1%}, F1 {t['f1']:.3f}, F0.5 {t['f05']:.3f}, "
              f"MCC {t['mcc']:.3f}. Error analysis: errors/summary.md.", "",
              f"Figures (figures/, {', '.join(drawn)}): {', '.join(figs)}.",
              f"Tables (tables/): {', '.join(tables)}.", ""]

    lines += ["## Moves per run (own)", "", "| run | " + " | ".join(parts) + " |", "|:--|" + "--:|" * len(parts)]
    own_res = res[res["moves_on"] == "own"]
    for run_name in runs:
        o = own_res[own_res["run"] == run_name].set_index("part")["moves"]
        counts = [f"{int(o[p]):,}" for p in parts]
        lines.append(f"| {run_name} | " + " | ".join(counts) + " |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
