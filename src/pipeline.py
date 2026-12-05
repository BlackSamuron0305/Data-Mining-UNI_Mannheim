"""Fill data/ up to step 3 (transformation): compute every part that is not there yet, from the raw month (downloaded
from Lichess if it is missing); the Stockfish columns come from our server. Steps 4 and 5 follow with:
bash src/06_runs/run_models.sh and bash src/06_runs/run_improvements.sh

Usage:  uv run python -m src.pipeline [--dry-run]
        uv run python -m src.01_selection [--dry-run]       step 1 alone (its __main__.py)
        uv run python -m src.02_preprocessing [--dry-run]   step 2 alone

A part is skipped if its result is there and newer than everything it reads; so a stopped run continues, and after
a change only the parts that depend on it run again. Steps 2 and 3 run for both runs: the balanced run
(stratified_balanced, the run of the paper) and the stratified run.
"""
import argparse
import importlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from src.config import (CFG, COMPARISON_DIR, DATA, MONTH_DIR, MONTH_NAMES, PREPROCESSING_ROOT, SELECTION_ROOT,
                        SELECTIONS, STEPS, TRANSFORMATION_ROOT)

filters = importlib.import_module("src.01_selection.month.filters")
RUNS = ["stratified", "stratified_balanced"]
# a second month, only counted, to compare its blunder probability with ours
OTHER = CFG["compare_month"]
OTHER_DIR = SELECTION_ROOT / MONTH_NAMES[OTHER]


def mtime(path: Path) -> float | None:
    return path.stat().st_mtime if path.exists() else None


def cleanup_matches(meta: Path = MONTH_DIR / "cleanup.json") -> bool:
    """The cleanup on this computer used the filters of src/settings.py."""
    return meta.exists() and filters.same_filters(json.loads(meta.read_text(encoding="utf-8")))


def leakage_checked(path: Path) -> bool:
    return path.exists() and json.loads(path.read_text(encoding="utf-8")).get("no_leakage") is True


@dataclass
class Step:
    # the step its result belongs to
    state: str
    name: str
    module: str
    selection: str | None
    # when its result was written (None: not there)
    stamp: Callable[[], float | None]
    # the parts whose results it reads
    reads: list[str] = field(default_factory=list)
    # a further condition for being done
    ok: Callable[[], bool] = lambda: True
    # runs every time (it continues by itself where it stopped)
    always: bool = False
    # the environment and the command-line options of its run
    env: dict[str, str] = field(default_factory=dict)
    args: list[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.name} ({self.selection})" if self.selection else self.name


def steps() -> dict[str, Step]:
    sel = "01_selection"
    out = [Step(sel, "cleanup of the month", "src.01_selection.month.cleanup", None,
                lambda: mtime(MONTH_DIR / "cleanup.json"), ok=cleanup_matches),
           Step(sel, "blunder rates", "src.01_selection.month.rates", None,
                lambda: mtime(MONTH_DIR / "rates.csv"), ["cleanup of the month"])]
    for s in SELECTIONS:
        # the random selection is drawn only as the yardstick of the comparison
        if s == "random":
            module, args = "src.07_abandoned.dropped_approaches.01_selection.random_sampling.select_random", []
        else:
            module, args = "src.01_selection.sampling.select", ["--run", s]
        out.append(Step(sel, f"{s} selection", module, None,
                        lambda s=s: mtime(SELECTION_ROOT / s / "selection.json"), ["cleanup of the month"],
                        args=args))
    out.append(Step(sel, "comparison of the selections", "src.01_selection.comparison.compare", None,
                    lambda: mtime(COMPARISON_DIR / "comparison.json"),
                    ["blunder rates"] + [f"{s} selection" for s in SELECTIONS]))
    month = {"IE500_MONTH": OTHER}
    out += [Step(sel, f"cleanup of {OTHER} (counts only)", "src.01_selection.month.cleanup", None,
                 lambda: mtime(OTHER_DIR / "cleanup.json"), ok=lambda: cleanup_matches(OTHER_DIR / "cleanup.json"),
                 env=month, args=["--no-pool"]),
            Step(sel, f"blunder rates of {OTHER}", "src.01_selection.month.rates", None,
                 lambda: mtime(OTHER_DIR / "rates.csv"), [f"cleanup of {OTHER} (counts only)"], env=month),
            Step(sel, "blunder rates by month", "src.01_selection.comparison.months", None,
                 lambda: mtime(COMPARISON_DIR / "months.csv"), ["blunder rates", f"blunder rates of {OTHER}"])]

    pre = "02_preprocessing"
    for run in RUNS:
        work = PREPROCESSING_ROOT / "work" / run
        final = PREPROCESSING_ROOT / run
        first = run == RUNS[0]
        out.append(Step(pre, "extraction", "src.02_preprocessing.moves.extract", run,
                        lambda w=work: mtime(w / "extracted_test.parquet"), [f"{run} selection"]))
        # the balanced run takes the leakage check and the column decisions of the stratified run
        if first:
            check = final / "leakage_check.json"
            out.append(Step(pre, "leakage check", "src.02_preprocessing.moves.leakage_check", run,
                            lambda c=check: mtime(c), [f"extraction ({run})"], ok=lambda c=check: leakage_checked(c)))
        out.append(Step(pre, "preprocess", "src.02_preprocessing.moves.preprocess", run,
                        lambda w=work: mtime(w / "clean_test.parquet"), [f"extraction ({run})"]))
        if first:
            out.append(Step(pre, "inspection", "src.02_preprocessing.reduction.inspection", run,
                            lambda f=final: mtime(f / "inspection" / "inspection.json"), [f"preprocess ({run})"]))
            reads = [f"inspection ({run})"]
        else:
            reads = [f"preprocess ({run})", f"reduce ({RUNS[0]})"]
        out.append(Step(pre, "reduce", "src.02_preprocessing.reduction.reduce", run,
                        lambda f=final: mtime(f / "removed.csv"), reads))

    for run in RUNS:
        out.append(Step("03_transformation", "transformation", "src.03_transformation.transform", run,
                        lambda run=run: mtime(TRANSFORMATION_ROOT / run / "transform.json"), [f"reduce ({run})"]))
    return {s.key: s for s in out}


def is_done(step: Step, every: dict[str, Step], todo: set[str]) -> bool:
    """Its result is there and newer than the results it reads (those computed here must be done themselves)."""
    if step.always:
        return False
    written = step.stamp()
    if written is None or not step.ok():
        return False
    for key in step.reads:
        read = every[key]
        if key in todo and not read.always and not is_done(read, every, todo):
            return False
        read_written = read.stamp()
        if read_written is not None and read_written > written:
            return False
    return True


def run_step(step: Step) -> None:
    env = {**os.environ, **step.env}
    if step.selection:
        env["IE500_SELECTION"] = step.selection
    t0 = time.time()
    result = subprocess.run([sys.executable, "-m", step.module, *step.args], env=env)
    if result.returncode != 0:
        sys.exit(f"{step.key} failed (python -m {step.module}, exit code {result.returncode}); see its log in "
                 f"data/{step.state}/logs/")
    print(f"--- {step.key} done in {(time.time() - t0) / 60:.1f} min")


def plan(only: str | None = None) -> list[str]:
    """The steps computed here: all three, or only the one given (e.g. 01_selection)."""
    if only is None:
        return list(STEPS)
    if only not in STEPS:
        raise ValueError(f"unknown step {only!r}: one of {', '.join(STEPS)}")
    return [only]


def run(only: str | None = None, dry_run: bool = False) -> None:
    """Run every part of the steps of plan() that is not done, in order."""
    computed = plan(only)
    every = steps()
    todo = [s for s in every.values() if s.state in computed]
    keys = {s.key for s in todo}
    print(f"computed: {', '.join(computed)}")
    for step in todo:
        mark = "always" if step.always else "done" if is_done(step, every, keys) else "to do"
        print(f"  [{mark:6s}] {step.key}")
    if dry_run:
        return

    if "01_selection" not in computed and (MONTH_DIR / "cleanup.json").exists() and not cleanup_matches():
        sys.exit("the selected games on this computer come from a cleanup with other filters than src/settings.py: "
                 "run uv run python -m src.01_selection first")
    for step in todo:
        if is_done(step, every, keys):
            print(f"--- skip {step.key}: already in {DATA.name}/ and up to date")
            continue
        print(f"--- {step.key}: python -m {step.module} {' '.join(step.args)}".rstrip())
        run_step(step)
    if only is None:
        print("data/ is ready up to step 3. Next: bash src/06_runs/run_models.sh (training and evaluation)")
    else:
        print(f"{only} is done: {DATA.name}/{only}/")


def step_main(step: str) -> None:
    """The command of one step (python -m src.<step>, its __main__.py): its parts in order, skipping those done."""
    ap = argparse.ArgumentParser(description=f"Run step {step}: every part in order; a part whose result is there "
                                             "and newer than what it reads is skipped.")
    ap.add_argument("--dry-run", action="store_true", help="only show what would be computed")
    run(step, ap.parse_args().dry_run)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="only show what would be computed")
    run(dry_run=ap.parse_args().dry_run)


if __name__ == "__main__":
    main()
