"""Hyperparameter search of a method on the held-out games, then a refit of the best settings as a normal run.

Usage:  uv run python -m src.04_data_mining.tune --method METHOD [--features context] [--sampler tpe|grid] [--trials N]
            [--objective log_loss] [--search paper|improved] [--space paper|wide] [--monotone] [--fresh]
            [--tune-moves N] [--cv K]
            [--params-from SELECTION] [--refit-lr-factor F] [--check-counts] [--device cpu|cuda]
            [--max-games N] [--name NAME]

One fixed set of held-out games scores every trial; --cv K afterwards checks the best against the second-best
settings on K folds. --params-from skips the search and refits the settings of the same run of another selection.

--search paper is the search of the paper. --search improved lets TPE model the settings together (multivariate),
starts with the defaults and the settings of the method's <features>_tuned run, and stops trials that fall behind the
median of the earlier ones at the same step, for the methods whose fit reports its progress (report=). Every search
is kept in optuna.db in the run's folder, so a stopped search continues where it was; --fresh starts it again.

The refit: --refit-lr-factor 0.5 refits the best settings at half the learning rate, with twice the rounds allowed
(early stopping still picks the number). The trials see about 1M moves, the refit up to all of them, so a leaf size
or child weight in moves means something else there: --check-counts refits with these as tuned, times the square
root of the ratio of moves and times the ratio, and keeps the best on the held-out games. --device cuda runs XGBoost
on an NVIDIA GPU, in the trials and the refit.

--space wide also searches each method's WIDE settings (e.g. XGBoost's gamma), which stay at values that change
nothing otherwise. --monotone fits the boosting models with the monotone constraints of monotone.py.
"""
import argparse
import importlib
import inspect
import json
import math
import time

import pandas as pd

from src.config import RUNS_DIR, RUNS_ROOT, SEED
from src.common.buckets import uniform
from src.common.metrics import scores
from .common import (FEATURE_SETS, TUNING, cap_moves, columns, folds, load, predictions, run_dir,
                                 save_run, target)

METHODS = ["naive_bayes", "logistic_regression", "decision_tree", "random_forest", "gradient_boosting", "xgboost",
           "neural_network", "svm"]
LOWER_IS_BETTER = {"log_loss", "brier", "ece"}
ROUNDS = ("max_rounds", "max_iter")   # the boosting settings that cap the rounds; early stopping picks the number
OBJECTIVES = ["log_loss", "pr_auc", "roc_auc", "brier", "brier_skill", "ece"]


def method_module(method):
    """The train.py of a method (fit, DEFAULTS, SPACE, GRID)."""
    return importlib.import_module(f"src.04_data_mining.{method}.train")


def space_of(mod, space="paper"):
    """The settings a search tries and their ranges: the method's SPACE, plus its WIDE settings for --space wide."""
    out = dict(mod.SPACE)
    if space == "wide":
        out.update(getattr(mod, "WIDE", {}))
    return out


def suggest(trial, mod, sampler, space="paper"):
    """The settings of one trial, from GRID or from the ranges in SPACE."""
    params = {}
    if sampler == "grid":
        for k, values in mod.GRID.items():
            params[k] = trial.suggest_categorical(k, values)
        return params
    for k, spec in space_of(mod, space).items():
        if spec[0] == "float":
            params[k] = trial.suggest_float(k, spec[1], spec[2], log=spec[3])
        elif spec[0] == "int":
            params[k] = trial.suggest_int(k, spec[1], spec[2], log=spec[3])
        else:
            params[k] = trial.suggest_categorical(k, spec[1])
    return params


def trial_table(study, mod):
    """One row per finished trial: its state (COMPLETE, PRUNED or FAIL), settings, scores and seconds."""
    rows = []
    for t in study.trials:
        if not t.state.is_finished():
            continue
        row = {"trial": t.number, "state": t.state.name, **mod.DEFAULTS, **t.params}
        row.update(t.user_attrs)
        rows.append(row)
    return pd.DataFrame(rows)


def in_range(spec, value):
    """Whether a value can be tried in a setting's range (a log range cannot hold 0, a number range no 'sqrt')."""
    if spec[0] == "cat":
        return value in spec[1]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return spec[1] <= value <= spec[2]


def search_settings(run_json):
    """The settings a run's search found, before the refit changed them (--refit-lr-factor, --check-counts); runs
    without a search, or from before these options, have only their params."""
    info = json.loads(run_json.read_text(encoding="utf-8"))
    return dict(info.get("tuning", {}).get("best_of_search") or info["params"])


def starting_points(method, feature_set, name, space="paper"):
    """The settings an improved search tries first: the defaults, then the best of the <features>_tuned run's
    search. A value outside its range in the search (such as gamma 0 on a log scale) is left for the sampler."""
    mod = method_module(method)
    searched = space_of(mod, space)
    points = [{k: v for k, v in mod.DEFAULTS.items() if k in searched and in_range(searched[k], v)}]
    earlier = RUNS_DIR / method / f"{feature_set}_tuned" / "run.json"
    if name != f"{feature_set}_tuned" and earlier.exists():
        params = search_settings(earlier)
        point = {k: v for k, v in params.items() if k in searched and in_range(searched[k], v)}
        if point not in points:
            points.append(point)
    return points


def tune(method, fit_df, valid, cols, sampler, trials, objective, csv_path, search="paper", storage=None,
         enqueue=(), options=None, space="paper"):
    """Run the trials (the ones still missing, if the study in storage has some already); return the best settings
    (with the defaults) and the table of trials. options go to every fit but are not searched (fit_options)."""
    import optuna

    options = options or {}
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    mod = method_module(method)
    improved = search == "improved" and sampler != "grid"
    if sampler == "grid":
        trials = min(trials, math.prod(len(v) for v in mod.GRID.values()))
        optuna_sampler = optuna.samplers.GridSampler(mod.GRID, seed=SEED)
    else:
        optuna_sampler = optuna.samplers.TPESampler(seed=SEED, n_startup_trials=min(10, max(trials // 3, 1)),
                                                    multivariate=improved)
    pruner = optuna.pruners.NopPruner()
    if improved:
        pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=getattr(mod, "PRUNE_WARMUP", 0))
    direction = "minimize" if objective in LOWER_IS_BETTER else "maximize"
    study = optuna.create_study(direction=direction, sampler=optuna_sampler, pruner=pruner, storage=storage,
                                study_name=study_name(method, search, space, sampler, objective), load_if_exists=True)
    if improved and not study.trials:
        for point in enqueue:
            study.enqueue_trial(point)
    reports = improved and "report" in inspect.signature(mod.fit).parameters
    searched = space_of(mod, space)
    y_valid = target(valid)

    def run_trial(trial):
        t0 = time.time()
        params = dict(mod.DEFAULTS)
        params.update(suggest(trial, mod, sampler, space))
        progress = {}
        if reports:
            def report(step, value):
                trial.report(value, step)
                if trial.should_prune():
                    trial.set_user_attr("seconds", round(time.time() - t0, 1))
                    raise optuna.TrialPruned(f"behind the median at step {step}")
            progress["report"] = report
        try:
            m = mod.fit(fit_df, valid, cols, **params, **options, **progress)
            s = scores(y_valid, m.predict(valid))
        except optuna.TrialPruned as e:
            print(f"trial {trial.number:3d}: stopped, {e}, {time.time() - t0:.0f} s")
            raise
        except Exception as e:
            trial.set_user_attr("error", repr(e))
            trial.set_user_attr("seconds", round(time.time() - t0, 1))
            print(f"trial {trial.number}: failed ({e!r})")
            raise
        for k in OBJECTIVES:
            trial.set_user_attr(k, s[k])
        for k, v in m.info.items():
            trial.set_user_attr(k, v)
        trial.set_user_attr("seconds", round(time.time() - t0, 1))

        shown = []
        for k, v in params.items():
            if k in searched or k in mod.GRID:
                shown.append(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}")
        text = ", ".join(shown)
        for k, v in m.info.items():
            text += f", {k} {v}"
        print(f"trial {trial.number:3d}: {objective} {s[objective]:.5f} ({text}), {time.time() - t0:.0f} s")
        return s[objective]

    def save_table(study, trial):
        trial_table(study, mod).to_csv(csv_path, index=False)

    done = sum(t.state.is_finished() for t in study.trials)
    if done:
        print(f"{done} trials are already in the study; running the other {max(trials - done, 0)}")
    if trials > done:
        study.optimize(run_trial, n_trials=trials - done, catch=(Exception,), callbacks=[save_table])
    table = trial_table(study, mod)
    table.to_csv(csv_path, index=False)
    best = dict(mod.DEFAULTS)
    best.update(study.best_trial.params)
    return best, table


def refit_settings(best, mod, lr_factor=1.0, count_factor=1.0):
    """The settings of the refit: the learning rate times lr_factor, with as many more rounds allowed, and the
    settings that count moves (the method's COUNTS: leaf sizes, child weights) times count_factor."""
    params = dict(best)
    if lr_factor != 1 and "learning_rate" in params:
        params["learning_rate"] = params["learning_rate"] * lr_factor
        for k in ROUNDS:
            if k in params:
                params[k] = int(math.ceil(params[k] / lr_factor))
    if count_factor != 1:
        for k in getattr(mod, "COUNTS", ()):
            if k in params:
                value = params[k] * count_factor
                params[k] = int(round(value)) if type(mod.DEFAULTS[k]) is int else float(value)
    return params


def fit_options(method, device=None, monotone=False):
    """Settings that are passed to every fit but never searched: the device (cpu or cuda) and the monotone
    constraints (monotone.py), where the method has them."""
    takes = inspect.signature(method_module(method).fit).parameters
    out = {}
    if device:
        if "device" not in takes:
            raise SystemExit(f"--device: {method} runs on the CPU only")
        out["device"] = device
    if monotone:
        if "monotone" not in takes:
            raise SystemExit(f"--monotone: {method} has no monotone constraints")
        out["monotone"] = True
    return out


def study_name(method, search, space, sampler, objective):
    """The name of a search in optuna.db."""
    return f"{method}-{search}-{space}-{sampler}-{objective}"


def cv_check(method, tune_df, cols, table, objective, k, csv_path, options=None, space="paper"):
    """Fit the best and the second-best settings of the search on k folds of whole games and compare them."""
    options = options or {}
    mod = method_module(method)
    ok = table
    if "state" in table:
        ok = table[table["state"] == "COMPLETE"]
    ok = ok.sort_values(objective, ascending=objective in LOWER_IS_BETTER)
    keys = [key for key in {**space_of(mod, space), **mod.GRID} if key in ok.columns]

    # the two best distinct settings
    candidates = {}
    seen = []
    for _, r in ok.iterrows():
        params = dict(mod.DEFAULTS)
        for c in keys:
            params[c] = r[c]
        for c, v in params.items():
            if type(mod.DEFAULTS.get(c)) is int:
                params[c] = int(v)
        signature = sorted((c, str(v)) for c, v in params.items())
        if signature not in seen:
            seen.append(signature)
            label = "best" if len(candidates) == 0 else "second"
            candidates[label] = params
        if len(candidates) == 2:
            break

    fold_of = {}
    for g in tune_df["game_id"].unique():
        fold_of[g] = int(uniform(g, "ie500-cv") * k)
    fold = tune_df["game_id"].map(fold_of).to_numpy()
    rows = []
    for i in range(k):
        fit_i = tune_df[fold != i].reset_index(drop=True)
        hold_i = tune_df[fold == i].reset_index(drop=True)
        for label, params in candidates.items():
            t0 = time.time()
            m = mod.fit(fit_i, hold_i, cols, **params, **options)
            s = scores(target(hold_i), m.predict(hold_i))
            row = {"setting": label, "fold": i}
            for c in keys:
                row[c] = params[c]
            for o in OBJECTIVES:
                row[o] = s[o]
            row["seconds"] = round(time.time() - t0, 1)
            rows.append(row)
            pd.DataFrame(rows).to_csv(csv_path, index=False)

    t = pd.DataFrame(rows)
    print(f"cv check ({k} folds, {objective}):")
    print(t.groupby("setting")[objective].agg(["mean", "std"]).to_string())
    if len(candidates) == 2:
        w = t.pivot(index="fold", columns="setting", values=objective)
        if objective in LOWER_IS_BETTER:
            better = w["best"] < w["second"]
        else:
            better = w["best"] > w["second"]
        print(f"the best settings of the search are better than the second-best in {int(better.sum())} of {k} folds")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--features", choices=FEATURE_SETS, default="context")
    ap.add_argument("--sampler", choices=["tpe", "grid"], default=TUNING.get("sampler", "tpe"))
    ap.add_argument("--trials", type=int, default=None, help="default: tuning.trials of the method (grid: all)")
    ap.add_argument("--objective", choices=OBJECTIVES, default=TUNING.get("objective", "log_loss"))
    ap.add_argument("--search", choices=["paper", "improved"], default="paper",
                    help="paper: the paper's search; improved: multivariate TPE, starting points, pruning")
    ap.add_argument("--space", choices=["paper", "wide"], default="paper",
                    help="paper: the paper's settings; wide: also each method's WIDE settings")
    ap.add_argument("--monotone", action="store_true", help="the monotone constraints of monotone.py (boosting)")
    ap.add_argument("--fresh", action="store_true", help="start the search again instead of continuing it")
    ap.add_argument("--tune-moves", type=int, default=TUNING.get("tune_moves"),
                    help="fitting moves per trial (whole games); 0 = all")
    ap.add_argument("--cv", type=int, default=TUNING.get("cv_check", 0),
                    help="folds of the check of the best settings (0 = none)")
    ap.add_argument("--params-from", metavar="SELECTION", default=None,
                    help="no trials: refit the settings of the same run of this selection (e.g. stratified)")
    ap.add_argument("--refit-lr-factor", type=float, default=1.0,
                    help="refit at this share of the learning rate, e.g. 0.5 (boosting; more rounds allowed)")
    ap.add_argument("--check-counts", action="store_true",
                    help="refit with the leaf sizes and child weights as tuned, and scaled up to the refit's size "
                         "(times its square root and times the ratio of moves); keep the best on the held-out games")
    ap.add_argument("--device", default=None, help="cpu or cuda for every fit, for methods that have one (xgboost)")
    ap.add_argument("--max-games", type=int, default=None)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    t0 = time.time()
    name = args.name or f"{args.features}_tuned"
    trials = args.trials or (TUNING.get("trials") or {}).get(args.method, 20)
    if args.sampler == "grid" and args.trials is None:
        trials = 10 ** 6
    refit_moves = (TUNING.get("refit_max_moves") or {}).get(args.method)
    cols = columns(args.features)
    mod = method_module(args.method)
    options = fit_options(args.method, args.device, args.monotone)

    fit_df, valid = folds(load("train", args.features, args.max_games))
    tune_rows = None
    if args.params_from:
        run_folder = RUNS_ROOT / args.params_from / args.method / name
        # the other run's final settings, refit changes included, so they are not applied a second time
        best = json.loads((run_folder / "run.json").read_text(encoding="utf-8"))["params"]
        best.pop("device", None)
        if args.refit_lr_factor != 1 or args.check_counts:
            print("--params-from takes the other run's final settings: --refit-lr-factor and --check-counts ignored")
            args.refit_lr_factor, args.check_counts = 1.0, False
        table = pd.DataFrame()
        print(f"{args.method} on {args.features}: settings of {run_folder}: {best}")
    else:
        tune_df = cap_moves(fit_df, args.tune_moves or None, "ie500-tune")
        tune_rows = len(tune_df)
        print(f"{args.method} on {args.features}: trials on {len(tune_df):,} of {len(fit_df):,} fitting moves "
              f"({tune_df['game_id'].nunique():,} games), scored by {args.objective} on {len(valid):,} held-out moves")
        csv_path = run_dir(args.method, name) / "tuning.csv"
        db = csv_path.with_name("optuna.db")
        if args.fresh:
            db.unlink(missing_ok=True)
        best, table = tune(args.method, tune_df, valid, cols, args.sampler, trials, args.objective, csv_path,
                           search=args.search, storage=f"sqlite:///{db.resolve().as_posix()}",
                           enqueue=starting_points(args.method, args.features, name, args.space), options=options,
                           space=args.space)
        if args.cv and args.cv > 1:
            cv_check(args.method, tune_df, cols, table, args.objective, args.cv, csv_path.with_name("cv_check.csv"),
                     options, args.space)
        del tune_df
    print(f"best: {best}")

    refit_df = cap_moves(fit_df, refit_moves or None, "ie500-refit")
    del fit_df
    factors = [1.0]
    ratio = len(refit_df) / tune_rows if tune_rows else 1.0
    if args.check_counts and getattr(mod, "COUNTS", ()) and ratio > 1.5:
        factors = [1.0, math.sqrt(ratio), ratio]
    y_valid = target(valid)
    lower = args.objective in LOWER_IS_BETTER
    m, params, kept, checked = None, None, None, []
    for factor in factors:
        candidate = refit_settings(best, mod, args.refit_lr_factor, factor)
        fitted = mod.fit(refit_df, valid, cols, **candidate, **options)
        score = scores(y_valid, fitted.predict(valid))[args.objective]
        checked.append({"count_factor": round(factor, 3), args.objective: score})
        if len(factors) > 1:
            print(f"refit with count settings x{factor:.2f}: {args.objective} {score:.5f} on the held-out games")
        if kept is None or (score < kept if lower else score > kept):
            m, params, kept = fitted, candidate, score
        del fitted
    test = load("test", args.features)

    refit = {"lr_factor": args.refit_lr_factor, "device": args.device, "monotone": args.monotone}
    if len(checked) > 1:
        refit["count_check"] = checked
    if args.params_from:
        tuning = {"params_from": args.params_from, "refit_max_moves": refit_moves, "refit": refit}
    else:
        states = table["state"].value_counts()
        tuning = {"sampler": args.sampler, "search": args.search, "space": args.space, "objective": args.objective,
                  "trials": len(table),
                  "trials_ok": int(states.get("COMPLETE", 0)), "trials_pruned": int(states.get("PRUNED", 0)),
                  "tune_moves": args.tune_moves, "refit_max_moves": refit_moves, "best_of_search": best,
                  "refit": refit}
    settings = {"features": args.features, **params, "params": params, "max_train_games": args.max_games,
                "tuning": tuning}
    extra = {"fit_rows": len(refit_df)}
    extra.update(m.info)
    d = save_run(args.method, name, settings, predictions(m, {"valid": valid, "test": test}), t0, model=m,
                 extra=extra)
    if m.history:
        pd.DataFrame(m.history).to_csv(d / "history.csv", index=False)
    print(f"{d}: refitted on {len(refit_df):,} moves, valid {len(valid):,}, test {len(test):,}")


if __name__ == "__main__":
    main()
