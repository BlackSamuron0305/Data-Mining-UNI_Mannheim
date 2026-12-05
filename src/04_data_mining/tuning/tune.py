"""Hyperparameter search of a method on the held-out games, then a refit of the best settings as a normal run.

Usage:  uv run python -m src.04_data_mining.tuning.tune --method METHOD [--features context] [--sampler tpe|grid] [--trials N]
            [--objective log_loss] [--space paper|wide] [--fresh] [--tune-moves N] [--cv K]
            [--params-from SELECTION or RUN] [--fit-options JSON] [--device cpu|cuda] [--max-games N] [--name NAME]

--space wide also searches the method's WIDE settings (logistic regression, SVM, random forest, gradient boosting,
network), starts from the defaults and the <features>_tuned settings, and stops weak trials early (forest trees,
network and SVM epochs). --params-from refits saved settings without a search. Every search is kept in optuna.db in
the run's folder, so a stopped search continues where it was; --fresh starts it again.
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
from ..common import (FEATURE_SETS, TUNING, cap_moves, columns, folds, load, predictions, run_dir, save_run,
                      target)

METHODS = ["naive_bayes", "logistic_regression", "decision_tree", "random_forest", "gradient_boosting", "xgboost",
           "neural_network", "svm"]
LOWER_IS_BETTER = {"log_loss", "brier", "ece"}
OBJECTIVES = ["log_loss", "pr_auc", "roc_auc", "brier", "brier_skill", "ece"]


def method_module(method):
    """The train.py of a method (fit, DEFAULTS, SPACE, GRID, and WIDE where it has one)."""
    return importlib.import_module(f"src.04_data_mining.{method}.train")


def space_of(mod, space="paper", options=None):
    """The settings a search tries and their ranges: the method's SPACE, plus its WIDE settings for --space wide."""
    if hasattr(mod, "search_space"):
        return mod.search_space(space, options)
    out = dict(mod.SPACE)
    if space == "wide":
        out.update(getattr(mod, "WIDE", {}))
    return {k: v for k, v in out.items() if k not in (options or {})}


def grid_of(mod, options=None):
    """The learner's active grid, excluding fixed fit options."""
    grid = mod.search_grid(options) if hasattr(mod, "search_grid") else mod.GRID
    return {k: v for k, v in grid.items() if k not in (options or {})}


def suggest(trial, mod, sampler, space="paper", options=None):
    """The settings of one trial, from GRID or from the ranges of the search space."""
    params = {}
    if sampler == "grid":
        for k, values in grid_of(mod, options).items():
            params[k] = trial.suggest_categorical(k, values)
        return params
    for k, spec in space_of(mod, space, options).items():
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
    """Whether a value can be tried in a setting's range (a number range holds no 'sqrt')."""
    if spec[0] == "cat":
        return value in spec[1]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return spec[1] <= value <= spec[2]


def starting_points(method, feature_set, name, space="paper", options=None):
    """The first trials of a wide search: the defaults, then the settings of the <features>_tuned run. A value outside
    its range in the search is left for the sampler."""
    mod = method_module(method)
    searched = space_of(mod, space, options)
    points = [{k: v for k, v in mod.DEFAULTS.items() if k in searched and in_range(searched[k], v)}]
    earlier = RUNS_DIR / method / f"{feature_set}_tuned" / "run.json"
    if name != f"{feature_set}_tuned" and earlier.exists():
        params = json.loads(earlier.read_text(encoding="utf-8"))["params"]
        point = {k: v for k, v in params.items() if k in searched and in_range(searched[k], v)}
        if point not in points:
            points.append(point)
    return points


def study_name(method, space, sampler, objective):
    """The name of a search in optuna.db: 'improved' for a wide search, 'paper' for the search of Table 6.1."""
    search = "improved" if space == "wide" else "paper"
    return f"{method}-{search}-{space}-{sampler}-{objective}"


def tune(method, fit_df, valid, cols, sampler, trials, objective, csv_path, storage=None, enqueue=(), options=None,
         space="paper"):
    """Run the trials (the ones still missing, if the study in storage has some already); return the best settings
    (with the defaults) and the table of trials. options go to every fit but are not searched (fit_options)."""
    import optuna

    options = options or {}
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    mod = method_module(method)
    wide = space == "wide" and sampler != "grid"
    if sampler == "grid":
        grid = grid_of(mod, options)
        trials = min(trials, math.prod(len(v) for v in grid.values()))
        optuna_sampler = optuna.samplers.GridSampler(grid, seed=SEED)
    else:
        optuna_sampler = optuna.samplers.TPESampler(seed=SEED, n_startup_trials=min(10, max(trials // 3, 1)),
                                                    multivariate=wide)
    pruner = optuna.pruners.NopPruner()
    if wide:
        pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=getattr(mod, "PRUNE_WARMUP", 0))
    direction = "minimize" if objective in LOWER_IS_BETTER else "maximize"
    study = optuna.create_study(direction=direction, sampler=optuna_sampler, pruner=pruner, storage=storage,
                                study_name=study_name(method, space, sampler, objective), load_if_exists=True)
    fixed = {k: v for k, v in options.items() if k != "device"}
    if study.trials and study.user_attrs.get("fit_options", {}) != fixed:
        raise ValueError("this search used different fixed fit options; use a new run name or --fresh")
    study.set_user_attr("fit_options", fixed)
    if wide and not study.trials:
        for point in enqueue:
            study.enqueue_trial(point)
    reports = wide and objective == "log_loss" and "report" in inspect.signature(mod.fit).parameters
    searched = space_of(mod, space, options)
    y_valid = target(valid)

    def run_trial(trial):
        t0 = time.time()
        params = dict(mod.DEFAULTS)
        params.update(suggest(trial, mod, sampler, space, options))
        params.update(options)
        progress = {}
        if reports:
            def report(step, value):
                trial.report(value, step)
                if trial.should_prune():
                    trial.set_user_attr("seconds", round(time.time() - t0, 1))
                    raise optuna.TrialPruned(f"behind the median at step {step}")
            progress["report"] = report
        try:
            m = mod.fit(fit_df, valid, cols, **params, **progress)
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
        for k, v in fixed.items():
            trial.set_user_attr(k, v)
        for k, v in m.info.items():
            trial.set_user_attr(k, v)
        trial.set_user_attr("seconds", round(time.time() - t0, 1))

        shown = []
        for k, v in params.items():
            if k in searched or k in grid_of(mod, options):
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


def saved_params(method, params):
    """The saved settings of a run that the method's fit takes; other saved keys (all at their defaults, e.g.
    XGBoost's gamma 0) are left out."""
    takes = inspect.signature(method_module(method).fit).parameters
    dropped = {k: v for k, v in params.items() if k not in takes}
    if dropped:
        print(f"{method}: saved settings the fit does not take, left out: {dropped}")
    return {k: v for k, v in params.items() if k in takes}


def tuned_settings(method, feature_set):
    """The method's defaults updated with the settings of its <features>_tuned run (without the device), and where
    they come from; only the defaults if that run does not exist."""
    params = dict(method_module(method).DEFAULTS)
    path = RUNS_DIR / method / f"{feature_set}_tuned" / "run.json"
    if not path.exists():
        return params, "defaults"
    params.update(saved_params(method, json.loads(path.read_text(encoding="utf-8"))["params"]))
    params.pop("device", None)
    return params, str(path.parent)


def fit_options(method, device=None, overrides=None):
    """Settings passed to every fit but never searched: those of --fit-options (e.g. a logistic regression variant)
    and the device (cpu or cuda), for a method that has one."""
    options = dict(overrides or {})
    takes = inspect.signature(method_module(method).fit).parameters
    unknown = [k for k in options if k not in takes]
    if unknown:
        raise ValueError(f"--fit-options: {method} has no setting {', '.join(unknown)}")
    if device:
        if "device" not in takes:
            raise SystemExit(f"--device: {method} runs on the CPU only")
        options["device"] = device
    return options


def cv_check(method, tune_df, cols, table, objective, k, csv_path, options=None, space="paper"):
    """Fit the best and the second-best settings of the search on k folds of whole games and compare them."""
    options = options or {}
    mod = method_module(method)
    ok = table
    if "state" in table:
        ok = table[table["state"] == "COMPLETE"]
    ok = ok.sort_values(objective, ascending=objective in LOWER_IS_BETTER)
    keys = [key for key in {**space_of(mod, space, options), **grid_of(mod, options)} if key in ok.columns]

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
            params.update(options)
            m = mod.fit(fit_i, hold_i, cols, **params)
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
    ap.add_argument("--space", choices=["paper", "wide"], default="paper",
                    help="paper: the paper's search; wide: also the method's WIDE settings, searched more thoroughly")
    ap.add_argument("--fresh", action="store_true", help="start the search again instead of continuing it")
    ap.add_argument("--tune-moves", type=int, default=TUNING.get("tune_moves"),
                    help="fitting moves per trial (whole games); 0 = all")
    ap.add_argument("--cv", type=int, default=TUNING.get("cv_check", 0),
                    help="folds of the check of the best settings (0 = none)")
    ap.add_argument("--params-from", metavar="SELECTION or RUN", default=None,
                    help="no trials: refit the settings of the same run of this selection (e.g. stratified), or of "
                         "this run (e.g. random_forest/engine_wide), with --fit-options changing one of them")
    ap.add_argument("--device", default=None, help="cpu or cuda for every fit, for methods that have one (xgboost)")
    ap.add_argument("--max-games", type=int, default=None)
    ap.add_argument("--fit-options", default="{}", help="JSON object of fixed fit parameters, e.g. a logistic variant")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    t0 = time.time()
    name = args.name or f"{args.features}_tuned"
    trials = args.trials or (TUNING.get("trials") or {}).get(args.method, 20)
    if args.sampler == "grid" and args.trials is None:
        trials = 10 ** 6
    refit_moves = (TUNING.get("refit_max_moves") or {}).get(args.method)
    try:
        overrides = json.loads(args.fit_options)
        options = fit_options(args.method, args.device, overrides)
    except ValueError as e:
        ap.error(str(e))
    if overrides and args.name is None:
        ap.error("give a new --name with --fit-options to preserve the reference run")
    cols = columns(args.features)

    fit_df, valid = folds(load("train", args.features, args.max_games))
    if args.params_from:
        if "/" in args.params_from:
            run_folder = RUNS_DIR / args.params_from
        else:
            run_folder = RUNS_ROOT / args.params_from / args.method / name
        best = saved_params(args.method, json.loads((run_folder / "run.json").read_text(encoding="utf-8"))["params"])
        best.pop("device", None)
        table = pd.DataFrame()
        print(f"{args.method} on {args.features}: settings of {run_folder}: {best}")
    else:
        tune_df = cap_moves(fit_df, args.tune_moves or None, "ie500-tune")
        print(f"{args.method} on {args.features}: trials on {len(tune_df):,} of {len(fit_df):,} fitting moves "
              f"({tune_df['game_id'].nunique():,} games), scored by {args.objective} on {len(valid):,} held-out moves")
        csv_path = run_dir(args.method, name) / "tuning.csv"
        db = csv_path.with_name("optuna.db")
        if args.fresh:
            db.unlink(missing_ok=True)
        best, table = tune(args.method, tune_df, valid, cols, args.sampler, trials, args.objective, csv_path,
                           storage=f"sqlite:///{db.resolve().as_posix()}",
                           enqueue=starting_points(args.method, args.features, name, args.space, options),
                           options=options, space=args.space)
        if args.cv and args.cv > 1:
            cv_check(args.method, tune_df, cols, table, args.objective, args.cv, csv_path.with_name("cv_check.csv"),
                     options, args.space)
        del tune_df
    print(f"best: {best}")
    best.update(options)

    # a downsampled fit picks its own moves from all of them; every other refit takes a random share of the games
    method_sampling = best.get("downsample_moves") is not None
    refit_df = fit_df if method_sampling else cap_moves(fit_df, refit_moves or None, "ie500-refit")
    del fit_df
    mod = method_module(args.method)
    m = mod.fit(refit_df, valid, cols, **best)
    test = load("test", args.features)

    if args.params_from:
        tuning = {"params_from": args.params_from, "refit_max_moves": refit_moves, "device": args.device}
    else:
        states = table["state"].value_counts()
        tuning = {"sampler": args.sampler, "space": args.space, "objective": args.objective, "trials": len(table),
                  "trials_ok": int(states.get("COMPLETE", 0)), "trials_pruned": int(states.get("PRUNED", 0)),
                  "tune_moves": args.tune_moves, "refit_max_moves": refit_moves, "device": args.device}
    tuning["method_sampling"] = method_sampling
    settings = {"features": args.features, **best, "params": best, "max_train_games": args.max_games,
                "tuning": tuning}
    extra = {"fit_rows": len(refit_df)}
    extra.update(m.info)
    d = save_run(args.method, name, settings, predictions(m, {"valid": valid, "test": test}), t0, model=m,
                 extra=extra)
    if m.history:
        pd.DataFrame(m.history).to_csv(d / "history.csv", index=False)
    if hasattr(mod, "save_artifacts"):
        mod.save_artifacts(m, d)
    fit_rows = m.info.get("fit_rows", len(refit_df))
    print(f"{d}: refitted on {fit_rows:,} moves, valid {len(valid):,}, test {len(test):,}")


if __name__ == "__main__":
    main()
