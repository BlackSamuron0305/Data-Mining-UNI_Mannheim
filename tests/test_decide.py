"""Every change tested against its reference by the criterion of decide.py."""
import importlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

decide = importlib.import_module("src.04_data_mining.analysis.decide")


def iv(d, half):
    return {"difference": d, "lo": d - half, "hi": d + half}


def test_verdict_follows_the_criterion_written_before_the_run():
    # better log loss (lower), PR-AUC unclear: keep
    assert decide.verdict(iv(-0.001, 0.0005), iv(0.002, 0.003)) == "Keep"
    # PR-AUC clearly better, log loss unclear: keep
    assert decide.verdict(iv(0.0001, 0.0003), iv(0.006, 0.002)) == "Keep"
    # nothing clear: drop
    assert decide.verdict(iv(-0.0001, 0.0003), iv(0.001, 0.002)) == "Drop"
    # better PR-AUC but clearly worse log loss: drop
    assert decide.verdict(iv(0.002, 0.0005), iv(0.006, 0.002)) == "Drop"


def write_run(root, run, y, p, games, extra=None):
    d = root / run
    d.mkdir(parents=True)
    pd.DataFrame({"game_id": games, "ply": np.arange(len(y)) % 20, "blunder": y.astype(bool), "p": p}).to_parquet(
        d / "predictions_valid.parquet")
    (d / "run.json").write_text(json.dumps(extra or {}), encoding="utf-8")


def test_decide_reports_every_change_with_its_own_reference_and_the_missing_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(decide, "RUNS_DIR", tmp_path)
    rng = np.random.default_rng(0)
    n = 30000
    games = np.repeat([f"g{i:05d}" for i in range(n // 20)], 20)
    signal = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-3 + signal)))).astype(int)
    sharp = 1 / (1 + np.exp(-(-3 + signal)))
    # the weaker run sees the signal through noise, so it ranks the moves worse (a mere rescaling of the sharp
    # run would rank them the same and leave PR-AUC unchanged)
    blunt = 1 / (1 + np.exp(-(-3 + 0.6 * (signal + rng.normal(size=n)))))
    write_run(tmp_path, "xgboost/engine_tuned", y, blunt, games)
    write_run(tmp_path, "xgboost/engine_search", y, sharp, games)
    write_run(tmp_path, "gradient_boosting/engine_tuned", y, blunt, games)
    write_run(tmp_path, "ensemble/stack", y, sharp, games,
              {"members": ["xgboost/engine_tuned", "gradient_boosting/engine_tuned"]})
    changes = [("search", "xgboost/engine_search", "xgboost/engine_tuned"),
               ("stack", "ensemble/stack", decide.BEST_SINGLE),
               ("not run", "xgboost/engine_wide", "xgboost/engine_search")]
    table, missing = decide.decide(changes, 50)
    assert missing == ["not run"]
    t = table.set_index("change")
    assert t.loc["search", "decision"] == "Keep" and t.loc["search", "pr_auc_lo"] > 0
    assert t.loc["stack", "reference"] in ("xgboost/engine_tuned", "gradient_boosting/engine_tuned")
    text = decide.markdown(table, missing)
    assert "| search |" in text and "Missing (not run or failed, see logs/): not run." in text
    assert len(decide.figure(table).axes) == 2


def test_every_change_names_runs_the_batch_makes():
    script = Path(__file__).resolve().parents[1] / "src" / "06_runs" / "run_improvements.sh"
    batch = script.read_text(encoding="utf-8")
    for _, run, ref in decide.CHANGES:
        for r in (run, ref):
            if r == decide.BEST_SINGLE:
                continue
            method, name = r.split("/")
            if method == "ensemble":
                assert "src.04_data_mining.ensemble.train" in batch
                continue
            assert name.replace("{F}", "${F}") in batch, r


def test_methods_ranges_cover_every_method():
    text = decide.methods_ranges()
    for name in decide.NAMES.values():
        assert f"    {name} & " in text
    assert "wide adds" in text and "$10^{-3}$" in text
