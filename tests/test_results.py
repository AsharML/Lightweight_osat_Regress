"""Result compilation."""

import json

import pytest

from lasana_osat.results import collect_runs, summarize, write_workbook


def _neural(root, mode, task, seed, ccc):
    run = root / mode / f"{task}_seed{seed}"
    run.mkdir(parents=True)
    (run / "config_and_metrics.json").write_text(json.dumps({
        "experiment": "fixed_count", "task": task, "best_epoch": 10,
        "config": {"prediction_mode": mode, "seed": seed},
        "metrics": {s: {"ccc": ccc, "spearman": ccc, "pearson": ccc, "mae": 0.5} for s in ("val", "test")},
    }))


def test_collect_and_summarize(tmp_path):
    _neural(tmp_path, "absolute_only", "PegTransfer", 139, 0.6)
    _neural(tmp_path, "absolute_only", "PegTransfer", 358, 0.8)
    dur = tmp_path / "ols" / "PegTransfer"
    dur.mkdir(parents=True)
    (dur / "metrics.json").write_text(json.dumps({
        "feature": "duration_seconds",
        "metrics": {"method": "ols", "task": "PegTransfer",
                    **{f"{s}_{m}": 0.7 for s in ("val", "test") for m in ("ccc", "spearman", "pearson", "mae")}},
    }))

    runs = collect_runs([tmp_path])
    assert len(runs) == 3
    summary = summarize(runs).set_index("method")
    direct = summary.loc["Fixed count | Direct"]
    assert direct["n_seeds"] == 2 and direct["seeds"] == "139, 358"
    assert direct["test_ccc_mean"] == pytest.approx(0.7)
    assert summary.loc["Duration-only OLS", "seeds"] == "deterministic"
    assert write_workbook(runs, tmp_path / "out.xlsx").exists()
