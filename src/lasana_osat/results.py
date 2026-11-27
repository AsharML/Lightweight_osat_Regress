"""Collect finished runs into one table / Excel workbook.

Every neural run writes ``config_and_metrics.json`` in its run directory and
every duration-only fit writes ``<method>/<task>/metrics.json``. This module
finds them under one or more results roots and builds:

* ``Runs``      one row per run (task, seed, formulation, val/test metrics, path)
* ``Summary``   mean and standard deviation over seeds per method and task
* ``Test CCC``  method x task grid of mean test CCC (the paper's headline number)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd

TASK_ORDER = ["BalloonResection", "PegTransfer", "SutureAndKnot", "CircleCutting"]
METRICS = ["ccc", "spearman", "pearson", "mae"]
SPLITS = ["val", "test"]

EXPERIMENT_LABELS = {
    "full_video": "Full video",
    "fixed_count": "Fixed count",
    "duration_residual": "Duration OLS + video residual",
}
FORMULATION_LABELS = {
    "absolute_only": "Direct",
    "exemplar_only": "Exemplar",
    "fused": "Mean Fusion + Consistency",
}
DURATION_LABELS = {"ols": "Duration-only OLS", "spline": "Duration-only spline"}


def _neural_row(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    config = data.get("config", {})
    experiment = data.get("experiment") or config.get("experiment", "full_video")
    formulation = FORMULATION_LABELS.get(
        str(config.get("prediction_mode", "")), str(config.get("prediction_mode", ""))
    )
    row = {
        "method": f"{EXPERIMENT_LABELS.get(experiment, experiment)} | {formulation}",
        "experiment": experiment,
        "formulation": formulation,
        "task": data.get("task") or config.get("task_name"),
        "seed": config.get("seed"),
        "best_epoch": data.get("best_epoch"),
        "ccc_smoothing": data.get("ccc_smoothing_factor"),
        "code_version": data.get("code_version"),
    }
    for split in SPLITS:
        for metric in METRICS:
            row[f"{split}_{metric}"] = data.get("metrics", {}).get(split, {}).get(metric, np.nan)
    row["run_dir"] = str(path.parent)
    return row


def _duration_row(path: Path, data: dict) -> dict:
    metrics = data["metrics"]
    method = metrics["method"]
    row = {
        "method": DURATION_LABELS.get(method, f"Duration-only {method}"),
        "experiment": "duration_only",
        "formulation": method,
        "task": metrics["task"],
        "seed": None,  # deterministic
        "best_epoch": None,
        "ccc_smoothing": None,
        "code_version": None,
    }
    for split in SPLITS:
        for metric in METRICS:
            row[f"{split}_{metric}"] = metrics.get(f"{split}_{metric}", np.nan)
    row["run_dir"] = str(path.parent)
    return row


def collect_runs(roots: Iterable[str | Path]) -> pd.DataFrame:
    rows: List[dict] = []
    for root in roots:
        root = Path(root)
        for path in sorted(root.rglob("config_and_metrics.json")):
            rows.append(_neural_row(path))
        for path in sorted(root.rglob("metrics.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("feature") == "duration_seconds":
                rows.append(_duration_row(path, data))
    runs = pd.DataFrame(rows)
    if runs.empty:
        return runs
    runs = runs.drop_duplicates(subset="run_dir")
    runs["task"] = pd.Categorical(runs["task"], categories=TASK_ORDER, ordered=True)
    return runs.sort_values(["method", "task", "seed"], na_position="first").reset_index(drop=True)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    value_cols = [f"{s}_{m}" for s in SPLITS for m in METRICS]
    grouped = runs.groupby(["method", "task"], observed=True)
    summary = grouped[value_cols].agg(["mean", "std"])
    summary.columns = [f"{col}_{stat}" for col, stat in summary.columns]
    summary.insert(0, "n_seeds", grouped["seed"].count().where(lambda n: n > 0, 1))
    seeds = grouped["seed"].apply(
        lambda s: ", ".join(str(int(v)) for v in sorted(s.dropna())) or "deterministic"
    )
    summary.insert(1, "seeds", seeds)
    return summary.reset_index()


def test_ccc_grid(summary: pd.DataFrame) -> pd.DataFrame:
    return summary.pivot(index="method", columns="task", values="test_ccc_mean")


def write_workbook(runs: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = summarize(runs)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        test_ccc_grid(summary).round(4).to_excel(writer, sheet_name="Test CCC")
        summary.round(4).to_excel(writer, sheet_name="Summary", index=False)
        runs.round(4).to_excel(writer, sheet_name="Runs", index=False)
    return path
