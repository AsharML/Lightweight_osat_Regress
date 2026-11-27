"""Duration-only GRS baselines (Paper 2, Section 2.6.1).

These models see no video content: the only input is the recording duration
in seconds (left-camera source-frame count divided by its reported frame rate).
Each model is fitted on the official TRAIN split of one task and evaluated on
train, validation and test.

Methods
-------
``ols``     ordinary least squares, ``GRS = intercept + slope * duration``.
            Primary baseline; also the model whose residual the visual
            residual experiment (Section 2.6.3) learns.

The fits are deterministic, so there are no seeds.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from .core import (
    LasanaRecord,
    canonical_lasana_task,
    compute_metrics,
    discover_lasana_records,
)

SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------------------
# Durations
# ---------------------------------------------------------------------------

def video_duration_seconds(video_path: str | Path) -> float:
    """Duration from container metadata: frame count / reported FPS."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
    finally:
        capture.release()
    if not (np.isfinite(frame_count) and np.isfinite(fps) and fps > 0 and frame_count > 0):
        raise RuntimeError(
            f"Invalid duration metadata for {video_path}: frame_count={frame_count}, fps={fps}"
        )
    return frame_count / fps


def build_duration_table(records: Sequence[LasanaRecord]) -> pd.DataFrame:
    """One row per recording: id, split, released GRS, duration, video path."""
    return pd.DataFrame(
        [
            {
                "recording_id": str(record.recording_id),
                "task": str(record.task),
                "split": str(record.split),
                "score": float(record.score),
                "duration_seconds": video_duration_seconds(record.video_path),
                "video_path": str(record.video_path),
            }
            for record in records
        ]
    )


# ---------------------------------------------------------------------------
# Models: each takes train durations/scores and returns (predict_fn, info)
# ---------------------------------------------------------------------------

PredictFn = Callable[[np.ndarray], np.ndarray]


def fit_ols(durations: np.ndarray, scores: np.ndarray) -> Tuple[PredictFn, dict]:
    if durations.size < 2:
        raise RuntimeError("At least two TRAIN recordings are needed for OLS.")
    model = LinearRegression().fit(durations.reshape(-1, 1), scores)
    info = {
        "model": "LinearRegression (OLS) on raw seconds",
        "intercept": float(model.intercept_),
        "slope_per_second": float(model.coef_[0]),
    }
    return (lambda x: model.predict(np.asarray(x, dtype=np.float64).reshape(-1, 1))), info


METHODS: Dict[str, Callable[[np.ndarray, np.ndarray], Tuple[PredictFn, dict]]] = {
    "ols": fit_ols,
}


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_task(
    method: str,
    lasana_root: str | Path,
    task: str,
    output_root: str | Path,
    camera: str = "left",
) -> dict:
    """Fit ``method`` for one task, save predictions and metrics, return the summary row."""
    if method not in METHODS:
        raise ValueError(f"Unknown duration-only method {method!r}; choose from {sorted(METHODS)}.")
    task = canonical_lasana_task(task)
    records = discover_lasana_records(str(lasana_root), task, camera=camera, require_all_videos=True)
    table = build_duration_table(records)

    train = table[table["split"].eq("train")]
    predict, model_info = METHODS[method](
        train["duration_seconds"].to_numpy(np.float64),
        train["score"].to_numpy(np.float64),
    )
    table["prediction"] = predict(table["duration_seconds"].to_numpy(np.float64))

    summary = {"method": method, "task": task}
    for split in SPLITS:
        part = table[table["split"].eq(split)]
        summary[f"{split}_n"] = int(len(part))
        for name, value in compute_metrics(part["score"], part["prediction"]).items():
            summary[f"{split}_{name}"] = value

    task_dir = Path(output_root) / method / task
    task_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(task_dir / "predictions.csv", index=False)
    (task_dir / "metrics.json").write_text(
        json.dumps(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "lasana_root": str(lasana_root),
                "camera": camera,
                "feature": "duration_seconds",
                "fit_split": "train",
                **model_info,
                "metrics": summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary


def run(
    method: str,
    lasana_root: str | Path,
    tasks: Sequence[str],
    output_root: str | Path,
    camera: str = "left",
) -> pd.DataFrame:
    """Run ``method`` on every task; writes ``<output_root>/<method>/summary.csv``."""
    rows = []
    for task in tasks:
        row = run_task(method, lasana_root, task, output_root, camera=camera)
        print(
            f"{method} | {row['task']:<16} | "
            + " | ".join(
                f"{split} CCC={row[f'{split}_ccc']:.4f} rho={row[f'{split}_spearman']:.4f} MAE={row[f'{split}_mae']:.4f}"
                for split in ("val", "test")
            ),
            flush=True,
        )
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary_path = Path(output_root) / method / "summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Summary in {summary_path}", flush=True)
    return summary
