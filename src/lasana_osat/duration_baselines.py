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
``spline``  nonlinear sensitivity analysis: cubic spline basis (3 or 4 knots at
            TRAIN-duration quantiles, boundary knots included, linear
            extrapolation, one basis dropped for the intercept) followed by
            ridge with alpha 0.1, 1 or 10. The six candidates are fitted on
            TRAIN only; the one with the highest validation CCC is frozen and
            evaluated (ties keep fewer knots, then smaller alpha). It is never
            refit on TRAIN + validation, and test labels are not read during
            selection.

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
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer

from .core import (
    LasanaRecord,
    canonical_lasana_task,
    compute_metrics,
    discover_lasana_records,
)

SPLITS = ("train", "val", "test")

SPLINE_KNOT_COUNTS = (3, 4)
SPLINE_ALPHAS = (0.1, 1.0, 10.0)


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
# Models: each takes TRAIN and validation durations/scores and returns
# (predict_fn, info). Only the spline uses validation (for model selection).
# ---------------------------------------------------------------------------

PredictFn = Callable[[np.ndarray], np.ndarray]


def fit_ols(
    durations: np.ndarray, scores: np.ndarray, val_durations: np.ndarray, val_scores: np.ndarray
) -> Tuple[PredictFn, dict]:
    if durations.size < 2:
        raise RuntimeError("At least two TRAIN recordings are needed for OLS.")
    model = LinearRegression().fit(durations.reshape(-1, 1), scores)
    info = {
        "model": "LinearRegression (OLS) on raw seconds",
        "intercept": float(model.intercept_),
        "slope_per_second": float(model.coef_[0]),
    }
    return (lambda x: model.predict(np.asarray(x, dtype=np.float64).reshape(-1, 1))), info


def fit_spline(
    durations: np.ndarray, scores: np.ndarray, val_durations: np.ndarray, val_scores: np.ndarray
) -> Tuple[PredictFn, dict]:
    if durations.size < 2 or val_durations.size < 2:
        raise RuntimeError("At least two TRAIN and two validation recordings are needed.")
    for name, values in (("TRAIN durations", durations), ("TRAIN GRS", scores),
                         ("validation durations", val_durations), ("validation GRS", val_scores)):
        if not np.isfinite(values).all():
            raise RuntimeError(f"Non-finite values in {name}.")
    if np.unique(durations).size < max(SPLINE_KNOT_COUNTS):
        raise RuntimeError("Too few unique TRAIN durations for the requested knots.")

    x_train = durations.reshape(-1, 1)
    x_val = val_durations.reshape(-1, 1)
    best_model, best, candidates = None, None, []
    # Exact ties keep the earlier candidate: fewer knots, then smaller alpha.
    for n_knots in sorted(SPLINE_KNOT_COUNTS):
        for alpha in sorted(SPLINE_ALPHAS):
            model = Pipeline([
                ("spline", SplineTransformer(
                    n_knots=int(n_knots), degree=3, knots="quantile",
                    include_bias=False, extrapolation="linear",
                )),
                ("ridge", Ridge(alpha=float(alpha), fit_intercept=True, solver="svd")),
            ]).fit(x_train, scores)
            val_metrics = compute_metrics(val_scores, model.predict(x_val))
            candidate = {"n_knots": int(n_knots), "alpha": float(alpha),
                         "val_ccc": float(val_metrics["ccc"]), "val_mae": float(val_metrics["mae"])}
            candidates.append(candidate)
            if np.isfinite(candidate["val_ccc"]) and (best is None or candidate["val_ccc"] > best["val_ccc"]):
                best_model, best = model, candidate
    if best_model is None:
        raise RuntimeError("No spline candidate produced a finite validation CCC.")
    for candidate in candidates:
        candidate["selected"] = candidate is best

    ridge = best_model.named_steps["ridge"]
    info = {
        "model": "SplineTransformer (cubic, quantile knots, linear extrapolation, no bias) + Ridge",
        "selection_metric": "validation_ccc",
        "selected_n_knots": best["n_knots"],
        "selected_alpha": best["alpha"],
        "selected_val_ccc": best["val_ccc"],
        "refit_train_plus_validation": False,
        "ridge_coefficients": ridge.coef_.tolist(),
        "ridge_intercept": float(ridge.intercept_),
        "spline_knot_vector": best_model.named_steps["spline"].bsplines_[0].t.tolist(),
        "validation_candidates": candidates,
    }
    return (lambda x: best_model.predict(np.asarray(x, dtype=np.float64).reshape(-1, 1))), info


METHODS: Dict[str, Callable[..., Tuple[PredictFn, dict]]] = {
    "ols": fit_ols,
    "spline": fit_spline,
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

    if table["recording_id"].duplicated().any():
        raise RuntimeError(f"Duplicate recording IDs for {task}.")
    missing = set(SPLITS) - set(table["split"])
    if missing:
        raise RuntimeError(f"{task} is missing official splits: {sorted(missing)}")
    train = table[table["split"].eq("train")]
    val = table[table["split"].eq("val")]
    predict, model_info = METHODS[method](
        train["duration_seconds"].to_numpy(np.float64),
        train["score"].to_numpy(np.float64),
        val["duration_seconds"].to_numpy(np.float64),
        val["score"].to_numpy(np.float64),
    )
    table["prediction"] = predict(table["duration_seconds"].to_numpy(np.float64))

    summary = {"method": method, "task": task}
    if method == "spline":
        summary["selected_n_knots"] = model_info["selected_n_knots"]
        summary["selected_alpha"] = model_info["selected_alpha"]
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
