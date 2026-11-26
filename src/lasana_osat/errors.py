"""Shared errors code used by the LASANA trainers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple
import numpy as np
import pandas as pd
from lasana_osat.core import canonical_lasana_task


LASANA_BASELINE_ERRORS = {
    "PegTransfer": ("object_dropped_within_fov",),
    "CircleCutting": ("gauze_detached",),
    "BalloonResection": ("balloon_opened", "balloon_damaged"),
    "SutureAndKnot": ("needle_dropped",),
}


def _parse_binary_annotation(value) -> int:
    if pd.isna(value):
        raise ValueError("Missing LASANA error annotation.")
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        if float(value) in {0.0, 1.0}:
            return int(value)
    text_value = str(value).strip().lower()
    if text_value in {"true", "t", "yes", "y", "1"}:
        return 1
    if text_value in {"false", "f", "no", "n", "0"}:
        return 0
    raise ValueError(f"Cannot parse binary LASANA annotation value {value!r}.")


def load_lasana_error_labels(
    lasana_root: str,
    task: str,
    annotation_dir: Optional[str] = None,
) -> Tuple[Dict[str, float], str]:
    """Load the paper's representative video-level error for one LASANA task."""
    task = canonical_lasana_task(task)
    columns = LASANA_BASELINE_ERRORS[task]
    root = Path(lasana_root)
    ann_dir = Path(annotation_dir) if annotation_dir else root / "Annotation"
    annotation_path = ann_dir / f"{task}.csv"
    if not annotation_path.exists():
        raise FileNotFoundError(f"Annotation file not found: {annotation_path}")

    table = pd.read_csv(annotation_path, sep=";")
    lookup = {str(column).strip().lower(): str(column) for column in table.columns}
    id_column = next(
        (lookup[key] for key in ("id", "recording_id", "video_id", "video") if key in lookup),
        None,
    )
    if id_column is None:
        raise KeyError(f"No recording ID column in {annotation_path}: {list(table.columns)}")

    resolved_columns: List[str] = []
    for requested in columns:
        actual = lookup.get(requested.lower())
        if actual is None:
            raise KeyError(
                f"Required LASANA error column {requested!r} is absent from "
                f"{annotation_path}. Available columns: {list(table.columns)}"
            )
        resolved_columns.append(actual)

    labels: Dict[str, float] = {}
    for row in table[[id_column, *resolved_columns]].itertuples(index=False, name=None):
        recording_id = str(row[0]).strip()
        component_labels = [_parse_binary_annotation(value) for value in row[1:]]
        labels[recording_id] = float(any(component_labels))

    error_name = "_OR_".join(columns)
    return labels, error_name


def compute_error_metrics(
    targets: Sequence[float],
    probabilities: Sequence[float],
    threshold: float = 0.5,
) -> Dict[str, float]:
    target_array = np.asarray(targets, dtype=np.float64)
    probability_array = np.asarray(probabilities, dtype=np.float64)
    valid = np.isfinite(target_array) & np.isfinite(probability_array)
    if not np.any(valid):
        return {
            "error_accuracy": float("nan"),
            "error_balanced_accuracy": float("nan"),
            "error_sensitivity": float("nan"),
            "error_specificity": float("nan"),
        }

    truth = target_array[valid].astype(np.int64)
    predicted = (probability_array[valid] >= float(threshold)).astype(np.int64)
    tp = int(np.sum((truth == 1) & (predicted == 1)))
    tn = int(np.sum((truth == 0) & (predicted == 0)))
    fp = int(np.sum((truth == 0) & (predicted == 1)))
    fn = int(np.sum((truth == 1) & (predicted == 0)))
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    balanced = (
        0.5 * (sensitivity + specificity)
        if np.isfinite(sensitivity) and np.isfinite(specificity)
        else float("nan")
    )
    return {
        "error_accuracy": float(np.mean(predicted == truth)),
        "error_balanced_accuracy": float(balanced),
        "error_sensitivity": float(sensitivity),
        "error_specificity": float(specificity),
    }
