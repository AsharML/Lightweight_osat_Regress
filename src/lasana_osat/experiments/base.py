"""Base experiment: everything the shared trainer needs from an experiment.

The defaults describe regression of the released GRS. Subclasses override only
what differs (frame cache, sampling, regression target, outputs).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from lasana_osat.core import LasanaRecord
from lasana_osat.engine import _run_loader, build_reference_feature_bank


class Experiment:
    name: str = ""
    version: str = ""
    # Released GRS (standardized with training mean and population SD).
    target_name: str = "GRS"
    # Error labels are loaded for GRS experiments because their datasets
    # attach them to each sample; the paper runs are regression-only.
    uses_error_labels: bool = True
    # Exponential smoothing of validation CCC for checkpoint selection
    # (0 = unsmoothed). The launcher's ``ccc_smoothing_factor`` overrides it.
    default_ccc_smoothing: float = 0.5
    # Extra settings that must match a checkpoint before resuming it.
    critical_config_keys: Tuple[str, ...] = ()

    # --- configuration -----------------------------------------------------
    def configure(self, config: dict) -> None:
        """Normalize the configuration before anything else runs."""

    def after_checkpoint_config(self, config: dict) -> None:
        """Re-normalize after settings are reused from a checkpoint."""

    def before_output(self, config: dict, train_records_all, val_records, test_records) -> None:
        """Resolve anything the output name depends on (e.g. a clip budget)."""

    def method_name(self, config: dict, task: str, seed: int) -> str:
        raise NotImplementedError

    def default_output_root(self, root: str) -> Path:
        raise NotImplementedError

    # --- data ---------------------------------------------------------------
    def prepare_frames(self, *, records, train_records_all, val_records, test_records,
                       config: dict) -> Dict[str, str]:
        """Build or locate the frame cache; return recording_id -> directory."""
        raise NotImplementedError

    def describe_sampling(self, config: dict) -> List[str]:
        return []

    def duration_seconds(self, records: Sequence[LasanaRecord], frame_dirs: Dict[str, str],
                         config: dict) -> List[float]:
        raise NotImplementedError

    def targets(self, train_records_all: Sequence[LasanaRecord], frame_dirs: Dict[str, str],
                config: dict) -> Tuple[float, float]:
        """Return (mean, std) used to standardize the regression target."""
        scores = [r.score for r in train_records_all]
        return float(np.mean(scores)), max(float(np.std(scores, ddof=0)), 1e-8)

    def build_datasets(self, *, train_records, val_records, test_records, reference_records,
                       frame_dirs, score_mean, score_std, config) -> dict:
        """Return datasets keyed train, val, val_final, test_final,
        reference_train, reference_eval."""
        raise NotImplementedError

    def on_train_epoch(self, datasets: dict, epoch: int) -> None:
        """Called before each training epoch."""

    def on_validation(self, datasets: dict, epoch: int, eval_every: int) -> None:
        """Called before each validation check."""

    # --- model passes -------------------------------------------------------
    run_loader = staticmethod(_run_loader)
    build_reference_bank = staticmethod(build_reference_feature_bank)

    # --- outputs ------------------------------------------------------------
    def checkpoint_extras(self, config: dict, score_mean: float, score_std: float) -> dict:
        return {}

    def format_metrics(self, prefix: str, loss: float, metrics: Dict[str, float]) -> str:
        return (
            f"{prefix} loss {loss:.4f} | CCC {metrics['ccc']:.3f} | "
            f"rho {metrics['spearman']:.3f} | MAE {metrics['mae']:.4f}"
        )

    def final_split_message(self, split_name: str, metrics: Dict[str, float]) -> str:
        return (
            f"{split_name:>5}: MAE={metrics['mae']:.4f} | "
            f"Spearman={metrics['spearman']:.4f} | "
            f"Pearson={metrics['pearson']:.4f} | CCC={metrics['ccc']:.4f}"
        )

    def reference_table(self, bank: dict) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "reference_id": bank["ids"],
                "reference_score": bank["scores_raw"],
                "reference_num_clips": bank["clip_counts"],
            }
        )

    def reference_summary(self, bank: dict, config: dict) -> dict:
        return {
            "ids": bank["ids"],
            "scores": bank["scores_raw"],
            "clip_counts": bank["clip_counts"],
            "selection": config.get("reference_selection", "top"),
            "train_only": True,
        }

    def sampling_summary(self, config: dict) -> dict:
        return {}

    def summary_extras(self, config: dict, score_mean: float, score_std: float) -> dict:
        return {}


def require_x3d_xs(config: dict) -> None:
    """Every experiment uses the X3D-XS backbone with native 4-frame clips."""
    variant = str(config.get("x3d_variant", "x3d_xs")).strip().lower().replace("-", "_")
    if variant not in {"x3d_xs", "xs"}:
        raise ValueError(
            f"x3d_variant={config.get('x3d_variant')!r} is not supported: every "
            "experiment uses the X3D-XS backbone."
        )
    config["x3d_variant"] = "x3d_xs"
    # Native X3D-XS input: 4-frame clips on a 2.5-Hz grid, 182-pixel crop.
    # Set before any experiment-specific sampling code fills its own defaults.
    config.setdefault("frames_per_clip", 4)
    config.setdefault("sample_fps", config.get("frame_grid_fps", 2.5))
    config.setdefault("frame_grid_fps", config["sample_fps"])
    config.setdefault("crop_size", 182)
    if int(config["frames_per_clip"]) != 4:
        raise ValueError("X3D-XS uses 4-frame clips (frames_per_clip=4).")
    if float(config["sample_fps"]) != 2.5 or float(config["frame_grid_fps"]) != 2.5:
        raise ValueError("X3D-XS clips use a 2.5-Hz frame grid.")
    if int(config["crop_size"]) != 182:
        raise ValueError("X3D-XS uses a 182-pixel crop.")
