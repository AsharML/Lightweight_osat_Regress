"""
Step 3B: duration baseline plus a visual residual for LASANA GRS regression.

The experiment answers one narrow question: does video explain GRS variation
that a duration-only model cannot explain?  For each task, the script:

1. fits ``GRS = intercept + slope * duration_seconds`` on official TRAIN only,
2. defines ``visual_residual = actual_GRS - duration_prediction``,
3. trains one X3D score branch to predict that residual, and
4. reconstructs ``final_GRS = duration_prediction + visual_residual_prediction``.

Duration is deliberately not supplied to the neural network.  It enters only
through the frozen, training-only linear baseline.  The visual model therefore
cannot improve by simply relearning duration.

There is no TCN. Each video is represented as a sequence of X3D clip tokens.
The original pretrained X3D representation is retained,
and a shared 2048->attention_dim projection creates target and reference
tokens. The target tokens feed two branches:

1. an absolute branch that predicts the score directly from the target video,
2. an exemplar branch that uses multi-head cross-attention against labelled
   training references and predicts reference-relative score differences.

Only score regression is active.  Error heads and error losses are disabled.
The recommended first run is Peg Transfer with the exemplar-only branch,
because that is the task where exemplar prediction previously improved most
over absolute prediction while duration alone was already strong.

Backbone policy
---------------
* ``x3d_variant`` selects ``x3d_xs`` or ``x3d_m`` (default: ``x3d_m``).
* The X3D stem and residual stages 1-3 are frozen.
* X3D residual stage 4 and the original X3D head are trainable.
* The attention/projection/pooling/regression modules are trainable.
* Reference tokens are refreshed from the current shared backbone every epoch.
  By default they are detached while each target video is optimized. This keeps
  the exact two-pass feature-gradient method practical: Stage 4 is updated from
  the target branch, while all references still use the same current backbone.

Reference policy
----------------
* References are selected only from the official LASANA training split.
* The default bank contains the highest-scoring training recordings.
* Reference recordings are excluded from target training by default, avoiding
  target/reference self-comparisons.
* Validation and test labels are never used for reference selection.

Sampling
--------
The sampled frame-grid rate is configurable through ``sample_fps`` (default:
4 Hz), and ``frames_per_clip`` is independently configurable (default: 16).
The fixed observation budget K is derived from the median cached-grid duration
of official TRAIN videos only. Every target, reference, validation video, and
test video contributes exactly K clips. Each clip contains consecutive cached
frames, while the K clip starts are distributed across the complete recording:
training chooses one random start per temporal stratum on every epoch and
evaluation uses deterministic stratum midpoints. This preserves full-procedure
coverage without taking one contiguous K-clip crop.

Augmentation
------------
With ``augmentation_backend="gpu"``, the dataset returns full cached-frame
``uint8`` clips and ``prepare_clips`` applies a temporally consistent spatial
and photometric transform, crop, conversion, and X3D normalization on CUDA.
Validation/test clips and non-augmented training clips receive a deterministic
center crop. ``augmentation_backend="cpu"`` remains available as a fallback.

Recovery
--------
The code keeps the robust behaviour of the Stage-4 direct-regression script:
atomic best/last checkpoints, epoch rollback, RNG restoration, loader timeout,
worker fallback, crash reports, evaluation-only recovery, and visible final
split progress.
"""

from __future__ import annotations

import copy
import faulthandler
import gc
import hashlib
import json
import math
import os
import pickle
import random
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# Reuse the tested LASANA discovery/cache/dataset and robust loader utilities
# from Step 2. Keep both files in the same directory.
from lasana_osat.errors import (
    LASANA_BASELINE_ERRORS,
    _parse_binary_annotation,
    compute_error_metrics,
    load_lasana_error_labels,
)
from lasana_osat.models import (
    MultiReferenceCrossAttentionHead,
    TemporalAttentionPooling,
    TrainableX3DStage4,
    X3DStage4MultiRefRegressor,
    X3D_VARIANT_SPECS,
    _normalize_x3d_variant,
    _sinusoidal_encoding,
    _total_regression_loss,
)
from lasana_osat.references import (
    choose_train_reference_bank,
)
from lasana_osat.runtime import (
    _forward_watchdog_child_output,
)
from lasana_osat.training import (
    _capture_rng_state,
    _extract_branch_details,
    _make_grad_scaler,
    _restore_model_optimizer,
)
from lasana_osat.core import (
    TASK_DEFAULT_LR,
    LasanaRecord,
    LasanaX3DVideoDataset,
    _amp_context,
    _apply_consistent_clip_augmentation,
    _atomic_torch_save,
    _center_crop_clip,
    _clip_augmentation_parameters,
    _clips_uint8_to_tensor,
    _history_indicates_early_stop,
    _is_recoverable_loader_error,
    _load_history,
    _load_training_checkpoint,
    _make_loader,
    _read_cached_jpeg_rgb,
    _restore_rng_state,
    _shutdown_loader,
    _worker_fallback_sequence,
    _write_crash_report,
    cache_one_video_frame_grid,
    canonical_lasana_task,
    compute_metrics,
    count_parameters,
    discover_lasana_records,
    freeze_batchnorm_stats,
    set_reproducible_seed,
    prepare_clips,
    
)


CODE_VERSION = "2026-11-26-duration-visual-residual-train-ols-augmented-refs-v2"


def _configure_x3d_sampling(config: dict) -> None:
    """Resolve backbone and temporal settings before caching or model creation."""
    variant = _normalize_x3d_variant(config.get("x3d_variant", "x3d_m"))
    sample_fps = float(
        config.get("sample_fps", config.get("frame_grid_fps", 4.0))
    )
    frames_per_clip = int(config.get("frames_per_clip", 16))
    candidate_stride = int(config.get("clip_candidate_stride_frames", 1))
    augmentation_backend = str(
        config.get("augmentation_backend", "cpu")
    ).strip().lower()
    if sample_fps <= 0.0:
        raise ValueError("sample_fps must be positive.")
    if frames_per_clip <= 0:
        raise ValueError("frames_per_clip must be positive.")
    if candidate_stride <= 0:
        raise ValueError("clip_candidate_stride_frames must be positive.")
    if augmentation_backend not in {"cpu", "gpu"}:
        raise ValueError("augmentation_backend must be 'cpu' or 'gpu'.")

    config["x3d_variant"] = variant
    config["sample_fps"] = sample_fps
    # The existing frame-cache helper reads frame_grid_fps.
    config["frame_grid_fps"] = sample_fps
    config["frames_per_clip"] = frames_per_clip
    config["clip_candidate_stride_frames"] = candidate_stride
    config["augmentation_backend"] = augmentation_backend
    config.setdefault("crop_size", X3D_VARIANT_SPECS[variant]["crop_size"])
    if variant == "x3d_m":
        # Sixteen-frame 224-pixel clips are substantially heavier than the old
        # four-frame X3D-XS setting. These remain user-overridable.
        config.setdefault("micro_batch_size_grad", 2)
        config.setdefault("micro_batch_size_nograd", 4)
    else:
        config.setdefault("micro_batch_size_grad", 4)
        config.setdefault("micro_batch_size_nograd", 8)


_WATCHDOG_HEARTBEAT_PATH: Optional[Path] = None
_WATCHDOG_LAST_TOUCH = 0.0


def _watchdog_touch(force: bool = False) -> None:
    """Refresh the supervisor heartbeat after genuine forward progress."""
    global _WATCHDOG_LAST_TOUCH
    path = _WATCHDOG_HEARTBEAT_PATH
    if path is None:
        return
    now = time.monotonic()
    if not force and now - _WATCHDOG_LAST_TOUCH < 5.0:
        return
    try:
        path.touch(exist_ok=True)
        _WATCHDOG_LAST_TOUCH = now
    except OSError:
        # A heartbeat-file failure must never alter model training.
        pass


def _cache_lasana_frame_grids_with_heartbeat(
    records: Sequence[LasanaRecord],
    config: dict,
) -> Dict[str, str]:
    """Cache one recording at a time so cache progress is also observable."""
    output: Dict[str, str] = {}
    iterator = tqdm(records, desc="Caching LASANA X3D frame grids")
    for record in iterator:
        _watchdog_touch(force=True)
        output[record.recording_id] = str(
            cache_one_video_frame_grid(record, config)
        )
        _watchdog_touch(force=True)
    return output

def _cache_lasana_frame_grids_with_heartbeat(
    records: Sequence[LasanaRecord],
    config: dict,
) -> Dict[str, str]:
    """Find and link existing fixed-K cache directories without caching anything."""
    output: Dict[str, str] = {}
    root = Path(config.get("frame_cache_root"))
    
    print(f"\n[CACHE LINKING] Scanning for pre-existing fixed caches in {root}...")
    iterator = tqdm(records, desc="Linking existing cache")
    
    for record in iterator:
        _watchdog_touch(force=True)
        
        # Recursively search the cache root for the recording_id folder
        matches = list(root.rglob(record.recording_id))
        valid_matches = [m for m in matches if m.is_dir() and (m / "metadata.json").exists()]
        
        if not valid_matches:
            raise FileNotFoundError(
                f"Could not find an existing cache directory containing metadata.json "
                f"for {record.recording_id} inside {root}. "
                "Ensure the variable duration code generated it first."
            )
            
        # Link to the exact folder we found on disk
        output[record.recording_id] = str(valid_matches[0])
        _watchdog_touch(force=True)
        
    return output

# Representative error targets used by the LASANA paper (one per task).

# The paper replaces global average pooling with global max pooling only for
# the two brief, localized error events below.
LASANA_BASELINE_ERROR_POOLING = {
    "PegTransfer": "max",
    "CircleCutting": "mean",
    "BalloonResection": "mean",
    "SutureAndKnot": "max",
}


# -----------------------------------------------------------------------------
# Reference selection
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# Attention head: no TCN
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# Feature extraction, reference refresh, training, and prediction
# -----------------------------------------------------------------------------

def _backbone_features_no_grad(
    model: X3DStage4MultiRefRegressor,
    clips: torch.Tensor,
    micro_batch: int,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: str,
    config: dict,
    training: bool = False,
) -> torch.Tensor:
    outputs: List[torch.Tensor] = []

    with torch.no_grad():
        for start in range(0, clips.shape[0], micro_batch):
            _watchdog_touch()
            x = prepare_clips(
                clips[start:start + micro_batch],
                device=device,
                config=config,
                training=training,
            )

            if not x.is_floating_point():
                raise RuntimeError(
                    "prepare_clips returned a non-floating tensor: "
                    f"dtype={x.dtype}"
                )

            with _amp_context(device, amp_enabled, amp_dtype):
                features = model.backbone(x)

            outputs.append(features.float().detach())
            _watchdog_touch()

    if not outputs:
        raise RuntimeError("No backbone features were produced.")

    result = torch.cat(outputs, dim=0)
    _watchdog_touch(force=True)
    return result

@torch.no_grad()
def build_reference_feature_bank(
    model: X3DStage4MultiRefRegressor,
    reference_dataset: LasanaX3DVideoDataset,
    device: torch.device,
    config: dict,
    description: str,
) -> dict:
    """Refresh reference features sequentially to avoid whole-bank RAM spikes."""
    was_training = model.training
    model.eval()
    micro = max(1, int(config.get("micro_batch_size_nograd", 32)))
    amp_enabled = bool(config.get("amp", True))
    amp_dtype = str(config.get("amp_dtype", "bfloat16"))

    feature_bank: List[torch.Tensor] = []
    ids: List[str] = []
    raw_scores: List[float] = []
    normalized_scores: List[float] = []
    actual_scores: List[float] = []
    duration_predictions: List[float] = []
    normalized_durations: List[float] = []
    error_targets: List[float] = []
    clip_counts: List[int] = []

    iterator = range(len(reference_dataset))
    if bool(config.get("show_reference_refresh_progress", False)):
        iterator = tqdm(
            iterator,
            total=len(reference_dataset),
            desc=description,
            dynamic_ncols=True,
            leave=False,
        )

    _watchdog_touch(force=True)
    for index in iterator:
        _watchdog_touch(force=True)
        sample = reference_dataset[index]
        reference_training = bool(
            getattr(reference_dataset, "train", False)
        )

        features = _backbone_features_no_grad(
            model=model,
            clips=sample["clips"],
            micro_batch=micro,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            config=config,
            training=reference_training,
        )
        feature_bank.append(features.detach())
        ids.append(str(sample["recording_id"]))
        raw_scores.append(float(sample["raw_target"].item()))
        normalized_scores.append(float(sample["target"].item()))
        actual_scores.append(float(sample["actual_score"].item()))
        duration_predictions.append(
            float(sample["duration_baseline_prediction"].item())
        )
        if "duration_norm" in sample:
            normalized_durations.append(float(sample["duration_norm"].item()))
        if "error_target" in sample:
            error_targets.append(float(sample["error_target"].item()))
        clip_counts.append(int(sample["num_clips"]))
        del sample
        _watchdog_touch(force=True)

    if was_training:
        model.train()
        if bool(config.get("freeze_batchnorm_stats", True)):
            freeze_batchnorm_stats(model)

    return {
        "features": feature_bank,
        "scores_norm": torch.tensor(
            normalized_scores, dtype=torch.float32, device=device
        ),
        "durations_norm": (
            torch.tensor(normalized_durations, dtype=torch.float32, device=device)
            if len(normalized_durations) == len(feature_bank)
            else None
        ),
        "error_targets": (
            torch.tensor(error_targets, dtype=torch.float32, device=device)
            if len(error_targets) == len(feature_bank)
            else None
        ),
        "scores_raw": raw_scores,
        "actual_scores": actual_scores,
        "duration_predictions": duration_predictions,
        "ids": ids,
        "clip_counts": clip_counts,
    }


class LasanaX3DVideoDatasetWithDuration(LasanaX3DVideoDataset):
    """Fixed-K clips labelled with a training-only duration residual."""

    _VALID_POLICIES = {"random_stratified", "deterministic_stratified"}

    def __init__(
        self,
        records: Sequence[LasanaRecord],
        frame_dirs: Dict[str, str],
        score_mean: float,
        score_std: float,
        train: bool,
        config: dict,
        sampling_policy: str,
        schedule_namespace: str,
    ):
        super().__init__(
            records,
            frame_dirs,
            score_mean,
            score_std,
            train=train,
            config=config,
        )
        # The imported base dataset defaults to native X3D-XS clips. This
        # experiment deliberately makes temporal clip length configurable.
        self.frames_per_clip = int(self.config["frames_per_clip"])
        self.candidate_stride_frames = int(
            self.config.get("clip_candidate_stride_frames", 1)
        )
        policy = str(sampling_policy).strip().lower()
        if policy not in self._VALID_POLICIES:
            raise ValueError(
                f"sampling_policy must be one of {sorted(self._VALID_POLICIES)}; "
                f"received {sampling_policy!r}."
            )
        self.sampling_policy = policy
        self.schedule_namespace = str(schedule_namespace)
        self.fixed_clip_count = int(
            self.config.get("duration_controlled_fixed_k", 0)
        )
        if self.fixed_clip_count <= 0:
            raise ValueError(
                "Variable duration control requires duration_controlled_fixed_k > 0."
            )

        # Shared memory makes set_epoch() visible inside persistent DataLoader
        # workers. Crop selection itself is stateless and reproducible, so a
        # retried epoch receives exactly the same windows.
        self._epoch = torch.zeros(1, dtype=torch.int64).share_memory_()

        for record in self.records:
            candidate_count = self._candidate_count(record.recording_id)
            if candidate_count < self.fixed_clip_count:
                raise RuntimeError(
                    f"{record.recording_id} has {candidate_count} valid clip starts, "
                    f"fewer than fixed K={self.fixed_clip_count}. Reduce "
                    "frames_per_clip, reduce K, or reduce "
                    "clip_candidate_stride_frames."
                )

    def set_epoch(self, epoch: int) -> None:
        self._epoch[0] = max(0, int(epoch))

    def _candidate_count(self, recording_id: str) -> int:
        num_frames = len(self.frame_files[recording_id])
        if num_frames < self.frames_per_clip:
            return 0
        return 1 + (
            (num_frames - self.frames_per_clip) // self.candidate_stride_frames
        )

    def _clip_frame_starts(self, recording_id: str) -> Tuple[List[int], int]:
        """Select one valid clip start from every full-video temporal stratum."""
        candidate_count = self._candidate_count(recording_id)
        if candidate_count < self.fixed_clip_count:
            raise RuntimeError(
                f"{recording_id} cannot supply K={self.fixed_clip_count} distinct "
                f"clip starts; only {candidate_count} are available."
            )

        edges = np.linspace(
            0.0,
            float(candidate_count),
            num=self.fixed_clip_count + 1,
        )
        rng: Optional[np.random.Generator] = None
        if self.sampling_policy == "random_stratified":
            seed_material = (
                f"{int(self.config.get('seed', 2))}|{self.schedule_namespace}|"
                f"{recording_id}|{int(self._epoch[0].item())}"
            ).encode("utf-8")
            epoch_seed = int.from_bytes(
                hashlib.blake2b(seed_material, digest_size=8).digest(), "little"
            )
            rng = np.random.default_rng(epoch_seed)

        candidate_indices: List[int] = []
        for stratum in range(self.fixed_clip_count):
            lower = int(math.floor(float(edges[stratum])))
            upper = int(math.floor(float(edges[stratum + 1])))
            upper = max(lower + 1, min(candidate_count, upper))
            if rng is None:
                candidate_index = (lower + upper - 1) // 2
            else:
                candidate_index = int(rng.integers(lower, upper))
            candidate_indices.append(candidate_index)

        frame_starts = [
            index * self.candidate_stride_frames for index in candidate_indices
        ]
        return frame_starts, candidate_count

    def __getitem__(self, index: int) -> dict:
        backend = str(
            self.config.get("augmentation_backend", "cpu")
        ).strip().lower()
        if backend not in {"cpu", "gpu"}:
            raise ValueError(
                "augmentation_backend must be 'cpu' or 'gpu'."
            )

        record = self.records[index]
        files = self.frame_files[record.recording_id]
        frame_starts, candidate_count = self._clip_frame_starts(record.recording_id)

        clip_arrays: List[np.ndarray] = []
        augment_probability = float(
            self.config.get("augmentation_probability", 0.9)
        )
        for frame_start in frame_starts:
            images = [
                _read_cached_jpeg_rgb(files[frame_start + offset], self.config)
                for offset in range(self.frames_per_clip)
            ]
            if self.train and random.random() < augment_probability:
                if backend == "cpu":
                    frame_h, frame_w = images[0].shape[:2]
                    params = _clip_augmentation_parameters(
                        self.config, frame_h, frame_w, self.crop_size
                    )
                    clip = _apply_consistent_clip_augmentation(
                        images, params, self.crop_size
                    )
                else:
                    # Preserve the full cached frame for CUDA augmentation.
                    # prepare_clips() applies one transform consistently to all
                    # T frames and then crops/normalizes on the GPU.
                    cache_size = int(
                        self.config.get("frame_cache_size", 224)
                    )
                    clip = _center_crop_clip(images, cache_size)
            else:
                clip = _center_crop_clip(
                    images,
                    self.crop_size
                    if backend == "cpu"
                    else int(self.config.get("frame_cache_size", 224)),
                )
            clip_arrays.append(clip)

        clips_np = np.stack(clip_arrays, axis=0)
        if backend == "cpu":
            # CPU augmentation has already cropped and normalized the clips.
            clips = _clips_uint8_to_tensor(clips_np)
        else:
            # N,T,H,W,C -> N,C,T,H,W. Keep uint8 so transfer is compact and
            # prepare_clips() can augment, crop, convert and normalize on CUDA.
            clips = (
                torch.from_numpy(clips_np)
                .permute(0, 4, 1, 2, 3)
                .contiguous()
            )
        # grid_fps = max(float(self.config["sample_fps"]), 1e-8)
        # duration_seconds = float(len(files) / grid_fps)
        # Read true duration from the fixed-cache metadata instead of counting files
        metadata_path = Path(self.frame_dirs[record.recording_id]) / "metadata.json"
        duration_seconds = float(json.loads(metadata_path.read_text(encoding="utf-8"))["duration_seconds"])
        duration_intercept = float(
            self.config["duration_baseline_intercept"]
        )
        duration_slope = float(
            self.config["duration_baseline_slope_per_second"]
        )
        duration_prediction = duration_intercept + duration_slope * duration_seconds
        residual_target = float(record.score) - duration_prediction
        normalized_residual = (
            residual_target - self.score_mean
        ) / self.score_std
        sample = {
            "clips": clips,
            # ``target`` and ``raw_target`` are the visual-residual labels used
            # by the absolute/exemplar model and its reference bank.
            "target": torch.tensor([normalized_residual], dtype=torch.float32),
            "raw_target": torch.tensor([residual_target], dtype=torch.float32),
            "actual_score": torch.tensor([record.score], dtype=torch.float32),
            "duration_baseline_prediction": torch.tensor(
                [duration_prediction], dtype=torch.float32
            ),
            "recording_id": record.recording_id,
            "split": record.split,
            "num_clips": int(clips.shape[0]),
            "total_sequential_clips": int(
                math.ceil(len(files) / self.frames_per_clip)
            ),
            "total_candidate_clips": int(candidate_count),
            "first_clip_index": int(
                frame_starts[0] // self.candidate_stride_frames
            ),
            "last_clip_index": int(
                frame_starts[-1] // self.candidate_stride_frames
            ),
            "first_clip_start_frame": int(frame_starts[0]),
            "last_clip_start_frame": int(frame_starts[-1]),
            "sampling_policy": self.sampling_policy,
            "augmentation_backend": backend,
            "below_train_fixed_k": bool(
                math.ceil(len(files) / self.frames_per_clip)
                < self.fixed_clip_count
            ),
            "short_video_exception": False,
        }

        duration_mean = float(
            self.config.get("duration_mean_train", 0.0)
        )
        duration_std = max(
            float(self.config.get("duration_std_train", 1.0)),
            1e-8,
        )
        duration_norm = (duration_seconds - duration_mean) / duration_std
        sample["duration_seconds"] = torch.tensor(
            [duration_seconds], dtype=torch.float32
        )
        sample["duration_norm"] = torch.tensor(
            [duration_norm], dtype=torch.float32
        )
        return sample

def _configure_variable_duration_control(
    train_records: Sequence[LasanaRecord],
    val_records: Sequence[LasanaRecord],
    test_records: Sequence[LasanaRecord],
    frame_dirs: Dict[str, str],
    config: dict,
) -> None:
    """Bypass median grid calculations and read K directly from the existing cache metadata."""
    fixed_k = int(config.get("duration_controlled_fixed_k", 0))
    
    # If set to 0, automatically extract it from the first available cache metadata
    if fixed_k <= 0:
        first_record = train_records[0]
        metadata_path = Path(frame_dirs[first_record.recording_id]) / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Cannot auto-detect K: Missing metadata for {first_record.recording_id}")
        
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        fixed_k = int(metadata["fixed_k"])
        print(f"[AUTO-DETECT] Successfully read fixed_k={fixed_k} from cache metadata.")

    frames_per_clip = int(config["frames_per_clip"])
    candidate_stride = int(config.get("clip_candidate_stride_frames", 1))
    
    config["contiguous_duration_control"] = False
    config["variable_duration_control"] = True
    config["duration_controlled_fixed_k"] = fixed_k
    config["duration_controlled_frames_per_clip"] = frames_per_clip
    config["duration_controlled_candidate_stride_frames"] = candidate_stride
    config["duration_controlled_sampling_policy"] = (
        "random start within fixed-cache strata for training; deterministic for eval"
    )
    print(f"[VARIABLE DURATION CONTROL] Reading pre-computed fixed cache for K={fixed_k}.")

def _duration_seconds_from_frame_dirs(
    records: Sequence[LasanaRecord],
    frame_dirs: Dict[str, str],
    config: dict,
) -> List[float]:
    """Read true duration from the fixed-cache metadata instead of counting JPEGs."""
    values: List[float] = []
    for record in records:
        metadata_path = Path(frame_dirs[record.recording_id]) / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Missing metadata.json for {record.recording_id}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        values.append(float(metadata["duration_seconds"]))
    return values


def _fit_train_only_duration_baseline(
    train_records: Sequence[LasanaRecord],
    frame_dirs: Dict[str, str],
    config: dict,
) -> Dict[str, float]:
    """Fit an intercept-plus-duration OLS model on official TRAIN only.

    The fitted coefficients are frozen before validation/test residuals are
    created.  On resume, recomputed coefficients must match the checkpointed
    values so a changed cache or dataset cannot silently redefine the target.
    """
    baseline_type = str(
        config.get("duration_baseline_type", "linear_ols")
    ).strip().lower()
    if baseline_type not in {"linear_ols", "ols", "linear"}:
        raise ValueError(
            "duration_baseline_type must be 'linear_ols'."
        )

    durations = np.asarray(
        _duration_seconds_from_frame_dirs(train_records, frame_dirs, config),
        dtype=np.float64,
    )
    scores = np.asarray(
        [float(record.score) for record in train_records],
        dtype=np.float64,
    )
    if durations.size < 2:
        raise RuntimeError(
            "At least two official TRAIN recordings are required to fit the "
            "duration baseline."
        )

    duration_mean = float(np.mean(durations))
    centered_duration = durations - duration_mean
    denominator = float(np.dot(centered_duration, centered_duration))
    if denominator <= np.finfo(np.float64).eps:
        slope = 0.0
    else:
        centered_scores = scores - float(np.mean(scores))
        slope = float(np.dot(centered_duration, centered_scores) / denominator)
    intercept = float(np.mean(scores) - slope * duration_mean)
    duration_predictions = intercept + slope * durations
    residuals = scores - duration_predictions
    residual_mean = float(np.mean(residuals))
    residual_std_unclamped = float(np.std(residuals, ddof=0))
    if residual_std_unclamped <= 1e-8:
        raise RuntimeError(
            "The TRAIN duration baseline leaves essentially no residual "
            "variance, so a visual-residual model is not identifiable."
        )
    residual_std = max(residual_std_unclamped, 1e-8)

    computed = {
        "duration_baseline_intercept": intercept,
        "duration_baseline_slope_per_second": slope,
        "residual_mean_train": residual_mean,
        "residual_std_train": residual_std,
    }
    if bool(config.get("duration_baseline_fitted", False)):
        for key, value in computed.items():
            saved_value = float(config[key])
            if not np.isclose(saved_value, value, rtol=1e-7, atol=1e-7):
                raise RuntimeError(
                    f"Recomputed {key}={value:.12g} does not match the "
                    f"checkpoint value {saved_value:.12g}. The frame cache or "
                    "training data changed; use a new output directory and "
                    "run_mode='restart'."
                )

    config.update(computed)
    config["duration_baseline_type"] = "linear_ols"
    config["duration_baseline_fit_split"] = "official_train_only"
    config["duration_baseline_fitted"] = True
    config["residual_target_definition"] = (
        "actual_grs_minus_train_only_duration_ols_prediction"
    )
    config["final_prediction_definition"] = (
        "duration_ols_prediction_plus_visual_residual_prediction"
    )

    train_metrics = compute_metrics(scores, duration_predictions)
    config["duration_baseline_train_metrics"] = {
        key: float(value) for key, value in train_metrics.items()
    }
    print(
        "[DURATION BASELINE: TRAIN ONLY] "
        f"GRS = {intercept:.6f} + ({slope:.6f} * seconds) | "
        f"TRAIN CCC={train_metrics['ccc']:.4f}, "
        f"MAE={train_metrics['mae']:.4f} | residual mean={residual_mean:.6f}, "
        f"std={residual_std:.6f}"
    )
    return config["duration_baseline_train_metrics"]


def train_one_video(
    model: X3DStage4MultiRefRegressor,
    clips: torch.Tensor,
    target: torch.Tensor,
    reference_bank: dict,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    config: dict,
    duration_norm: Optional[torch.Tensor] = None,
    error_target: Optional[torch.Tensor] = None,
    scaler=None,
) -> Tuple[
    float,
    float,
    List[float],
    List[float],
    Dict[str, float],
]:
    """Single-pass target training with AMP over backbone and active head."""
    micro_batch = max(1, int(config.get("micro_batch_size_grad", 16)))
    amp_enabled = bool(config.get("amp", True))
    amp_dtype = str(config.get("amp_dtype", "bfloat16"))
    grad_clip = float(config.get("grad_clip", 1.0))

    _watchdog_touch(force=True)
    optimizer.zero_grad(set_to_none=True)
    target = target.to(device, non_blocking=True)
    if error_target is not None:
        error_target = error_target.to(device, non_blocking=True)
    if duration_norm is not None:
        duration_norm = duration_norm.to(device, non_blocking=True)

    target_feature_parts: List[torch.Tensor] = []
    for start in range(0, clips.shape[0], micro_batch):
        _watchdog_touch()
        x = prepare_clips(
            clips[start : start + micro_batch],
            device=device,
            config=config,
            training=True,
        )
        with _amp_context(device, amp_enabled, amp_dtype):
            features_part = model.backbone(x)
        # Retain each microbatch graph until the video-level loss is formed.
        target_feature_parts.append(features_part.float())
        _watchdog_touch()

    if not target_feature_parts:
        raise RuntimeError("No target clip features were generated.")
    target_features = torch.cat(target_feature_parts, dim=0)

    # The active projection, attention, pooling, fusion, and score heads all run
    # under the same autocast policy as the X3D backbone.
    with _amp_context(device, amp_enabled, amp_dtype):
        details = model.head(
            target_features,
            reference_bank["features"],
            reference_bank["scores_norm"],
            target_duration_norm=duration_norm,
            reference_durations_norm=reference_bank.get("durations_norm"),
            reference_error_targets=reference_bank.get("error_targets"),
            return_details=True,
        )
        prediction = details["prediction"]
        loss = _total_regression_loss(
            details,
            target,
            error_target,
            loss_fn,
            config,
        )

    if not torch.isfinite(loss):
        raise FloatingPointError(
            "Non-finite training loss: "
            f"{float(loss.detach().cpu())}"
        )

    scaler_enabled = bool(
        scaler is not None
        and hasattr(scaler, "is_enabled")
        and scaler.is_enabled()
    )

    if scaler_enabled:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
    else:
        loss.backward()

    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            grad_clip,
        )

    if scaler_enabled:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()

    _watchdog_touch(force=True)

    return (
        float(loss.detach().cpu()),
        float(prediction.detach().cpu().item()),
        details["per_reference_predictions"].detach().cpu().tolist(),
        details["reference_weights"].detach().cpu().tolist(),
        _extract_branch_details(details),
    )


@torch.inference_mode()
def predict_one_video(
    model: X3DStage4MultiRefRegressor,
    clips: torch.Tensor,
    reference_bank: dict,
    device: torch.device,
    config: dict,
    duration_norm: Optional[torch.Tensor] = None,
) -> Tuple[float, List[float], List[float], Dict[str, float]]:
    micro = max(1, int(config.get("micro_batch_size_nograd", 32)))
    amp_enabled = bool(config.get("amp", True))
    amp_dtype = str(config.get("amp_dtype", "bfloat16"))
    if duration_norm is not None:
        duration_norm = duration_norm.to(device, non_blocking=True)

    target_features = _backbone_features_no_grad(
        model=model,
        clips=clips,
        micro_batch=micro,
        device=device,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
        config=config,
        training=False,
    )

    with _amp_context(device, amp_enabled, amp_dtype):
        details = model.head(
            target_features,
            reference_bank["features"],
            reference_bank["scores_norm"],
            target_duration_norm=duration_norm,
            reference_durations_norm=reference_bank.get("durations_norm"),
            reference_error_targets=reference_bank.get("error_targets"),
            return_details=True,
        )

    _watchdog_touch(force=True)

    return (
        float(details["prediction"].detach().cpu().item()),
        details["per_reference_predictions"].detach().cpu().tolist(),
        details["reference_weights"].detach().cpu().tolist(),
        _extract_branch_details(details),
    )


def _compute_residual_experiment_metrics(table: pd.DataFrame) -> Dict[str, float]:
    """Compare reconstructed GRS directly with its duration-only baseline."""
    metrics = compute_metrics(table["target"], table["prediction"])
    duration_metrics = compute_metrics(
        table["target"], table["duration_only_prediction"]
    )
    residual_metrics = compute_metrics(
        table["target_visual_residual"], table["predicted_visual_residual"]
    )
    metrics.update(
        {f"duration_only_{key}": value for key, value in duration_metrics.items()}
    )
    metrics.update(
        {f"residual_{key}": value for key, value in residual_metrics.items()}
    )
    metrics["ccc_gain_over_duration"] = (
        float(metrics["ccc"]) - float(duration_metrics["ccc"])
    )
    metrics["mae_improvement_over_duration"] = (
        float(duration_metrics["mae"]) - float(metrics["mae"])
    )
    return metrics


def _run_loader(
    model: X3DStage4MultiRefRegressor,
    loader: DataLoader,
    reference_bank: dict,
    device: torch.device,
    config: dict,
    score_mean: float,
    score_std: float,
    optimizer: Optional[torch.optim.Optimizer] = None,
    loss_fn: Optional[nn.Module] = None,
    progress_desc: Optional[str] = None,
    scaler=None,
) -> Tuple[float, Dict[str, float], pd.DataFrame]:
    training = optimizer is not None
    if training:
        model.train()
        if bool(config.get("freeze_batchnorm_stats", True)):
            freeze_batchnorm_stats(model)
    else:
        model.eval()

    rows: List[dict] = []
    losses: List[float] = []
    iterator = loader
    if progress_desc:
        iterator = tqdm(
            loader,
            total=len(loader),
            desc=progress_desc,
            dynamic_ncols=True,
            leave=True,
        )

    _watchdog_touch(force=True)
    for batch in iterator:
        _watchdog_touch(force=True)
        clips = batch["clips"]
        target = batch["target"]
        error_target = batch.get("error_target")
        duration_norm = batch.get("duration_norm")
        if training:
            if loss_fn is None:
                raise ValueError("loss_fn is required during training.")
            loss, pred_norm, per_ref_norm, ref_weights, branch_details = train_one_video(
                model,
                clips,
                target,
                reference_bank,
                optimizer,
                loss_fn,
                device,
                config,
                duration_norm=duration_norm,
                error_target=error_target,
                scaler=scaler,
            )
        else:
            pred_norm, per_ref_norm, ref_weights, branch_details = predict_one_video(
                model,
                clips,
                reference_bank,
                device,
                config,
                duration_norm=duration_norm,
            )
            if loss_fn is not None:
                target_device = target.to(device, non_blocking=True)
                pred_device = torch.tensor(
                    [pred_norm], dtype=torch.float32, device=device
                )
                objective_mode = str(
                    config.get("objective_mode", "joint")
                ).strip().lower()
                eval_loss = pred_device.sum() * 0.0
                if objective_mode != "error_only":
                    eval_loss = eval_loss + float(
                        config.get("regression_loss_weight", 1.0)
                    ) * loss_fn(pred_device, target_device)
                if objective_mode != "regression_only":
                    if error_target is None:
                        raise ValueError("Error target is missing during evaluation.")
                    error_logit = torch.tensor(
                        [branch_details["error_logit"]],
                        dtype=torch.float32,
                        device=device,
                    )
                    error_target_device = error_target.to(
                        device=device, dtype=torch.float32, non_blocking=True
                    )
                    pos_weight = torch.tensor(
                        [float(config.get("error_pos_weight", 1.0))],
                        dtype=torch.float32,
                        device=device,
                    )
                    eval_loss = eval_loss + float(
                        config.get("error_loss_weight", 0.25)
                    ) * F.binary_cross_entropy_with_logits(
                        error_logit,
                        error_target_device,
                        pos_weight=pos_weight,
                    )
                loss = float(eval_loss.detach().cpu())
            else:
                loss = float("nan")

        predicted_residual = pred_norm * score_std + score_mean
        per_ref_residuals = [
            value * score_std + score_mean for value in per_ref_norm
        ]
        duration_prediction = float(
            batch["duration_baseline_prediction"].item()
        )
        pred_raw = duration_prediction + predicted_residual
        per_ref_final_predictions = [
            duration_prediction + value for value in per_ref_residuals
        ]
        raw_target = float(batch["actual_score"].item())
        residual_target = float(batch["raw_target"].item())
        row = {
            "recording_id": batch["recording_id"],
            "split": batch["split"],
            "target": raw_target,
            "prediction": pred_raw,
            "duration_only_prediction": duration_prediction,
            "target_visual_residual": residual_target,
            "predicted_visual_residual": predicted_residual,
            "normalized_residual_target": float(target.reshape(-1)[0].item()),
            "normalized_residual_prediction": pred_norm,
            "num_clips": int(batch["num_clips"]),
            "total_sequential_clips": int(
                batch.get("total_sequential_clips", batch["num_clips"])
            ),
            "first_clip_index": int(batch.get("first_clip_index", 0)),
            "last_clip_index": int(
                batch.get("last_clip_index", int(batch["num_clips"]) - 1)
            ),
            "sampling_policy": str(batch.get("sampling_policy", "unknown")),
            "below_train_fixed_k": bool(
                batch.get("below_train_fixed_k", False)
            ),
            "short_video_exception": bool(
                batch.get("short_video_exception", False)
            ),
            "duration_seconds": float(
                batch.get(
                    "duration_seconds",
                    torch.tensor([float("nan")]),
                ).reshape(-1)[0].item()
            ),
            "duration_norm": (
                float(duration_norm.reshape(-1)[0].item())
                if duration_norm is not None
                else float("nan")
            ),
        }
        absolute_norm = float(branch_details.get("absolute_prediction_norm", float("nan")))
        exemplar_norm = float(branch_details.get("exemplar_prediction_norm", float("nan")))
        row["normalized_absolute_residual_prediction"] = absolute_norm
        row["normalized_exemplar_residual_prediction"] = exemplar_norm
        absolute_residual = (
            absolute_norm * score_std + score_mean
            if np.isfinite(absolute_norm)
            else float("nan")
        )
        exemplar_residual = (
            exemplar_norm * score_std + score_mean
            if np.isfinite(exemplar_norm)
            else float("nan")
        )
        row["absolute_residual_prediction"] = absolute_residual
        row["exemplar_residual_prediction"] = exemplar_residual
        row["absolute_final_prediction"] = (
            duration_prediction + absolute_residual
            if np.isfinite(absolute_residual)
            else float("nan")
        )
        row["exemplar_final_prediction"] = (
            duration_prediction + exemplar_residual
            if np.isfinite(exemplar_residual)
            else float("nan")
        )
        row["fusion_weight_absolute"] = float(
            branch_details.get("fusion_weight_absolute", float("nan"))
        )
        row["fusion_weight_exemplar"] = float(
            branch_details.get("fusion_weight_exemplar", float("nan"))
        )
        for index, (
            reference_id,
            reference_residual,
            reference_actual_score,
            reference_duration_prediction,
            pair_residual_prediction,
            pair_final_prediction,
            weight,
        ) in enumerate(
            zip(
                reference_bank["ids"],
                reference_bank["scores_raw"],
                reference_bank["actual_scores"],
                reference_bank["duration_predictions"],
                per_ref_residuals,
                per_ref_final_predictions,
                ref_weights,
            ),
            1,
        ):
            row[f"reference_{index}_id"] = reference_id
            row[f"reference_{index}_actual_score"] = float(
                reference_actual_score
            )
            row[f"reference_{index}_duration_prediction"] = float(
                reference_duration_prediction
            )
            row[f"reference_{index}_visual_residual"] = float(
                reference_residual
            )
            row[f"reference_{index}_pair_residual_prediction"] = float(
                pair_residual_prediction
            )
            row[f"reference_{index}_pair_final_prediction"] = float(
                pair_final_prediction
            )
            row[f"reference_{index}_weight"] = float(weight)
        rows.append(row)
        losses.append(loss)
        _watchdog_touch(force=True)

    if not rows:
        raise RuntimeError("DataLoader produced no samples.")
    table = pd.DataFrame(rows)
    metrics = _compute_residual_experiment_metrics(table)
    return float(np.nanmean(losses)), metrics, table


# -----------------------------------------------------------------------------
# Robust checkpoints and evaluation
# -----------------------------------------------------------------------------


def _checkpoint_payload(
    *,
    epoch: int,
    model: X3DStage4MultiRefRegressor,
    optimizer: torch.optim.Optimizer,
    score_mean: float,
    score_std: float,
    parameters: Dict[str, int],
    config: dict,
    reference_records: Sequence[LasanaRecord],
    best_epoch: int,
    tracked_ccc: Optional[float],
    best_smoothed_ccc: float,
    best_train_ccc: float,
    checks_without_improvement: int,
    raw_val_metrics: Optional[Dict[str, float]],
    training_complete: bool,
    stop_reason: Optional[str],
) -> dict:
    return {
        "epoch": int(epoch),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "score_mean": float(score_mean),
        "score_std": float(score_std),
        "normalization_target": "visual_residual",
        "residual_mean": float(score_mean),
        "residual_std": float(score_std),
        "duration_baseline": {
            "type": config.get("duration_baseline_type"),
            "fit_split": config.get("duration_baseline_fit_split"),
            "intercept": config.get("duration_baseline_intercept"),
            "slope_per_second": config.get(
                "duration_baseline_slope_per_second"
            ),
        },
        "raw_val_metrics": raw_val_metrics,
        "tracked_val_ccc": tracked_ccc,
        "best_smoothed_ccc": float(best_smoothed_ccc),
        "best_train_ccc": float(best_train_ccc),
        "best_epoch": int(best_epoch),
        "checks_without_improvement": int(checks_without_improvement),
        "training_complete": bool(training_complete),
        "stop_reason": stop_reason,
        "config": config,
        "parameters": parameters,
        "reference_ids": [str(r.recording_id) for r in reference_records],
        "reference_scores": [float(r.score) for r in reference_records],
        "rng_state": _capture_rng_state(),
    }


def _reuse_checkpoint_config(config: dict, checkpoint: dict) -> dict:
    if not bool(config.get("reuse_data_config_from_checkpoint", True)):
        return config
    saved = checkpoint.get("config") or {}
    critical = (
        "x3d_variant",
        "sample_fps",
        "frame_grid_fps",
        "frames_per_clip",
        "clip_candidate_stride_frames",
        "frame_cache_size",
        "crop_size",
        "frame_jpeg_quality",
        "train_clips_per_video",
        "train_sample_ratio",
        "max_train_clips",
        "eval_clips_per_video",
        "eval_sample_ratio",
        "max_eval_clips",
        "variable_duration_control",
        "duration_controlled_fixed_k",
        "duration_controlled_k_source",
        "duration_controlled_k_source_value_frames",
        "duration_controlled_k_source_recording_ids",
        "duration_controlled_frames_per_clip",
        "duration_controlled_candidate_stride_frames",
        "augmentation_random_crop",
        "augmentation_backend",
        "augmentation_probability",
        "augmentation_flip_probability",
        "augmentation_rotation_degrees",
        "augmentation_translate_pixels",
        "augmentation_scale_min",
        "augmentation_scale_max",
        "augmentation_brightness_min",
        "augmentation_brightness_max",
        "augmentation_contrast_min",
        "augmentation_contrast_max",
        "augmentation_saturation_min",
        "augmentation_saturation_max",
        "num_references",
        "reference_selection",
        "exclude_references_from_targets",
        "attention_dim",
        "attention_heads",
        "projection_dropout",
        "attention_dropout",
        "use_positional_encoding",
        "pooling_mode",
        "pooling_attention_hidden_dim",
        "pooling_attention_dropout",
        "regression_hidden_dim",
        "regression_dropout",
        "reference_aggregation",
        "reference_gate_hidden_dim",
        "reference_gate_dropout",
        "use_absolute_branch",
        "duration",
        "duration_control",
        "use_duration_control",
        "duration_embedding_dim",
        "duration_mean_train",
        "duration_std_train",
        "duration_baseline_type",
        "duration_baseline_fit_split",
        "duration_baseline_fitted",
        "duration_baseline_intercept",
        "duration_baseline_slope_per_second",
        "residual_mean_train",
        "residual_std_train",
        "residual_target_definition",
        "final_prediction_definition",
        "prediction_mode",
        "absolute_pooling_mode",
        "absolute_pooling_attention_hidden_dim",
        "absolute_pooling_attention_dropout",
        "absolute_hidden_dim",
        "absolute_dropout",
        "fusion_mode",
        "fusion_gate_hidden_dim",
        "fusion_gate_dropout",
        "absolute_aux_loss_weight",
        "exemplar_aux_loss_weight",
        "enable_error_prediction",
        "objective_mode",
        "error_name",
        "error_pooling_mode",
        "error_prediction_mode",
        "error_hidden_dim",
        "error_dropout",
        "error_use_reference_label",
        "error_reference_aggregation",
        "error_reference_gate_hidden_dim",
        "error_reference_gate_dropout",
        "error_fusion_mode",
        "error_fusion_gate_hidden_dim",
        "error_fusion_gate_dropout",
        "error_loss_weight",
        "error_pos_weight",
        "absolute_error_aux_loss_weight",
        "exemplar_error_aux_loss_weight",
        "error_consistency_loss_weight",
        "error_threshold",
        "selection_metric",
        "ccc_smoothing_factor",
        "selection_min_delta",
        "require_train_improvement",
        "train_tolerance",
    )
    changed: List[str] = []
    for key in critical:
        if key in saved and config.get(key) != saved[key]:
            config[key] = saved[key]
            changed.append(key)
    if changed:
        print(
            "[CHECKPOINT CONFIG] Reusing checkpoint-compatible settings for: "
            + ", ".join(changed)
        )
    return config


def _format_metrics(prefix: str, loss: float, metrics: Dict[str, float]) -> str:
    return (
        f"{prefix} residual-loss {loss:.4f} | final CCC {metrics['ccc']:.3f} "
        f"(duration {metrics['duration_only_ccc']:.3f}, "
        f"gain {metrics['ccc_gain_over_duration']:+.3f}) | final MAE "
        f"{metrics['mae']:.4f} (duration {metrics['duration_only_mae']:.4f}, "
        f"improvement {metrics['mae_improvement_over_duration']:+.4f})"
    )


def _evaluate_dataset_with_retries(
    *,
    split_name: str,
    dataset: Dataset,
    model: X3DStage4MultiRefRegressor,
    reference_bank: dict,
    device: torch.device,
    config: dict,
    score_mean: float,
    score_std: float,
    loss_fn: nn.Module,
    output_dir: Path,
) -> Tuple[float, Dict[str, float], pd.DataFrame]:
    worker_sequence = _worker_fallback_sequence(config, train=False)
    max_retries = max(
        0,
        int(config.get("max_eval_loader_retries", len(worker_sequence) - 1)),
    )
    last_error: Optional[BaseException] = None

    for attempt, workers in enumerate(worker_sequence):
        if attempt > max_retries:
            break
        loader: Optional[DataLoader] = None
        try:
            print(
                f"[FINAL EVAL] {split_name}: {len(dataset)} videos | "
                f"workers={workers} | attempt={attempt + 1}"
            )
            loader = _make_loader(dataset, False, config, worker_override=workers)
            return _run_loader(
                model,
                loader,
                reference_bank,
                device,
                config,
                score_mean,
                score_std,
                optimizer=None,
                loss_fn=loss_fn,
                progress_desc=f"Final {split_name}",
            )
        except BaseException as exc:
            last_error = exc
            report = _write_crash_report(
                output_dir,
                f"final evaluation split={split_name}, workers={workers}",
                exc,
            )
            if not _is_recoverable_loader_error(exc):
                print(f"[FINAL EVAL ERROR] Non-recoverable error. Report: {report}")
                raise
            print(
                f"[FINAL EVAL RETRY] {type(exc).__name__}: {exc}\n"
                f"Report: {report}\n"
                "Rebuilding the loader with fewer workers."
            )
        finally:
            _shutdown_loader(loader)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if last_error is None:
        raise RuntimeError(f"Final evaluation for {split_name} did not run.")
    raise RuntimeError(
        f"Final evaluation for {split_name} failed after all worker fallbacks."
    ) from last_error


# -----------------------------------------------------------------------------
# Main training entry point
# -----------------------------------------------------------------------------
def _verify_dataset_mechanics(dataset, split_name="Train"):
    print("\n" + "="*50)
    print(f"🔍 DATASET SANITY CHECK: {split_name} 🔍")
    print("="*50)
    
    # Fetch the very first video in the dataset
    sample = dataset[0]
    
    print(f"Recording ID: {sample['recording_id']}")
    
    # 1. Verify Tensor Shapes and Types
    clips = sample["clips"]
    print(f"Clips shape: {tuple(clips.shape)}")
    print(f"Clips dtype: {clips.dtype}")
    
    # 2. Verify Residual Math
    actual_score = sample["actual_score"].item()
    dur_prediction = sample["duration_baseline_prediction"].item()
    raw_target = sample["raw_target"].item() # This should be the residual
    
    expected_residual = actual_score - dur_prediction
    
    print(f"\n--- Residual Math Verification ---")
    print(f"Actual GRS Score:         {actual_score:.6f}")
    print(f"Duration Prediction:    - {dur_prediction:.6f}")
    print(f"----------------------------------------")
    print(f"Calculated Residual:      {expected_residual:.6f}")
    print(f"Dataset raw_target:       {raw_target:.6f}")
    
    if abs(expected_residual - raw_target) < 1e-5:
        print("✅ Residual math matches perfectly.")
    else:
        print("❌ Residual math MISMATCH!")
        
    print(f"\nNormalized Target:        {sample['target'].item():.6f}")
    print(f"Duration Seconds:         {sample['duration_seconds'].item():.2f}")
    print(f"Duration Norm:            {sample['duration_norm'].item():.6f}")
    print(f"Total Candidate Clips:    {sample.get('total_candidate_clips', 'N/A')}")
    print("="*50 + "\n")

def _train_lasana_x3d_multiref_attention_impl(config: dict) -> str:
    config = copy.deepcopy(config)
    _configure_x3d_sampling(config)
    _watchdog_touch(force=True)

    head_aliases = {
        "absolute": "absolute_only",
        "abs_only": "absolute_only",
        "exemplar": "exemplar_only",
        "relative": "exemplar_only",
        "reference": "exemplar_only",
    }
    prediction_mode = str(
        config.get("prediction_mode", "exemplar_only")
    ).strip().lower()
    prediction_mode = head_aliases.get(prediction_mode, prediction_mode)
    if prediction_mode not in {"absolute_only", "exemplar_only"}:
        raise ValueError(
            "This duration-control experiment has no fusion: prediction_mode "
            "must be 'absolute_only' or 'exemplar_only'."
        )
    config["prediction_mode"] = prediction_mode
    config["error_prediction_mode"] = prediction_mode
    config["objective_mode"] = "regression_only"
    config["enable_error_prediction"] = False
    config["selection_metric"] = "ccc"
    config["error_pooling_mode"] = "mean"
    config["error_name"] = "disabled"
    # Choose the checkpoint by the directly observed reconstructed-GRS
    # validation CCC.  Smoothing and a train-improvement gate would make the
    # duration-only comparison harder to interpret.
    config.setdefault("ccc_smoothing_factor", 0.0)
    config.setdefault("selection_min_delta", 0.0)
    config.setdefault("require_train_improvement", False)
    config["consistency_loss_weight"] = 0.0
    config["error_consistency_loss_weight"] = 0.0
    config["absolute_aux_loss_weight"] = 0.0
    config["exemplar_aux_loss_weight"] = 0.0
    config["absolute_error_aux_loss_weight"] = 0.0
    config["exemplar_error_aux_loss_weight"] = 0.0
    # Duration control is exclusively the fixed observation budget; the raw
    # duration scalar must not provide a second route into either score head.
    config["duration_control"] = False
    config["duration"] = False
    config["use_duration_control"] = False
    config["contiguous_duration_control"] = False
    config["variable_duration_control"] = True

    root = str(config["lasana_root"])
    task = canonical_lasana_task(config["task_name"])
    camera = str(config.get("camera", "left")).lower()
    seed = int(config.get("seed", 2))
    set_reproducible_seed(
        seed, deterministic=bool(config.get("deterministic", False))
    )
    cv2.setNumThreads(0)

    device = torch.device(
        config.get("device")
        or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if device.type != "cuda":
        raise RuntimeError("Stage-4 X3D attention training requires a CUDA GPU.")

    records = discover_lasana_records(
        root,
        task,
        camera=camera,
        annotation_dir=config.get("annotation_dir"),
        require_all_videos=bool(config.get("require_all_videos", True)),
    )
    train_records_all = [r for r in records if r.split == "train"]
    val_records = [r for r in records if r.split == "val"]
    test_records = [r for r in records if r.split == "test"]
    if not train_records_all or not val_records or not test_records:
        raise RuntimeError("Official LASANA train/val/test split is incomplete.")

    objective_mode = "regression_only"
    selection_metric = "ccc"
    error_name = "disabled"
    configured_error_pooling = "mean"
    actual_score_mean_train = float(
        np.mean([r.score for r in train_records_all])
    )
    actual_score_std_train = max(
        float(np.std([r.score for r in train_records_all], ddof=0)), 1e-8
    )

    num_references = max(1, int(config.get("num_references", 3)))
    attention_dim = int(config.get("attention_dim", 128))
    attention_heads = int(config.get("attention_heads", 4))
    aggregation = str(config.get("reference_aggregation", "gated")).lower()
    prediction_mode = str(config.get("prediction_mode", "exemplar_only")).lower()
    duration_route = "baseline_plus_visual_residual"
    x3d_variant = str(config["x3d_variant"])
    frames_per_clip = int(config["frames_per_clip"])
    sample_fps = float(config["sample_fps"])
    fps_tag = f"{sample_fps:g}".replace(".", "p")
    requested_k = int(config.get("duration_controlled_fixed_k", 0) or 0)
    k_tag = f"K{requested_k}" if requested_k > 0 else "KMED"
    task_tag = {
        "PegTransfer": "PEG",
        "CircleCutting": "CUT",
        "BalloonResection": "BAL",
        "SutureAndKnot": "SUT",
    }.get(task, task[:3].upper())
    head_tag = "EX" if prediction_mode == "exemplar_only" else "ABS"
    backbone_tag = "XS" if x3d_variant == "x3d_xs" else "M"
    default_method_name = (
        f"VRES_{task_tag}_{head_tag}_{backbone_tag}_{k_tag}_"
        f"F{frames_per_clip}_{fps_tag}FPS_S{seed}"
    )
    method_name = str(
        config.get("method_name", default_method_name)
    ).strip()
    if not method_name or any(
        not (character.isalnum() or character in {"_", "-", "."})
        for character in method_name
    ):
        raise ValueError(
            "method_name may contain only letters, numbers, '_', '-', and '.'."
        )
    config["resolved_method_name"] = method_name
    output_root = Path(
        config.get("output_root")
        or (Path(root) / "Results_Duration_Visual_Residual")
    )
    output_dir = output_root / method_name
    output_dir.mkdir(parents=True, exist_ok=True)

    history_path = output_dir / "training_history.csv"
    checkpoint_path = output_dir / "best_model.pth"
    last_checkpoint_path = output_dir / "last_checkpoint.pth"

    run_mode = str(config.get("run_mode", "auto")).strip().lower()
    if bool(config.get("evaluation_only", False)):
        run_mode = "evaluate"
    if run_mode not in {"auto", "evaluate", "restart"}:
        raise ValueError("run_mode must be 'auto', 'evaluate', or 'restart'.")

    metadata_checkpoint: Optional[dict] = None
    if run_mode != "restart":
        metadata_path: Optional[Path] = None
        if (
            bool(config.get("resume_from_last_checkpoint", True))
            and last_checkpoint_path.exists()
        ):
            metadata_path = last_checkpoint_path
        elif checkpoint_path.exists():
            metadata_path = checkpoint_path
        if metadata_path is not None:
            metadata_checkpoint = _load_training_checkpoint(
                metadata_path, torch.device("cpu")
            )
            config = _reuse_checkpoint_config(config, metadata_checkpoint)
            _configure_x3d_sampling(config)

    residual_invariants = {
        "objective_mode": "regression_only",
        "enable_error_prediction": False,
        "selection_metric": "ccc",
        "duration_control": False,
        "duration": False,
        "use_duration_control": False,
    }
    incompatible = {
        key: config.get(key)
        for key, expected in residual_invariants.items()
        if config.get(key) != expected
    }
    if incompatible:
        raise RuntimeError(
            "The selected checkpoint is not a duration-plus-visual-residual "
            f"checkpoint; incompatible settings: {incompatible}. Use a new "
            "output directory with run_mode='restart'."
        )

    saved_reference_ids = None
    if metadata_checkpoint is not None:
        saved_reference_ids = metadata_checkpoint.get("reference_ids")
    reference_records = choose_train_reference_bank(
        train_records_all,
        num_references=max(1, int(config.get("num_references", num_references))),
        strategy=str(config.get("reference_selection", "top")),
        explicit_ids=saved_reference_ids,
    )
    reference_ids = {str(record.recording_id) for record in reference_records}
    if bool(config.get("exclude_references_from_targets", True)):
        train_records = [
            record
            for record in train_records_all
            if str(record.recording_id) not in reference_ids
        ]
    else:
        train_records = list(train_records_all)
    if not train_records:
        raise RuntimeError("Reference selection left no target training records.")

    print(f"\n--- LASANA {task} ({camera} camera) ---")
    print(
        f"Records: {len(records)} | target-train={len(train_records)} | "
        f"references={len(reference_records)} | val={len(val_records)} | "
        f"test={len(test_records)}"
    )
    print("=" * 100)
    print(method_name)
    print("=" * 100)
    print(
        f"Architecture: {config['x3d_variant']} | frozen stem/stages 1-3; "
        "trainable Stage 4 + original "
        "X3D head -> native 2048-D clip representation "
        f"-> 2048->{int(config.get('attention_dim', 128))} projection "
        f"-> {prediction_mode} prediction; no absolute/exemplar fusion and no TCN"
    )
    print(
        "Augmentation: "
        f"{config['augmentation_backend'].upper()} backend | "
        "training probability="
        f"{float(config.get('augmentation_probability', 0.9)):.2f}"
    )
    print(
        "Target: visual residual after a frozen TRAIN-only duration OLS "
        "baseline; duration is not input to X3D; error prediction is disabled."
    )
    print(
        f"Device: {device} | actual TRAIN GRS mean="
        f"{actual_score_mean_train:.4f}, std={actual_score_std_train:.4f}"
    )

    _watchdog_touch(force=True)
    frame_dirs = _cache_lasana_frame_grids_with_heartbeat(records, config)
    _watchdog_touch(force=True)
    _configure_variable_duration_control(
        train_records_all,
        val_records,
        test_records,
        frame_dirs,
        config,
    )
    print(
        f"Sampling: cached grid={config['sample_fps']:g} Hz | "
        f"frames/clip={config['frames_per_clip']} | "
        f"fixed K={config['duration_controlled_fixed_k']} | "
        "all splits/references=full-span stratified clips"
    )

    # Normalize duration using official TRAIN recordings only.
    train_duration_values = _duration_seconds_from_frame_dirs(
        train_records_all, frame_dirs, config
    )
    config["duration_mean_train"] = float(np.mean(train_duration_values))
    config["duration_std_train"] = max(
        float(np.std(train_duration_values, ddof=0)),
        1e-8,
    )
    _fit_train_only_duration_baseline(
        train_records_all,
        frame_dirs,
        config,
    )
    # Existing training/evaluation helpers operate in normalized target space.
    # For this experiment that target space is the TRAIN visual residual.
    score_mean = float(config["residual_mean_train"])
    score_std = float(config["residual_std_train"])
    print(
        f"Residual normalization (TRAIN only): mean={score_mean:.6f}, "
        f"std={score_std:.6f}"
    )
    dataset_cls = LasanaX3DVideoDatasetWithDuration

    train_dataset = dataset_cls(
        train_records,
        frame_dirs,
        score_mean,
        score_std,
        train=True,
        config=config,
        sampling_policy="random_stratified",
        schedule_namespace="train-target",
    )
    train_eval_dataset = dataset_cls(
        train_records,
        frame_dirs,
        score_mean,
        score_std,
        train=False,
        config=config,
        sampling_policy="deterministic_stratified",
        schedule_namespace="final-train",
    )
    val_dataset = dataset_cls(
        val_records,
        frame_dirs,
        score_mean,
        score_std,
        train=False,
        config=config,
        sampling_policy="deterministic_stratified",
        schedule_namespace="validation",
    )
    val_full_dataset = dataset_cls(
        val_records,
        frame_dirs,
        score_mean,
        score_std,
        train=False,
        config=config,
        sampling_policy="deterministic_stratified",
        schedule_namespace="final-validation",
    )
    test_full_dataset = dataset_cls(
        test_records,
        frame_dirs,
        score_mean,
        score_std,
        train=False,
        config=config,
        sampling_policy="deterministic_stratified",
        schedule_namespace="final-test",
    )
    reference_train_dataset = dataset_cls(
        reference_records,
        frame_dirs,
        score_mean,
        score_std,
        train=True,  # Paper 2.7.1: training references are augmented.
        config=config,
        sampling_policy="deterministic_stratified",
        schedule_namespace="train-references",
    )
    reference_eval_dataset = dataset_cls(
        reference_records,
        frame_dirs,
        score_mean,
        score_std,
        train=False,
        config=config,
        sampling_policy="deterministic_stratified",
        schedule_namespace="eval-references",
    )

    _verify_dataset_mechanics(train_dataset, split_name="Train")

    model = X3DStage4MultiRefRegressor(config).to(device)
    parameters = count_parameters(model)
    print(
        f"Model parameters: total={parameters['total']:,} | "
        f"trainable={parameters['trainable']:,}"
    )

    task_lr = TASK_DEFAULT_LR[task]
    backbone_lr = float(config.get("backbone_learning_rate", task_lr))
    attention_lr = float(config.get("attention_learning_rate", 1e-4))
    trainable_backbone_parameters = [
        parameter
        for parameter in model.backbone.parameters()
        if parameter.requires_grad
    ]
    if not trainable_backbone_parameters:
        raise RuntimeError("No trainable Stage-4/X3D-head parameters were found.")
    optimizer = torch.optim.Adam(
        [
            {"params": trainable_backbone_parameters, "lr": backbone_lr},
            {"params": model.head.parameters(), "lr": attention_lr},
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=float(config.get("weight_decay", 0.0)),
    )
    loss_fn = nn.HuberLoss(
        delta=float(config.get("huber_delta", 0.5)), reduction="mean"
    )
    scaler = _make_grad_scaler(
        device=device,
        amp_enabled=bool(config.get("amp", True)),
        amp_dtype=str(config.get("amp_dtype", "bfloat16")),
    )

    max_epochs = int(config.get("max_epochs", 200))
    eval_every = max(1, int(config.get("eval_every", 1)))
    patience = int(config.get("patience", 30))
    smoothing = float(
        config.get("ccc_smoothing_factor", 0.5)
        if selection_metric == "ccc"
        else config.get("error_selection_smoothing", 0.0)
    )
    min_delta = float(
        config.get("selection_min_delta", 0.0)
        if selection_metric == "ccc"
        else config.get("error_selection_min_delta", 0.0)
    )
    require_train_improvement = bool(
        config.get("require_train_improvement", selection_metric == "ccc")
    )
    train_tolerance = max(
        0.0,
        float(
            config.get(
                "train_tolerance",
                config.get("train_improvement_tol", 0.005),
            )
        ),
    )
    config["train_tolerance"] = train_tolerance
    print_every = max(1, int(config.get("print_every", 1)))

    history_df = _load_history(history_path)
    history: List[dict] = history_df.to_dict(orient="records")
    best_smoothed_ccc = -float("inf")
    best_train_ccc = -float("inf")
    tracked_ccc: Optional[float] = None
    best_epoch = 0
    checks_without_improvement = 0
    start_epoch = 1
    training_complete = False
    stop_reason: Optional[str] = None

    if run_mode == "evaluate":
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"run_mode='evaluate' requires: {checkpoint_path}"
            )
        checkpoint = _load_training_checkpoint(checkpoint_path, device)
        _restore_model_optimizer(checkpoint, model, optimizer, False, False)
        best_epoch = int(checkpoint.get("epoch", 0))
        tracked_ccc = checkpoint.get("tracked_val_ccc")
        best_smoothed_ccc = float(
            checkpoint.get("best_smoothed_ccc", tracked_ccc or -float("inf"))
        )
        best_train_ccc = float(
            checkpoint.get("best_train_ccc", -float("inf"))
        )
        training_complete = True
        stop_reason = "evaluation_only"
        print(f"[EVALUATION ONLY] Loaded best checkpoint from epoch {best_epoch}.")

    elif (
        run_mode == "auto"
        and bool(config.get("resume_from_last_checkpoint", True))
        and last_checkpoint_path.exists()
    ):
        checkpoint = _load_training_checkpoint(last_checkpoint_path, device)
        _restore_model_optimizer(
            checkpoint,
            model,
            optimizer,
            load_optimizer=True,
            restore_rng=bool(config.get("restore_rng_on_resume", True)),
        )
        completed_epoch = int(checkpoint.get("epoch", 0))
        start_epoch = completed_epoch + 1
        best_epoch = int(checkpoint.get("best_epoch", checkpoint.get("epoch", 0)))
        tracked_ccc = checkpoint.get("tracked_val_ccc")
        if tracked_ccc is not None:
            tracked_ccc = float(tracked_ccc)
        best_smoothed_ccc = float(
            checkpoint.get("best_smoothed_ccc", tracked_ccc or -float("inf"))
        )
        best_train_ccc = float(
            checkpoint.get("best_train_ccc", -float("inf"))
        )
        checks_without_improvement = int(
            checkpoint.get("checks_without_improvement", 0)
        )
        training_complete = bool(checkpoint.get("training_complete", False))
        stop_reason = checkpoint.get("stop_reason")
        if not history_df.empty and "epoch" in history_df.columns:
            history_df = history_df[history_df["epoch"] <= completed_epoch]
            history = history_df.to_dict(orient="records")
        print(
            f"[RESUME LAST] Loaded epoch {completed_epoch}; next={start_epoch}; "
            f"best={best_epoch}; complete={training_complete}."
        )

    elif run_mode == "auto" and checkpoint_path.exists():
        checkpoint = _load_training_checkpoint(checkpoint_path, device)
        checkpoint_best_epoch = int(checkpoint.get("epoch", 0))
        inferred_complete = bool(
            config.get("infer_early_stop_from_history", True)
        ) and _history_indicates_early_stop(
            history_df, checkpoint_best_epoch, patience
        )
        if inferred_complete:
            _restore_model_optimizer(checkpoint, model, optimizer, False, False)
            best_epoch = checkpoint_best_epoch
            tracked_ccc = checkpoint.get("tracked_val_ccc")
            best_smoothed_ccc = float(
                checkpoint.get(
                    "best_smoothed_ccc", tracked_ccc or -float("inf")
                )
            )
            best_train_ccc = float(
                checkpoint.get("best_train_ccc", -float("inf"))
            )
            checks_without_improvement = patience
            training_complete = True
            stop_reason = "early_stop_inferred_from_history"
            print(
                f"[RECOVERY] History has at least {patience} checks after "
                f"best epoch {best_epoch}; skipping directly to final evaluation."
            )
        elif bool(config.get("start_from_best_model", False)):
            _restore_model_optimizer(
                checkpoint,
                model,
                optimizer,
                load_optimizer=bool(config.get("load_optimizer_from_best", True)),
                restore_rng=False,
            )
            best_epoch = checkpoint_best_epoch
            start_epoch = best_epoch + 1
            tracked_ccc = checkpoint.get("tracked_val_ccc")
            if tracked_ccc is not None:
                tracked_ccc = float(tracked_ccc)
            best_smoothed_ccc = float(
                checkpoint.get(
                    "best_smoothed_ccc", tracked_ccc or -float("inf")
                )
            )
            best_train_ccc = float(
                checkpoint.get("best_train_ccc", -float("inf"))
            )
            checks_without_improvement = 0
            if not history_df.empty and "epoch" in history_df.columns:
                history_df = history_df[history_df["epoch"] <= best_epoch]
                history = history_df.to_dict(orient="records")
            print(
                f"[START FROM BEST] Loaded epoch {best_epoch}; "
                f"continuing at epoch {start_epoch}."
            )
    
    if not training_complete:
        initial_payload = _checkpoint_payload(
            epoch=start_epoch - 1,
            model=model,
            optimizer=optimizer,
            score_mean=score_mean,
            score_std=score_std,
            parameters=parameters,
            config=config,
            reference_records=reference_records,
            best_epoch=best_epoch,
            tracked_ccc=tracked_ccc,
            best_smoothed_ccc=best_smoothed_ccc,
            best_train_ccc=best_train_ccc,
            checks_without_improvement=checks_without_improvement,
            raw_val_metrics=None,
            training_complete=False,
            stop_reason=None,
        )
        if not last_checkpoint_path.exists() or run_mode == "restart":
            _atomic_torch_save(initial_payload, last_checkpoint_path)

        train_worker_sequence = _worker_fallback_sequence(config, train=True)
        eval_worker_sequence = _worker_fallback_sequence(config, train=False)
        active_train_worker_index = 0
        active_eval_worker_index = 0
        max_epoch_retries = max(0, int(config.get("max_epoch_loader_retries", 3)))

        train_loader: Optional[DataLoader] = _make_loader(
            train_dataset,
            True,
            config,
            worker_override=train_worker_sequence[active_train_worker_index],
        )
        val_loader: Optional[DataLoader] = _make_loader(
            val_dataset,
            False,
            config,
            worker_override=eval_worker_sequence[active_eval_worker_index],
        )
        training_start = time.perf_counter()

        try:
            for epoch in range(start_epoch, max_epochs + 1):
                _watchdog_touch(force=True)
                # Epoch is zero-based for reproducible random selection inside
                # each temporal stratum. The shared tensor propagates to
                # persistent DataLoader workers.
                train_dataset.set_epoch(epoch - 1)
                attempt = 0
                while True:
                    epoch_start = time.perf_counter()
                    try:
                        if train_loader is None or val_loader is None:
                            raise RuntimeError("Training/validation loader is unavailable.")

                        # Reference features are refreshed from the current
                        # shared Stage-4 backbone once per epoch. References use
                        # the same deterministic full-span K-clip policy as eval.
                        train_reference_bank = build_reference_feature_bank(
                            model,
                            reference_train_dataset,
                            device,
                            config,
                            description=f"Epoch {epoch} train references",
                        )
                        train_loss, train_metrics, _ = _run_loader(
                            model,
                            train_loader,
                            train_reference_bank,
                            device,
                            config,
                            score_mean,
                            score_std,
                            optimizer=optimizer,
                            loss_fn=loss_fn,
                            scaler=scaler,
                        )
                        del train_reference_bank
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                        val_loss = float("nan")
                        val_metrics = {
                            "mae": float("nan"),
                            "spearman": float("nan"),
                            "pearson": float("nan"),
                            "ccc": float("nan"),
                            "error_accuracy": float("nan"),
                            "error_balanced_accuracy": float("nan"),
                            "error_sensitivity": float("nan"),
                            "error_specificity": float("nan"),
                        }
                        improved = False

                        if epoch % eval_every == 0 or epoch == max_epochs:
                            # Kept for dataset/checkpoint interface symmetry;
                            # deterministic validation ignores the epoch value.
                            val_dataset.set_epoch((epoch - 1) // eval_every)
                            eval_reference_bank = build_reference_feature_bank(
                                model,
                                reference_eval_dataset,
                                device,
                                config,
                                description=f"Epoch {epoch} eval references",
                            )
                            val_loss, val_metrics, _ = _run_loader(
                                model,
                                val_loader,
                                eval_reference_bank,
                                device,
                                config,
                                score_mean,
                                score_std,
                                optimizer=None,
                                loss_fn=loss_fn,
                            )
                            del eval_reference_bank
                            current_ccc = float(val_metrics[selection_metric])
                            if np.isfinite(current_ccc):
                                tracked_ccc = (
                                    current_ccc
                                    if tracked_ccc is None
                                    else smoothing * tracked_ccc
                                    + (1.0 - smoothing) * current_ccc
                                )
                                current_train_ccc = float(
                                    train_metrics[selection_metric]
                                )
                                validation_improved = (
                                    tracked_ccc
                                    > best_smoothed_ccc + min_delta
                                )
                                training_improved = (
                                    np.isfinite(current_train_ccc)
                                    and current_train_ccc
                                    > best_train_ccc + train_tolerance
                                )
                                if validation_improved and (
                                    training_improved or not require_train_improvement
                                ):
                                    best_smoothed_ccc = tracked_ccc
                                    best_train_ccc = current_train_ccc
                                    best_epoch = epoch
                                    checks_without_improvement = 0
                                    improved = True
                                else:
                                    checks_without_improvement += 1
                        break

                    except BaseException as exc:
                        report = _write_crash_report(
                            output_dir,
                            f"training epoch={epoch}, attempt={attempt + 1}, "
                            f"train_workers={train_worker_sequence[active_train_worker_index]}, "
                            f"eval_workers={eval_worker_sequence[active_eval_worker_index]}",
                            exc,
                        )
                        recoverable = _is_recoverable_loader_error(exc)
                        if not recoverable or attempt >= max_epoch_retries:
                            print(
                                "[TRAINING ERROR] Automatic recovery failed. "
                                f"Last completed epoch is in {last_checkpoint_path}. "
                                f"Report: {report}"
                            )
                            raise

                        print(
                            f"[EPOCH RETRY] Epoch {epoch} interrupted by "
                            f"{type(exc).__name__}: {exc}\nReport: {report}"
                        )
                        _shutdown_loader(train_loader)
                        _shutdown_loader(val_loader)
                        train_loader = None
                        val_loader = None
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                        rollback = _load_training_checkpoint(
                            last_checkpoint_path, device
                        )
                        _restore_model_optimizer(
                            rollback,
                            model,
                            optimizer,
                            load_optimizer=True,
                            restore_rng=bool(
                                config.get("restore_rng_on_retry", True)
                            ),
                        )
                        best_epoch = int(rollback.get("best_epoch", 0))
                        tracked_ccc = rollback.get("tracked_val_ccc")
                        if tracked_ccc is not None:
                            tracked_ccc = float(tracked_ccc)
                        best_smoothed_ccc = float(
                            rollback.get(
                                "best_smoothed_ccc",
                                tracked_ccc or -float("inf"),
                            )
                        )
                        best_train_ccc = float(
                            rollback.get("best_train_ccc", -float("inf"))
                        )
                        checks_without_improvement = int(
                            rollback.get("checks_without_improvement", 0)
                        )

                        if active_train_worker_index < len(train_worker_sequence) - 1:
                            active_train_worker_index += 1
                        if active_eval_worker_index < len(eval_worker_sequence) - 1:
                            active_eval_worker_index += 1
                        train_workers = train_worker_sequence[
                            active_train_worker_index
                        ]
                        eval_workers = eval_worker_sequence[
                            active_eval_worker_index
                        ]
                        print(
                            f"[EPOCH RETRY] Restored completed epoch "
                            f"{rollback.get('epoch', 0)}; retrying epoch {epoch} "
                            f"with train_workers={train_workers}, "
                            f"eval_workers={eval_workers}."
                        )
                        train_loader = _make_loader(
                            train_dataset,
                            True,
                            config,
                            worker_override=train_workers,
                        )
                        val_loader = _make_loader(
                            val_dataset,
                            False,
                            config,
                            worker_override=eval_workers,
                        )
                        attempt += 1

                epoch_seconds = time.perf_counter() - epoch_start
                elapsed = time.perf_counter() - training_start
                epochs_completed_this_run = max(1, epoch - start_epoch + 1)
                average_epoch_seconds = elapsed / epochs_completed_this_run
                remaining = max(
                    0.0, average_epoch_seconds * (max_epochs - epoch)
                )
                row = {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    **{f"train_{k}": v for k, v in train_metrics.items()},
                    "val_loss": val_loss,
                    **{f"val_{k}": v for k, v in val_metrics.items()},
                    "tracked_val_ccc": tracked_ccc,
                    "selection_metric": selection_metric,
                    "tracked_validation_metric": tracked_ccc,
                    "best_train_ccc": best_train_ccc,
                    "best_epoch": best_epoch,
                    "epoch_seconds": epoch_seconds,
                    "estimated_remaining_hours": remaining / 3600.0,
                    "train_workers": train_worker_sequence[
                        active_train_worker_index
                    ],
                    "val_workers": eval_worker_sequence[
                        active_eval_worker_index
                    ],
                }
                history.append(row)
                pd.DataFrame(history).to_csv(history_path, index=False)

                payload = _checkpoint_payload(
                    epoch=epoch,
                    model=model,
                    optimizer=optimizer,
                    score_mean=score_mean,
                    score_std=score_std,
                    parameters=parameters,
                    config=config,
                    reference_records=reference_records,
                    best_epoch=best_epoch,
                    tracked_ccc=tracked_ccc,
                    best_smoothed_ccc=best_smoothed_ccc,
                    best_train_ccc=best_train_ccc,
                    checks_without_improvement=checks_without_improvement,
                    raw_val_metrics=val_metrics,
                    training_complete=False,
                    stop_reason=None,
                )
                if improved:
                    _atomic_torch_save(payload, checkpoint_path)
                if bool(config.get("save_last_checkpoint", True)):
                    _atomic_torch_save(payload, last_checkpoint_path)
                _watchdog_touch(force=True)

                if epoch == 1 or epoch % print_every == 0 or improved:
                    message = (
                        f"Epoch {epoch:03d} | "
                        f"{_format_metrics('train', train_loss, train_metrics)}"
                    )
                    if np.isfinite(val_loss):
                        message += f" | {_format_metrics('val', val_loss, val_metrics)}"
                        message += (
                            f" | tracked {selection_metric} {tracked_ccc:.3f} "
                            f"| best {best_epoch}"
                        )
                    message += (
                        f" | workers train="
                        f"{train_worker_sequence[active_train_worker_index]}"
                        f"/val={eval_worker_sequence[active_eval_worker_index]}"
                        f" | {epoch_seconds/60.0:.1f} min | "
                        f"ETA {remaining/3600.0:.1f} h"
                    )
                    print(message)

                if patience > 0 and checks_without_improvement >= patience:
                    training_complete = True
                    stop_reason = "early_stop"
                    print(
                        f"[EARLY STOP] No qualifying validation {selection_metric} "
                        f"improvement for {patience} validation checks "
                        f"(require_train_improvement={require_train_improvement}, "
                        f"train_tolerance={train_tolerance:g})."
                    )
                    complete_payload = _checkpoint_payload(
                        epoch=epoch,
                        model=model,
                        optimizer=optimizer,
                        score_mean=score_mean,
                        score_std=score_std,
                        parameters=parameters,
                        config=config,
                        reference_records=reference_records,
                        best_epoch=best_epoch,
                        tracked_ccc=tracked_ccc,
                        best_smoothed_ccc=best_smoothed_ccc,
                        best_train_ccc=best_train_ccc,
                        checks_without_improvement=checks_without_improvement,
                        raw_val_metrics=val_metrics,
                        training_complete=True,
                        stop_reason=stop_reason,
                    )
                    _atomic_torch_save(complete_payload, last_checkpoint_path)
                    break

            if not training_complete:
                training_complete = True
                stop_reason = "max_epochs"
                complete_payload = _checkpoint_payload(
                    epoch=max_epochs,
                    model=model,
                    optimizer=optimizer,
                    score_mean=score_mean,
                    score_std=score_std,
                    parameters=parameters,
                    config=config,
                    reference_records=reference_records,
                    best_epoch=best_epoch,
                    tracked_ccc=tracked_ccc,
                    best_smoothed_ccc=best_smoothed_ccc,
                    best_train_ccc=best_train_ccc,
                    checks_without_improvement=checks_without_improvement,
                    raw_val_metrics=None,
                    training_complete=True,
                    stop_reason=stop_reason,
                )
                _atomic_torch_save(complete_payload, last_checkpoint_path)

        finally:
            _shutdown_loader(train_loader)
            _shutdown_loader(val_loader)
            train_loader = None
            val_loader = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if not checkpoint_path.exists():
        raise RuntimeError("No valid validation checkpoint was saved.")
    best_checkpoint = _load_training_checkpoint(checkpoint_path, device)
    model.load_state_dict(best_checkpoint["model_state"], strict=True)
    model.eval()

    final_reference_bank = build_reference_feature_bank(
        model,
        reference_eval_dataset,
        device,
        config,
        description="Final reference bank",
    )

    evaluation_items: List[Tuple[str, Dataset]] = [
        ("val", val_full_dataset),
        ("test", test_full_dataset),
    ]
    if bool(config.get("evaluate_train_at_end", False)):
        evaluation_items.insert(0, ("train", train_eval_dataset))
    else:
        print(
            "[FINAL EVAL] Training-set evaluation disabled; evaluating only "
            "validation and test."
        )

    final_tables: List[pd.DataFrame] = []
    final_metrics: Dict[str, dict] = {}
    for split_name, dataset in evaluation_items:
        split_loss, split_metrics, table = _evaluate_dataset_with_retries(
            split_name=split_name,
            dataset=dataset,
            model=model,
            reference_bank=final_reference_bank,
            device=device,
            config=config,
            score_mean=score_mean,
            score_std=score_std,
            loss_fn=loss_fn,
            output_dir=output_dir,
        )
        table.insert(0, "evaluation_split", split_name)
        table.to_csv(output_dir / f"predictions_{split_name}.csv", index=False)
        final_tables.append(table)
        final_metrics[split_name] = {"loss": split_loss, **split_metrics}
        print(
            f"{split_name:>5}: final CCC={split_metrics['ccc']:.4f} vs "
            f"duration-only {split_metrics['duration_only_ccc']:.4f} "
            f"(gain {split_metrics['ccc_gain_over_duration']:+.4f}) | "
            f"final MAE={split_metrics['mae']:.4f} vs duration-only "
            f"{split_metrics['duration_only_mae']:.4f} (improvement "
            f"{split_metrics['mae_improvement_over_duration']:+.4f})"
        )

    predictions = pd.concat(final_tables, ignore_index=True)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    reference_table = pd.DataFrame(
        {
            "reference_id": final_reference_bank["ids"],
            "reference_actual_score": final_reference_bank["actual_scores"],
            "reference_duration_prediction": final_reference_bank[
                "duration_predictions"
            ],
            "reference_visual_residual": final_reference_bank["scores_raw"],
            "reference_num_clips": final_reference_bank["clip_counts"],
        }
    )
    reference_table.to_csv(output_dir / "reference_bank.csv", index=False)

    config_for_output = copy.deepcopy(config)
    config_for_output.pop("error_labels_by_id", None)

    summary = {
        "method_name": method_name,
        "task": task,
        "camera": camera,
        "best_epoch": int(best_checkpoint["epoch"]),
        "selection_metric": selection_metric,
        "tracked_validation_metric": float(
            best_checkpoint.get("tracked_val_ccc", float("nan"))
        ),
        "actual_score_mean_train": actual_score_mean_train,
        "actual_score_std_train": actual_score_std_train,
        "residual_mean_train": score_mean,
        "residual_std_train": score_std,
        "duration_baseline": {
            "type": config["duration_baseline_type"],
            "fit_split": config["duration_baseline_fit_split"],
            "intercept": config["duration_baseline_intercept"],
            "slope_per_second": config[
                "duration_baseline_slope_per_second"
            ],
            "train_metrics": config["duration_baseline_train_metrics"],
        },
        "parameters": parameters,
        "metrics": final_metrics,
        "config": config_for_output,
        "reference_bank": {
            "ids": final_reference_bank["ids"],
            "actual_scores": final_reference_bank["actual_scores"],
            "duration_predictions": final_reference_bank[
                "duration_predictions"
            ],
            "visual_residuals": final_reference_bank["scores_raw"],
            "clip_counts": final_reference_bank["clip_counts"],
            "selection": config.get("reference_selection", "top"),
            "train_only": True,
        },
        "architecture": {
            "x3d_variant": config.get("x3d_variant"),
            "backbone_feature_dim": int(model.backbone.feature_dim),
            "absolute_branch": bool(config.get("use_absolute_branch", True)),
            "prediction_mode": config.get("prediction_mode", "absolute_only"),
            "fusion_used": False,
            "absolute_aux_loss_weight": float(config.get("absolute_aux_loss_weight", 0.0)),
            "exemplar_aux_loss_weight": float(config.get("exemplar_aux_loss_weight", 0.0)),
            "tcn_used": False,
            "neural_target": "visual_residual",
            "duration_used_by_neural_network": False,
            "duration_used_by_frozen_baseline": True,
            "duration_route": duration_route,
            "objective_mode": objective_mode,
            "error_prediction_enabled": False,
        },
        "sampling": {
            "duration_controlled": True,
            "mode": "variable_full_span_stratified",
            "sample_fps": config.get("sample_fps"),
            "fixed_k": config.get("duration_controlled_fixed_k"),
            "k_source": config.get("duration_controlled_k_source"),
            "k_source_value_frames": config.get(
                "duration_controlled_k_source_value_frames"
            ),
            "k_source_recording_ids": config.get(
                "duration_controlled_k_source_recording_ids", []
            ),
            "frames_per_clip": config.get(
                "duration_controlled_frames_per_clip"
            ),
            "candidate_stride_frames": config.get(
                "duration_controlled_candidate_stride_frames"
            ),
            "training_selection": "random start within each full-video stratum",
            "checkpoint_validation_selection": (
                "deterministic midpoint within each full-video stratum"
            ),
            "reference_selection": (
                "deterministic midpoint within each full-video stratum"
            ),
            "final_evaluation_selection": (
                "deterministic midpoint within each full-video stratum"
            ),
            "insufficient_videos": config.get(
                "duration_controlled_insufficient_videos", {}
            ),
        },
        "recovery": {
            "run_mode": run_mode,
            "training_complete": training_complete,
            "stop_reason": stop_reason,
            "last_checkpoint": str(last_checkpoint_path),
            "best_checkpoint": str(checkpoint_path),
        },
        "records": {
            "train_all": len(train_records_all),
            "train_targets": len(train_records),
            "references": len(reference_records),
            "val": len(val_records),
            "test": len(test_records),
        },
    }
    (output_dir / "config_and_metrics.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    del final_reference_bank
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _watchdog_touch(force=True)
    return str(output_dir)


def _watchdog_child_main(
    config_path: str,
    result_path: str,
    heartbeat_path: str,
) -> int:
    """Run one training attempt in a fresh child process."""
    global _WATCHDOG_HEARTBEAT_PATH, _WATCHDOG_LAST_TOUCH
    _WATCHDOG_HEARTBEAT_PATH = Path(heartbeat_path)
    _WATCHDOG_LAST_TOUCH = 0.0
    _watchdog_touch(force=True)

    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, all_threads=True)

    try:
        with open(config_path, "rb") as handle:
            config = pickle.load(handle)
        result = _train_lasana_x3d_multiref_attention_impl(config)
        payload = {"status": "ok", "result": result}
        exit_code = 0
    except BaseException:
        payload = {"status": "error", "traceback": traceback.format_exc()}
        traceback.print_exc()
        exit_code = 1

    try:
        with open(result_path, "wb") as handle:
            pickle.dump(payload, handle)
    finally:
        _watchdog_touch(force=True)
    return exit_code


def train_lasana_x3d_multiref_attention(config: dict) -> str:
    """Train with automatic restart from the last completed epoch on a stall."""
    config = copy.deepcopy(config)
    if not bool(config.get("hang_watchdog", True)):
        return _train_lasana_x3d_multiref_attention_impl(config)

    stall_seconds = max(
        60.0, float(config.get("hang_watchdog_timeout_seconds", 600.0))
    )
    poll_seconds = min(
        stall_seconds / 4.0,
        max(1.0, float(config.get("hang_watchdog_poll_seconds", 15.0))),
    )
    max_restarts = max(0, int(config.get("hang_watchdog_max_restarts", 3)))
    terminate_grace = max(
        1.0, float(config.get("hang_watchdog_terminate_grace_seconds", 10.0))
    )

    # The supervisor requires an epoch checkpoint even when the original runner
    # disabled ordinary cross-session resumption.
    config["save_last_checkpoint"] = True

    with tempfile.TemporaryDirectory(prefix="exaqa_watchdog_") as temp_dir:
        temp_root = Path(temp_dir)
        for attempt in range(max_restarts + 1):
            child_config = copy.deepcopy(config)
            if attempt > 0:
                if str(child_config.get("run_mode", "auto")).lower() == "restart":
                    child_config["run_mode"] = "auto"
                child_config["resume_from_last_checkpoint"] = True

            config_path = temp_root / f"config_attempt_{attempt}.pkl"
            result_path = temp_root / f"result_attempt_{attempt}.pkl"
            heartbeat_path = temp_root / f"heartbeat_attempt_{attempt}"
            with open(config_path, "wb") as handle:
                pickle.dump(child_config, handle)
            heartbeat_path.touch()

            command = [
                sys.executable,
                "-u",
                "-m",
                __name__,
                "--watchdog-child",
                str(config_path),
                str(result_path),
                str(heartbeat_path),
            ]
            print(
                f"[HANG WATCHDOG] Starting training attempt {attempt + 1}/"
                f"{max_restarts + 1}; stall timeout={stall_seconds:.0f}s.",
                flush=True,
            )
            # The child runs this module with ``-m``; make sure the package
            # root (src/) is importable even without an editable install.
            child_env = dict(os.environ)
            child_env["PYTHONPATH"] = os.pathsep.join(
                part
                for part in (
                    str(Path(__file__).resolve().parents[2]),
                    os.environ.get("PYTHONPATH", ""),
                )
                if part
            )
            process = subprocess.Popen(
                command,
                env=child_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            output_thread = threading.Thread(
                target=_forward_watchdog_child_output,
                args=(process.stdout,),
                name=f"exaqa-watchdog-output-{attempt + 1}",
                daemon=True,
            )
            output_thread.start()
            stalled = False

            try:
                while process.poll() is None:
                    time.sleep(poll_seconds)
                    try:
                        last_progress = heartbeat_path.stat().st_mtime
                    except FileNotFoundError:
                        last_progress = time.time()
                    idle_seconds = time.time() - last_progress
                    if idle_seconds <= stall_seconds:
                        continue

                    stalled = True
                    print(
                        f"[HANG WATCHDOG] No forward progress for "
                        f"{idle_seconds:.0f}s. Capturing the frozen stack and "
                        "terminating this attempt.",
                        flush=True,
                    )
                    if hasattr(signal, "SIGUSR1"):
                        try:
                            process.send_signal(signal.SIGUSR1)
                            time.sleep(min(3.0, terminate_grace))
                        except ProcessLookupError:
                            pass
                    process.terminate()
                    try:
                        process.wait(timeout=terminate_grace)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    output_thread.join(timeout=terminate_grace)
                    break
            except KeyboardInterrupt:
                process.terminate()
                try:
                    process.wait(timeout=terminate_grace)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                output_thread.join(timeout=terminate_grace)
                raise

            output_thread.join(timeout=terminate_grace)

            if stalled:
                if attempt >= max_restarts:
                    raise TimeoutError(
                        f"Training stalled for at least {stall_seconds:.0f}s on "
                        f"{max_restarts + 1} consecutive attempts. The last "
                        "completed epoch remains in last_checkpoint.pth."
                    )
                print(
                    "[HANG WATCHDOG] Restarting automatically; the next attempt "
                    "will resume from last_checkpoint.pth.",
                    flush=True,
                )
                continue

            if result_path.exists():
                with open(result_path, "rb") as handle:
                    payload = pickle.load(handle)
                if payload.get("status") == "ok":
                    return str(payload["result"])
                raise RuntimeError(
                    "The training process failed:\n"
                    + str(payload.get("traceback", "No traceback was returned."))
                )

            raise RuntimeError(
                f"The training process exited with code {process.returncode} "
                "without returning a result."
            )

    raise RuntimeError("Training watchdog ended unexpectedly.")


# Clear public entry point for the Step 3B residual experiment.
train_lasana_duration_visual_residual = (
    train_lasana_x3d_multiref_attention
)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--watchdog-child":
        raise SystemExit(
            _watchdog_child_main(sys.argv[2], sys.argv[3], sys.argv[4])
        )
    raise SystemExit(
        "Import train_lasana_duration_visual_residual from this "
        "module or use the supplied run script."
    )
