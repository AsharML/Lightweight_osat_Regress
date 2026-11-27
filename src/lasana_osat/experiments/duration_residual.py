"""Duration OLS plus visual residual (Section 2.6.3).

For each task an OLS model ``GRS = intercept + slope * duration_seconds`` is
fitted on the official training split only. Its standardized training
residuals become the regression target of a fixed-count video model (Direct or
Exemplar-Relative, see :mod:`lasana_osat.experiments.fixed_count`). Exemplar
references are anchored by their standardized training residuals. At
evaluation the predicted residual is returned to GRS units and added to the
OLS prediction, and checkpoints are selected on unsmoothed validation CCC of
that reconstructed GRS.

Duration is never a model input: it enters only through the frozen OLS fit,
so the video model cannot improve by relearning duration. The residual
trainer reads the fixed-count frame cache and its ``metadata.json`` files.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from lasana_osat.experiments.base import Experiment, require_x3d_xs
from lasana_osat.experiments.fixed_count import (
    FIXED_COUNT_CRITICAL_KEYS,
    _single_head_config,
    build_fixed_count_datasets,
)
from lasana_osat.runtime import (
    _watchdog_touch,
)
from lasana_osat.engine import (
    _backbone_features_no_grad,
    predict_one_video,
    train_one_video,
)
from lasana_osat.core import (
    LasanaRecord,
    LasanaX3DVideoDataset,
    _apply_consistent_clip_augmentation,
    _center_crop_clip,
    _clip_augmentation_parameters,
    _clips_uint8_to_tensor,
    _read_cached_jpeg_rgb,
    compute_metrics,
    freeze_batchnorm_stats,
    
)


def _configure_x3d_sampling(config: dict) -> None:
    """Resolve X3D-XS temporal settings before caching or model creation."""
    sample_fps = float(config.get("sample_fps", config.get("frame_grid_fps", 2.5)))
    frames_per_clip = int(config.get("frames_per_clip", 4))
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

    config["x3d_variant"] = "x3d_xs"
    config["sample_fps"] = sample_fps
    # The existing frame-cache helper reads frame_grid_fps.
    config["frame_grid_fps"] = sample_fps
    config["frames_per_clip"] = frames_per_clip
    config["clip_candidate_stride_frames"] = candidate_stride
    config["augmentation_backend"] = augmentation_backend
    config.setdefault("crop_size", 182)
    config.setdefault("micro_batch_size_grad", 4)
    config.setdefault("micro_batch_size_nograd", 8)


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


@torch.no_grad()
def build_reference_feature_bank(
    model: nn.Module,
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

        sample["duration_seconds"] = torch.tensor(
            [duration_seconds], dtype=torch.float32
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
    model: nn.Module,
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
                scaler=scaler,
            )
        else:
            pred_norm, per_ref_norm, ref_weights, branch_details = predict_one_video(
                model,
                clips,
                reference_bank,
                device,
                config,
            )
            if loss_fn is not None:
                target_device = target.to(device, non_blocking=True)
                pred_device = torch.tensor(
                    [pred_norm], dtype=torch.float32, device=device
                )
                eval_loss = pred_device.sum() * 0.0 + 1.0 * loss_fn(
                    pred_device, target_device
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


# -----------------------------------------------------------------------------
# Main training entry point
# -----------------------------------------------------------------------------
RESIDUAL_CRITICAL_KEYS = tuple(
    key
    for key in FIXED_COUNT_CRITICAL_KEYS
    if key not in {
        "duration_controlled_k_source_fps",
        "duration_controlled_resampled_frames_per_video",
        "duration_controlled_cache_strategy",
    }
) + (
    "duration_baseline_type",
    "duration_baseline_fit_split",
    "duration_baseline_fitted",
    "duration_baseline_intercept",
    "duration_baseline_slope_per_second",
    "residual_mean_train",
    "residual_std_train",
    "residual_target_definition",
    "final_prediction_definition",
    "selection_min_delta",
)


class DurationResidualExperiment(Experiment):
    """Fixed-count video predicting the residual of a training-only duration OLS
    fit; GRS is reconstructed as OLS prediction + residual (Section 2.6.3)."""

    name = "duration_residual"
    target_name = "visual residual"
    # Paper 2.7.2: residual models select on unsmoothed validation CCC of the
    # reconstructed GRS.
    default_ccc_smoothing = 0.0
    critical_config_keys = RESIDUAL_CRITICAL_KEYS

    def configure(self, config: dict) -> None:
        require_x3d_xs(config)
        _configure_x3d_sampling(config)
        _single_head_config(config, "exemplar_only")
        config.setdefault("selection_min_delta", 0.0)

    def after_checkpoint_config(self, config: dict) -> None:
        require_x3d_xs(config)
        _configure_x3d_sampling(config)

    def method_name(self, config: dict, task: str, seed: int) -> str:
        return f"DurationResidual_{task}_{config['prediction_mode']}_seed{seed}"

    def default_output_root(self, root: str) -> Path:
        return Path(root) / "Results_DurationResidual"

    def prepare_frames(self, *, records, train_records_all, val_records, test_records, config):
        frame_dirs = _cache_lasana_frame_grids_with_heartbeat(records, config)
        _configure_variable_duration_control(
            train_records_all, val_records, test_records, frame_dirs, config
        )
        return frame_dirs

    def describe_sampling(self, config: dict):
        return [
            f"Sampling: cached grid={config['sample_fps']:g} Hz | "
            f"frames/clip={config['frames_per_clip']} | "
            f"fixed K={config['duration_controlled_fixed_k']} | "
            "all splits/references=full-span stratified clips"
        ]

    def duration_seconds(self, records, frame_dirs, config):
        return _duration_seconds_from_frame_dirs(records, frame_dirs, config)

    def targets(self, train_records_all, frame_dirs, config):
        scores = [r.score for r in train_records_all]
        config["actual_score_mean_train"] = float(np.mean(scores))
        config["actual_score_std_train"] = max(float(np.std(scores, ddof=0)), 1e-8)
        _fit_train_only_duration_baseline(train_records_all, frame_dirs, config)
        return float(config["residual_mean_train"]), float(config["residual_std_train"])

    def build_datasets(self, **kwargs) -> dict:
        datasets = build_fixed_count_datasets(LasanaX3DVideoDatasetWithDuration, **kwargs)
        return datasets

    def on_train_epoch(self, datasets: dict, epoch: int) -> None:
        datasets["train"].set_epoch(epoch - 1)

    def on_validation(self, datasets: dict, epoch: int, eval_every: int) -> None:
        datasets["val"].set_epoch((epoch - 1) // eval_every)

    run_loader = staticmethod(_run_loader)
    build_reference_bank = staticmethod(build_reference_feature_bank)

    def checkpoint_extras(self, config: dict, score_mean: float, score_std: float) -> dict:
        return {
            "normalization_target": "visual_residual",
            "residual_mean": float(score_mean),
            "residual_std": float(score_std),
            "duration_baseline": {
                "type": config.get("duration_baseline_type"),
                "fit_split": config.get("duration_baseline_fit_split"),
                "intercept": config.get("duration_baseline_intercept"),
                "slope_per_second": config.get("duration_baseline_slope_per_second"),
            },
        }

    def format_metrics(self, prefix: str, loss: float, metrics) -> str:
        return (
            f"{prefix} residual-loss {loss:.4f} | final CCC {metrics['ccc']:.3f} "
            f"(duration {metrics['duration_only_ccc']:.3f}, "
            f"gain {metrics['ccc_gain_over_duration']:+.3f}) | "
            f"final MAE {metrics['mae']:.4f} (duration {metrics['duration_only_mae']:.4f}, "
            f"improvement {metrics['mae_improvement_over_duration']:+.4f})"
        )

    def final_split_message(self, split_name: str, metrics) -> str:
        return (
            f"{split_name:>5}: final CCC={metrics['ccc']:.4f} vs duration-only "
            f"{metrics['duration_only_ccc']:.4f} "
            f"(gain {metrics['ccc_gain_over_duration']:+.4f}) | "
            f"final MAE={metrics['mae']:.4f} vs duration-only "
            f"{metrics['duration_only_mae']:.4f} "
            f"(improvement {metrics['mae_improvement_over_duration']:+.4f})"
        )

    def reference_table(self, bank: dict) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "reference_id": bank["ids"],
                "reference_actual_score": bank["actual_scores"],
                "reference_duration_prediction": bank["duration_predictions"],
                "reference_visual_residual": bank["scores_raw"],
                "reference_num_clips": bank["clip_counts"],
            }
        )

    def reference_summary(self, bank: dict, config: dict) -> dict:
        return {
            "ids": bank["ids"],
            "actual_scores": bank["actual_scores"],
            "duration_predictions": bank["duration_predictions"],
            "visual_residuals": bank["scores_raw"],
            "clip_counts": bank["clip_counts"],
            "selection": config.get("reference_selection", "top"),
            "train_only": True,
        }

    def sampling_summary(self, config: dict) -> dict:
        stratum = "deterministic midpoint within each full-video stratum"
        return {
            "duration_controlled": True,
            "mode": "variable_full_span_stratified",
            "sample_fps": config.get("sample_fps"),
            "fixed_k": config.get("duration_controlled_fixed_k"),
            "k_source": config.get("duration_controlled_k_source"),
            "k_source_value_frames": config.get("duration_controlled_k_source_value_frames"),
            "k_source_recording_ids": config.get("duration_controlled_k_source_recording_ids", []),
            "frames_per_clip": config.get("duration_controlled_frames_per_clip"),
            "candidate_stride_frames": config.get("duration_controlled_candidate_stride_frames"),
            "training_selection": "random start within each full-video stratum",
            "checkpoint_validation_selection": stratum,
            "reference_selection": stratum,
            "final_evaluation_selection": stratum,
            "insufficient_videos": config.get("duration_controlled_insufficient_videos", {}),
        }

    def summary_extras(self, config: dict, score_mean: float, score_std: float) -> dict:
        return {
            "actual_score_mean_train": config.get("actual_score_mean_train"),
            "actual_score_std_train": config.get("actual_score_std_train"),
            "residual_mean_train": score_mean,
            "residual_std_train": score_std,
            "duration_baseline": {
                "type": config["duration_baseline_type"],
                "fit_split": config["duration_baseline_fit_split"],
                "intercept": config["duration_baseline_intercept"],
                "slope_per_second": config["duration_baseline_slope_per_second"],
                "train_metrics": config["duration_baseline_train_metrics"],
            },
        }
