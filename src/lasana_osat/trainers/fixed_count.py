"""
Stage-4 X3D variable-duration-controlled LASANA score regression and
video-level error recognition with either the absolute or exemplar head.

This is Step 6 in the proposed experimental sequence:

    Stage-4 X3D + absolute target branch + exemplar cross-attention

There is no TCN. Each video is represented as a sequence of X3D clip tokens.
The original pretrained X3D representation is retained,
and a shared 2048->attention_dim projection creates target and reference
tokens. The target tokens feed two branches:

1. an absolute branch that predicts the score directly from the target video,
2. an exemplar branch that uses multi-head cross-attention against labelled
   training references and predicts reference-relative score differences.

The same two visual branches also predict the representative binary LASANA
error for the selected task. Error logits are fused separately from the score
predictions. Duration is never supplied to the error heads. The script supports
joint score/error training, score-only ablation, and error-only training that
matches the LASANA benchmark objective and checkpoint-selection strategy.

Backbone policy
---------------
* ``x3d_variant`` selects ``x3d_xs`` or ``x3d_m`` (default: ``x3d_xs``).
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
The fixed observation budget K is derived from the median number of frames
that the official TRAIN videos would contain on the 2.5-Hz frame grid. The raw
source videos are then uniformly resampled once to exactly K *
``frames_per_clip`` distinct cached frames. Every target, reference, validation
video, and test video therefore contributes exactly K clips without padding or
forced source-frame reuse. The K clip starts are distributed across the full
resampled recording: training targets choose one random start per temporal
stratum on every epoch, whereas validation, test, and all references use
deterministic stratum midpoints. Randomized starts can make adjacent training
clips share cached frames, but the cached source-frame pool itself contains no
repeated indices.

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
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

# Reuse the tested LASANA discovery/cache/dataset and robust loader utilities
# from Step 2. Keep both files in the same directory.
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
    canonical_lasana_task,
    compute_metrics,
    count_parameters,
    discover_lasana_records,
    freeze_batchnorm_stats,
    set_reproducible_seed,
)


CODE_VERSION = "2026-08-28-exaqa-fixed-k-source-resampling-gpu-aug-v3"


X3D_VARIANT_SPECS = {
    "x3d_xs": {"native_num_frames": 4, "native_grid_fps": 2.5, "crop_size": 182},
    "x3d_m": {"native_num_frames": 16, "native_grid_fps": 6.0, "crop_size": 224},
}


def _normalize_x3d_variant(value: object) -> str:
    variant = str(value).strip().lower().replace("-", "_")
    aliases = {"xs": "x3d_xs", "m": "x3d_m"}
    variant = aliases.get(variant, variant)
    if variant not in X3D_VARIANT_SPECS:
        raise ValueError("x3d_variant must be 'x3d_xs' or 'x3d_m'.")
    return variant


def _configure_x3d_sampling(config: dict) -> None:
    """Resolve backbone and temporal settings before caching or model creation."""
    variant = _normalize_x3d_variant(config.get("x3d_variant", "x3d_xs"))
    variant_spec = X3D_VARIANT_SPECS[variant]
    sample_fps = float(
        config.get(
            "sample_fps",
            config.get("frame_grid_fps", variant_spec["native_grid_fps"]),
        )
    )
    frames_per_clip = int(
        config.get("frames_per_clip", variant_spec["native_num_frames"])
    )
    candidate_stride = int(config.get("clip_candidate_stride_frames", 1))
    augmentation_backend = str(
        config.get("augmentation_backend", "gpu")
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
    # Retain the legacy aliases for model/config compatibility. The fixed-count
    # cache itself is built directly from native source frames below.
    config["frame_grid_fps"] = sample_fps
    config["frames_per_clip"] = frames_per_clip
    config["clip_candidate_stride_frames"] = candidate_stride
    config["augmentation_backend"] = augmentation_backend
    config.setdefault("crop_size", variant_spec["crop_size"])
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
    """Cache the fixed-count resampling pool for one recording at a time."""
    output: Dict[str, str] = {}
    iterator = tqdm(records, desc="Caching LASANA fixed-count frame pools")
    for record in iterator:
        _watchdog_touch(force=True)
        output[record.recording_id] = str(
            _cache_one_fixed_count_frame_pool(record, config)
        )
        _watchdog_touch(force=True)
    return output


def _probe_source_video(record: LasanaRecord) -> dict:
    """Return native video timing without decoding or caching the full video."""
    capture = cv2.VideoCapture(record.video_path)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {record.video_path}")
    try:
        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        source_total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()

    if not np.isfinite(source_fps) or source_fps <= 0.0:
        raise RuntimeError(
            f"Invalid source frame rate for {record.recording_id}: {source_fps}"
        )
    if source_total_frames <= 0:
        raise RuntimeError(
            f"Invalid source frame count for {record.recording_id}: "
            f"{source_total_frames}"
        )
    return {
        "source_fps": float(source_fps),
        "source_total_frames": int(source_total_frames),
        "duration_seconds": float(source_total_frames / source_fps),
    }


def _reference_grid_frame_count(source_metadata: dict, grid_fps: float) -> int:
    """Replicate the existing frame-grid count without writing a 2.5-Hz cache."""
    source_fps = float(source_metadata["source_fps"])
    source_total_frames = int(source_metadata["source_total_frames"])
    duration = float(source_metadata["duration_seconds"])
    target_times = np.arange(
        0.0,
        max(duration, 1.0 / grid_fps),
        1.0 / grid_fps,
    )
    target_indices = np.unique(
        np.clip(
            np.rint(target_times * source_fps).astype(np.int64),
            0,
            source_total_frames - 1,
        )
    )
    return max(1, int(target_indices.size))


def _resize_short_side_center_crop(
    rgb: np.ndarray,
    output_size: int,
) -> np.ndarray:
    """Apply the same cache preprocessing used by the original frame grid."""
    height, width = rgb.shape[:2]
    scale = float(output_size) / float(min(height, width))
    new_height = max(output_size, int(round(height * scale)))
    new_width = max(output_size, int(round(width * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(
        rgb,
        (new_width, new_height),
        interpolation=interpolation,
    )
    top = max(0, (new_height - output_size) // 2)
    left = max(0, (new_width - output_size) // 2)
    crop = resized[top : top + output_size, left : left + output_size]
    if crop.shape[:2] != (output_size, output_size):
        crop = cv2.resize(
            crop,
            (output_size, output_size),
            interpolation=cv2.INTER_LINEAR,
        )
    return np.ascontiguousarray(crop)


def _fixed_count_frame_pool_dir(
    record: LasanaRecord,
    config: dict,
) -> Path:
    fixed_k = int(config["duration_controlled_fixed_k"])
    cached_frames = int(config["duration_controlled_resampled_frames_per_video"])
    output_size = int(config.get("frame_cache_size", 224))
    tag = (
        f"fixed_count_resampled_K{fixed_k}_N{cached_frames}_"
        f"{output_size}px"
    )
    root = Path(
        config.get("frame_cache_root")
        or (Path(config["lasana_root"]) / "FrameGridCache")
    )
    return (
        root
        / record.task
        / str(config.get("camera", "left"))
        / tag
        / record.recording_id
    )


def _cache_one_fixed_count_frame_pool(
    record: LasanaRecord,
    config: dict,
) -> Path:
    """Uniformly cache exactly 4K unique native-source frames for one video."""
    output_dir = _fixed_count_frame_pool_dir(record, config)
    metadata_path = output_dir / "metadata.json"
    target_count = int(config["duration_controlled_resampled_frames_per_video"])
    output_size = int(config.get("frame_cache_size", 224))
    source_metadata_by_id = config.get(
        "duration_controlled_source_video_metadata", {}
    )
    if record.recording_id not in source_metadata_by_id:
        raise KeyError(
            f"Source-video metadata is missing for {record.recording_id}."
        )
    source_metadata = source_metadata_by_id[record.recording_id]
    source_total_frames = int(source_metadata["source_total_frames"])
    source_fps = float(source_metadata["source_fps"])
    if source_total_frames < target_count:
        raise RuntimeError(
            f"{record.recording_id} contains {source_total_frames} native frames, "
            f"fewer than the {target_count} distinct frames required for K="
            f"{int(config['duration_controlled_fixed_k'])}."
        )

    reuse = bool(config.get("reuse_frame_grid", True))
    if reuse and metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            cached_files = list(output_dir.glob("*.jpg"))
            valid = (
                metadata.get("video_path") == record.video_path
                and int(metadata.get("source_total_frames", -1))
                == source_total_frames
                and abs(float(metadata.get("source_fps", -1.0)) - source_fps)
                < 1e-6
                and int(metadata.get("resampled_frames", -1)) == target_count
                and int(metadata.get("output_size", -1)) == output_size
                and len(cached_files) == target_count
            )
            if valid:
                return output_dir
        except Exception:
            pass

    output_dir.mkdir(parents=True, exist_ok=True)
    for old_frame in output_dir.glob("*.jpg"):
        old_frame.unlink()

    source_indices = np.rint(
        np.linspace(
            0.0,
            float(source_total_frames - 1),
            num=target_count,
        )
    ).astype(np.int64)
    if np.unique(source_indices).size != target_count:
        raise RuntimeError(
            f"Uniform resampling produced repeated source indices for "
            f"{record.recording_id}."
        )

    capture = cv2.VideoCapture(record.video_path)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {record.video_path}")
    jpeg_quality = int(config.get("frame_jpeg_quality", 90))
    selected_position = 0
    source_frame_index = 0
    try:
        while selected_position < target_count:
            ok, bgr = capture.read()
            if not ok:
                break
            wanted_index = int(source_indices[selected_position])
            if source_frame_index == wanted_index:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                image = _resize_short_side_center_crop(rgb, output_size)
                output_path = output_dir / f"{selected_position:06d}.jpg"
                bgr_output = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                written = cv2.imwrite(
                    str(output_path),
                    bgr_output,
                    [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
                )
                if not written:
                    raise RuntimeError(
                        f"Could not write cached frame: {output_path}"
                    )
                selected_position += 1
            source_frame_index += 1
    finally:
        capture.release()

    if selected_position != target_count:
        raise RuntimeError(
            f"Only {selected_position}/{target_count} resampled frames could be "
            f"cached for {record.recording_id}."
        )

    metadata = {
        "recording_id": record.recording_id,
        "video_path": record.video_path,
        "source_fps": source_fps,
        "source_total_frames": source_total_frames,
        "duration_seconds": float(source_metadata["duration_seconds"]),
        "k_source_fps": float(config["duration_controlled_k_source_fps"]),
        "fixed_k": int(config["duration_controlled_fixed_k"]),
        "frames_per_clip": int(config["frames_per_clip"]),
        "resampled_frames": target_count,
        "output_size": output_size,
        "source_indices": source_indices.tolist(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return output_dir


def _apply_consistent_gpu_augmentation(
    clips: torch.Tensor,
    config: dict,
    training: bool,
) -> torch.Tensor:
    """Crop, augment, and normalize raw clips on the GPU for X3D."""
    if clips.ndim != 5:
        raise ValueError(
            f"Expected [N,C,T,H,W], received {tuple(clips.shape)}."
        )

    crop_size = int(config.get("crop_size", 182))
    augmentation_probability = float(
        config.get("augmentation_probability", 0.90)
    )
    if clips.dtype == torch.uint8:
        clips = clips.float().div_(255.0)
    else:
        clips = clips.float()

    prepared_clips: List[torch.Tensor] = []
    for clip_index in range(clips.shape[0]):
        # [C,T,H,W] -> [T,C,H,W]. A single sampled transform is shared by all
        # frames, preventing frame-to-frame augmentation flicker.
        frames = clips[clip_index].permute(1, 0, 2, 3)
        apply_augmentation = bool(
            training
            and torch.rand((), device=clips.device).item()
            < augmentation_probability
        )

        if apply_augmentation:
            if (
                torch.rand((), device=clips.device).item()
                < float(config.get("augmentation_flip_probability", 0.50))
            ):
                frames = TF.hflip(frames)

            rotation = float(
                config.get("augmentation_rotation_degrees", 5.0)
            )
            angle = float(
                torch.empty((), device=clips.device)
                .uniform_(-rotation, rotation)
                .item()
            )
            scale = float(
                torch.empty((), device=clips.device)
                .uniform_(
                    float(config.get("augmentation_scale_min", 0.95)),
                    float(config.get("augmentation_scale_max", 1.05)),
                )
                .item()
            )
            translate_pixels = float(
                config.get("augmentation_translate_pixels", 6.0)
            )
            translate_x = int(
                round(
                    torch.empty((), device=clips.device)
                    .uniform_(-translate_pixels, translate_pixels)
                    .item()
                )
            )
            translate_y = int(
                round(
                    torch.empty((), device=clips.device)
                    .uniform_(-translate_pixels, translate_pixels)
                    .item()
                )
            )
            frames = TF.affine(
                frames,
                angle=angle,
                translate=[translate_x, translate_y],
                scale=scale,
                shear=[0.0, 0.0],
                interpolation=InterpolationMode.BILINEAR,
                fill=0.0,
            )

            brightness = float(
                torch.empty((), device=clips.device)
                .uniform_(
                    float(config.get("augmentation_brightness_min", 0.80)),
                    float(config.get("augmentation_brightness_max", 1.20)),
                )
                .item()
            )
            contrast = float(
                torch.empty((), device=clips.device)
                .uniform_(
                    float(config.get("augmentation_contrast_min", 0.80)),
                    float(config.get("augmentation_contrast_max", 1.20)),
                )
                .item()
            )
            saturation = float(
                torch.empty((), device=clips.device)
                .uniform_(
                    float(config.get("augmentation_saturation_min", 0.80)),
                    float(config.get("augmentation_saturation_max", 1.20)),
                )
                .item()
            )
            frames = TF.adjust_brightness(frames, brightness)
            frames = TF.adjust_contrast(frames, contrast)
            frames = TF.adjust_saturation(frames, saturation)
            frames = frames.clamp_(0.0, 1.0)

            height, width = frames.shape[-2:]
            max_top = max(0, height - crop_size)
            max_left = max(0, width - crop_size)
            top = (
                int(
                    torch.randint(
                        0,
                        max_top + 1,
                        (),
                        device=clips.device,
                    ).item()
                )
                if max_top > 0
                else 0
            )
            left = (
                int(
                    torch.randint(
                        0,
                        max_left + 1,
                        (),
                        device=clips.device,
                    ).item()
                )
                if max_left > 0
                else 0
            )
            frames = TF.crop(
                frames,
                top=top,
                left=left,
                height=crop_size,
                width=crop_size,
            )
        else:
            frames = TF.center_crop(
                frames,
                output_size=[crop_size, crop_size],
            )

        prepared_clips.append(frames.permute(1, 0, 2, 3))

    clips = torch.stack(prepared_clips, dim=0)
    mean = torch.tensor(
        [0.45, 0.45, 0.45],
        dtype=clips.dtype,
        device=clips.device,
    ).view(1, 3, 1, 1, 1)
    std = torch.tensor(
        [0.225, 0.225, 0.225],
        dtype=clips.dtype,
        device=clips.device,
    ).view(1, 3, 1, 1, 1)
    return (clips - mean) / std

def _apply_consistent_gpu_augmentation(
    clips: torch.Tensor,
    config: dict,
    training: bool,
) -> torch.Tensor:
    if clips.ndim != 5:
        raise ValueError(f"Expected [N,C,T,H,W], received {tuple(clips.shape)}.")

    crop_size = int(config.get("crop_size", 182))
    batch_size = clips.shape[0]

    if clips.dtype == torch.uint8:
        clips = clips.float().div_(255.0)
    else:
        clips = clips.float()

    prepared_clips: List[torch.Tensor] = []

    # 1. Pre-compute all random parameters on the CPU
    if training:
        aug_prob = float(config.get("augmentation_probability", 0.90))
        apply_aug = (torch.rand(batch_size) < aug_prob).tolist()
        
        flip_prob = float(config.get("augmentation_flip_probability", 0.50))
        do_flip = (torch.rand(batch_size) < flip_prob).tolist()

        rot = float(config.get("augmentation_rotation_degrees", 5.0))
        angles = torch.empty(batch_size).uniform_(-rot, rot).tolist()

        scale_min = float(config.get("augmentation_scale_min", 0.95))
        scale_max = float(config.get("augmentation_scale_max", 1.05))
        scales = torch.empty(batch_size).uniform_(scale_min, scale_max).tolist()

        trans_px = float(config.get("augmentation_translate_pixels", 6.0))
        trans_x = torch.empty(batch_size).uniform_(-trans_px, trans_px).round().int().tolist()
        trans_y = torch.empty(batch_size).uniform_(-trans_px, trans_px).round().int().tolist()

        bright_min = float(config.get("augmentation_brightness_min", 0.80))
        bright_max = float(config.get("augmentation_brightness_max", 1.20))
        brightness = torch.empty(batch_size).uniform_(bright_min, bright_max).tolist()

        # Generate contrast and saturation similarly...
        
        # Determine crop coordinates (assuming uniform clip dimensions)
        height, width = clips.shape[-2:]
        max_top = max(0, height - crop_size)
        max_left = max(0, width - crop_size)
        
        tops = torch.randint(0, max_top + 1, (batch_size,)).tolist() if max_top > 0 else [0] * batch_size
        lefts = torch.randint(0, max_left + 1, (batch_size,)).tolist() if max_left > 0 else [0] * batch_size
    else:
        apply_aug = [False] * batch_size

    # 2. Execute the GPU loop without any blocking syncs
    for i in range(batch_size):
        frames = clips[i].permute(1, 0, 2, 3)
        
        if apply_aug[i]:
            if do_flip[i]:
                frames = TF.hflip(frames)

            frames = TF.affine(
                frames,
                angle=angles[i],
                translate=[trans_x[i], trans_y[i]],
                scale=scales[i],
                shear=[0.0, 0.0],
                interpolation=InterpolationMode.BILINEAR,
                fill=0.0,
            )

            frames = TF.adjust_brightness(frames, brightness[i])
            # ... apply contrast and saturation ...
            frames = frames.clamp_(0.0, 1.0)

            frames = TF.crop(frames, top=tops[i], left=lefts[i], height=crop_size, width=crop_size)
        else:
            frames = TF.center_crop(frames, output_size=[crop_size, crop_size])

        prepared_clips.append(frames.permute(1, 0, 2, 3))

    clips = torch.stack(prepared_clips, dim=0)
    
    # Normalization logic remains identical
    mean = torch.tensor([0.45, 0.45, 0.45], dtype=clips.dtype, device=clips.device).view(1, 3, 1, 1, 1)
    std = torch.tensor([0.225, 0.225, 0.225], dtype=clips.dtype, device=clips.device).view(1, 3, 1, 1, 1)
    
    return (clips - mean) / std


def prepare_clips(
    clips: torch.Tensor,
    device: torch.device,
    config: dict,
    training: bool,
) -> torch.Tensor:
    """Transfer clips and route preprocessing to the selected backend."""
    backend = str(
        config.get("augmentation_backend", "gpu")
    ).strip().lower()
    clips = clips.to(device, non_blocking=True)
    if backend == "cpu":
        # CPU dataset output is already augmented, cropped, and normalized.
        return clips
    if backend == "gpu":
        return _apply_consistent_gpu_augmentation(
            clips,
            config=config,
            training=training,
        )
    raise ValueError("augmentation_backend must be 'cpu' or 'gpu'.")


# Representative error targets used by the LASANA paper (one per task).
LASANA_BASELINE_ERRORS = {
    "PegTransfer": ("object_dropped_within_fov",),
    "CircleCutting": ("gauze_detached",),
    "BalloonResection": ("balloon_opened", "balloon_damaged"),
    "SutureAndKnot": ("needle_dropped",),
}

# The paper replaces global average pooling with global max pooling only for
# the two brief, localized error events below.
LASANA_BASELINE_ERROR_POOLING = {
    "PegTransfer": "max",
    "CircleCutting": "mean",
    "BalloonResection": "mean",
    "SutureAndKnot": "max",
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

# -----------------------------------------------------------------------------
# Reference selection
# -----------------------------------------------------------------------------


def choose_train_reference_bank(
    records: Sequence[LasanaRecord],
    num_references: int,
    strategy: str = "top",
    explicit_ids: Optional[Sequence[str]] = None,
) -> List[LasanaRecord]:
    """Choose a deterministic bank from TRAIN records only.

    Supported strategies
    --------------------
    top:
        Highest-scoring records, matching the usual expert-exemplar setup.
    quantile:
        Records nearest evenly spaced score quantiles, giving low/mid/high
        anchors. This is useful as a later reference-selection ablation.
    explicit:
        Use ``explicit_ids`` exactly.
    """
    records = list(records)
    if not records:
        raise ValueError("Training records are empty; cannot build a reference bank.")

    count = max(1, min(int(num_references), len(records)))
    strategy = str(strategy).strip().lower()
    by_id = {str(record.recording_id): record for record in records}

    if explicit_ids:
        chosen: List[LasanaRecord] = []
        missing: List[str] = []
        for recording_id in explicit_ids:
            key = str(recording_id)
            if key in by_id:
                chosen.append(by_id[key])
            else:
                missing.append(key)
        if missing:
            raise KeyError(
                "Saved/explicit reference IDs are not present in the LASANA "
                f"training split: {missing}"
            )
        if not chosen:
            raise ValueError("The explicit reference bank is empty.")
        return chosen

    ranked = sorted(records, key=lambda r: (float(r.score), str(r.recording_id)))

    if strategy in {"top", "highest", "expert"}:
        chosen = list(reversed(ranked))[:count]

    elif strategy in {"quantile", "quantiles", "spread", "score_spread"}:
        scores = np.asarray([float(r.score) for r in ranked], dtype=np.float64)
        quantiles = np.linspace(0.20, 0.80, count)
        targets = np.quantile(scores, quantiles)
        chosen = []
        used: set[str] = set()
        for target in targets:
            candidates = sorted(
                ranked,
                key=lambda r: (
                    abs(float(r.score) - float(target)),
                    str(r.recording_id),
                ),
            )
            selected = next(
                (r for r in candidates if str(r.recording_id) not in used),
                None,
            )
            if selected is not None:
                chosen.append(selected)
                used.add(str(selected.recording_id))
        if len(chosen) < count:
            for record in ranked:
                if str(record.recording_id) not in used:
                    chosen.append(record)
                    used.add(str(record.recording_id))
                if len(chosen) == count:
                    break
    else:
        raise ValueError(
            "reference_selection must be 'top' or 'quantile' "
            "(or provide explicit reference IDs)."
        )

    print("\n--- LASANA TRAIN-only reference bank ---")
    for index, record in enumerate(chosen, 1):
        print(
            f"Reference {index}: task={record.task} | "
            f"GRS={record.score:.4f} | id={record.recording_id}"
        )
    return chosen


# -----------------------------------------------------------------------------
# Attention head: no TCN
# -----------------------------------------------------------------------------


def _sinusoidal_encoding(
    length: int,
    dimension: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, dimension, 2, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / max(1, dimension))
    )
    encoding = torch.zeros(length, dimension, device=device, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(position * div_term)
    if dimension > 1:
        odd_width = encoding[:, 1::2].shape[1]
        encoding[:, 1::2] = torch.cos(position * div_term[:odd_width])
    return encoding.to(dtype=dtype)


class TemporalAttentionPooling(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(embed_dim, max(1, int(hidden_dim))),
            nn.Tanh(),
            nn.Dropout(float(dropout)),
            nn.Linear(max(1, int(hidden_dim)), 1),
        )

    def forward(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pool ``[B,T,D]`` tokens and return ``[B,D]`` plus weights."""
        if tokens.ndim != 3:
            raise ValueError(f"Expected B x T x D tokens, got {tuple(tokens.shape)}")
        logits = self.network(tokens).squeeze(-1)
        weights = torch.softmax(logits, dim=1)
        pooled = torch.sum(tokens * weights.unsqueeze(-1), dim=1)
        return pooled, weights


class MultiReferenceCrossAttentionHead(nn.Module):
    """Target-video absolute prediction plus exemplar-relative attention.

    The existing exemplar branch is preserved:
        target tokens -> cross-attention to each reference -> relative score
        -> reference score addition -> reference-gated exemplar prediction.

    Step 6 adds an absolute target branch:
        target tokens -> temporal pooling -> direct score prediction.

    The final prediction can be configured as exemplar-only, absolute-only,
    or learned fusion. This lets the same code produce the ablations needed
    for the paper without changing the data pipeline.
    """

    def __init__(self, input_dim: int, config: dict):
        super().__init__()
        self.input_dim = int(input_dim)
        requested_dim = int(config.get("attention_dim", 128))
        self.attention_dim = self.input_dim if requested_dim <= 0 else requested_dim
        self.num_heads = int(config.get("attention_heads", 4))
        if self.attention_dim % self.num_heads != 0:
            raise ValueError(
                f"attention_dim={self.attention_dim} must be divisible by "
                f"attention_heads={self.num_heads}."
            )

        projection_dropout = float(config.get("projection_dropout", 0.10))
        if self.attention_dim == self.input_dim:
            self.token_projection = nn.Sequential(
                nn.LayerNorm(self.input_dim),
                nn.Dropout(projection_dropout),
            )
        else:
            self.token_projection = nn.Sequential(
                nn.Linear(self.input_dim, self.attention_dim, bias=False),
                nn.GELU(),
                nn.LayerNorm(self.attention_dim),
                nn.Dropout(projection_dropout),
            )

        attention_dropout = float(config.get("attention_dropout", 0.10))
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=self.attention_dim,
            num_heads=self.num_heads,
            dropout=attention_dropout,
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(attention_dropout)
        self.relation_norm = nn.LayerNorm(self.attention_dim)
        self.use_positional_encoding = bool(
            config.get("use_positional_encoding", True)
        )

        pooling_mode = str(config.get("pooling_mode", "attentive")).lower()
        if pooling_mode not in {"attentive", "mean"}:
            raise ValueError("pooling_mode must be 'attentive' or 'mean'.")
        self.pooling_mode = pooling_mode
        self.attentive_pool = TemporalAttentionPooling(
            embed_dim=self.attention_dim,
            hidden_dim=int(config.get("pooling_attention_hidden_dim", 64)),
            dropout=float(config.get("pooling_attention_dropout", 0.10)),
        )

        # Optional LASANA-style duration input. Duration is standardized using
        # official training recordings only. The same encoder is shared by the
        # absolute and exemplar branches: the absolute branch receives the
        # target-duration embedding, while the exemplar branch receives the
        # target-minus-reference duration embedding for each comparison.
        self.use_duration_control = bool(
            config.get(
                "duration_control",
                config.get(
                    "duration",
                    config.get("use_duration_control", False),
                ),
            )
        )
        self.duration_embedding_dim = max(
            1, int(config.get("duration_embedding_dim", 16))
        )
        self.duration_mlp: Optional[nn.Module] = None
        if self.use_duration_control:
            self.duration_mlp = nn.Sequential(
                nn.Linear(1, self.duration_embedding_dim),
                nn.GELU(),
                nn.LayerNorm(self.duration_embedding_dim),
            )

        regression_hidden = int(config.get("regression_hidden_dim", 128))
        regression_dropout = float(config.get("regression_dropout", 0.20))
        relative_input_dim = self.attention_dim
        if self.use_duration_control:
            relative_input_dim += self.duration_embedding_dim
        self.relative_score_head = self._make_score_head(
            relative_input_dim, regression_hidden, regression_dropout
        )

        aggregation = str(config.get("reference_aggregation", "gated")).lower()
        if aggregation not in {"gated", "mean"}:
            raise ValueError("reference_aggregation must be 'gated' or 'mean'.")
        self.reference_aggregation = aggregation
        if aggregation == "gated":
            gate_hidden = int(config.get("reference_gate_hidden_dim", 64))
            gate_dropout = float(config.get("reference_gate_dropout", 0.10))
            self.reference_gate = nn.Sequential(
                nn.Linear(self.attention_dim + 1, max(1, gate_hidden)),
                nn.GELU(),
                nn.Dropout(gate_dropout),
                nn.Linear(max(1, gate_hidden), 1),
            )
        else:
            self.reference_gate = None

        # ----------------------- Step 6: absolute branch -----------------------
        self.use_absolute_branch = bool(config.get("use_absolute_branch", True))
        prediction_mode = str(config.get("prediction_mode", "fused")).lower()
        aliases = {
            "fusion": "fused",
            "abs_exemplar_fusion": "fused",
            "absolute_exemplar_fusion": "fused",
            "absolute": "absolute_only",
            "abs_only": "absolute_only",
            "exemplar": "exemplar_only",
            "relative": "exemplar_only",
            "reference": "exemplar_only",
        }
        prediction_mode = aliases.get(prediction_mode, prediction_mode)
        if prediction_mode not in {"fused", "absolute_only", "exemplar_only"}:
            raise ValueError(
                "prediction_mode must be 'fused', 'absolute_only', or "
                "'exemplar_only'."
            )
        if prediction_mode in {"fused", "absolute_only"} and not self.use_absolute_branch:
            raise ValueError(
                "prediction_mode requires use_absolute_branch=True."
            )
        self.prediction_mode = prediction_mode

        absolute_input_dim = self.attention_dim
        if self.use_absolute_branch and self.use_duration_control:
            absolute_input_dim += self.duration_embedding_dim

        absolute_pooling_mode = str(
            config.get("absolute_pooling_mode", pooling_mode)
        ).lower()
        if absolute_pooling_mode not in {"attentive", "mean"}:
            raise ValueError("absolute_pooling_mode must be 'attentive' or 'mean'.")
        self.absolute_pooling_mode = absolute_pooling_mode
        if self.use_absolute_branch:
            self.absolute_pool = TemporalAttentionPooling(
                embed_dim=self.attention_dim,
                hidden_dim=int(config.get(
                    "absolute_pooling_attention_hidden_dim",
                    config.get("pooling_attention_hidden_dim", 64),
                )),
                dropout=float(config.get(
                    "absolute_pooling_attention_dropout",
                    config.get("pooling_attention_dropout", 0.10),
                )),
            )
            self.absolute_score_head = self._make_score_head(
                absolute_input_dim,
                int(config.get("absolute_hidden_dim", regression_hidden)),
                float(config.get("absolute_dropout", regression_dropout)),
            )
        else:
            self.absolute_pool = None
            self.absolute_score_head = None

        fusion_mode = str(config.get("fusion_mode", "gated")).lower()
        if fusion_mode not in {"gated", "mean"}:
            raise ValueError("fusion_mode must be 'gated' or 'mean'.")
        self.fusion_mode = fusion_mode
        if self.prediction_mode == "fused" and fusion_mode == "gated":
            fusion_hidden = int(config.get("fusion_gate_hidden_dim", 64))
            fusion_dropout = float(config.get("fusion_gate_dropout", 0.10))
            # [absolute pooled target, weighted exemplar relation, absolute pred, exemplar pred]
            self.fusion_gate = nn.Sequential(
                nn.Linear(2 * self.attention_dim + 2, max(1, fusion_hidden)),
                nn.GELU(),
                nn.Dropout(fusion_dropout),
                nn.Linear(max(1, fusion_hidden), 1),
            )
        else:
            self.fusion_gate = None

        # ---------------- LASANA video-level error recognition ----------------
        self.enable_error_prediction = bool(
            config.get("enable_error_prediction", True)
        )
        self.error_prediction_mode = str(
            config.get("error_prediction_mode", "fused")
        ).strip().lower()
        self.error_prediction_mode = aliases.get(
            self.error_prediction_mode, self.error_prediction_mode
        )
        if self.error_prediction_mode not in {
            "fused", "absolute_only", "exemplar_only"
        }:
            raise ValueError(
                "error_prediction_mode must be 'fused', 'absolute_only', or "
                "'exemplar_only'."
            )
        if (
            self.enable_error_prediction
            and self.error_prediction_mode in {"fused", "absolute_only"}
            and not self.use_absolute_branch
        ):
            raise ValueError(
                "The selected error_prediction_mode requires "
                "use_absolute_branch=True."
            )

        error_pooling_mode = str(
            config.get("error_pooling_mode", "mean")
        ).strip().lower()
        if error_pooling_mode not in {"mean", "max"}:
            raise ValueError("error_pooling_mode must be 'mean' or 'max'.")
        self.error_pooling_mode = error_pooling_mode
        self.error_use_reference_label = bool(
            config.get("error_use_reference_label", True)
        )

        if self.enable_error_prediction:
            error_hidden = int(config.get("error_hidden_dim", regression_hidden))
            error_dropout = float(
                config.get("error_dropout", regression_dropout)
            )
            self.absolute_error_head = self._make_score_head(
                self.attention_dim, error_hidden, error_dropout
            )
            exemplar_error_input_dim = self.attention_dim + int(
                self.error_use_reference_label
            )
            self.exemplar_error_head = self._make_score_head(
                exemplar_error_input_dim, error_hidden, error_dropout
            )

            error_aggregation = str(
                config.get(
                    "error_reference_aggregation", self.reference_aggregation
                )
            ).strip().lower()
            if error_aggregation not in {"mean", "gated"}:
                raise ValueError(
                    "error_reference_aggregation must be 'mean' or 'gated'."
                )
            self.error_reference_aggregation = error_aggregation
            if error_aggregation == "gated":
                gate_hidden = int(config.get("error_reference_gate_hidden_dim", 64))
                gate_dropout = float(config.get("error_reference_gate_dropout", 0.10))
                self.error_reference_gate = nn.Sequential(
                    nn.Linear(self.attention_dim + 1, max(1, gate_hidden)),
                    nn.GELU(),
                    nn.Dropout(gate_dropout),
                    nn.Linear(max(1, gate_hidden), 1),
                )
            else:
                self.error_reference_gate = None

            error_fusion_mode = str(
                config.get("error_fusion_mode", self.fusion_mode)
            ).strip().lower()
            if error_fusion_mode not in {"mean", "gated"}:
                raise ValueError("error_fusion_mode must be 'mean' or 'gated'.")
            self.error_fusion_mode = error_fusion_mode
            if (
                self.error_prediction_mode == "fused"
                and error_fusion_mode == "gated"
            ):
                fusion_hidden = int(config.get("error_fusion_gate_hidden_dim", 64))
                fusion_dropout = float(config.get("error_fusion_gate_dropout", 0.10))
                self.error_fusion_gate = nn.Sequential(
                    nn.Linear(2 * self.attention_dim + 2, max(1, fusion_hidden)),
                    nn.GELU(),
                    nn.Dropout(fusion_dropout),
                    nn.Linear(max(1, fusion_hidden), 1),
                )
            else:
                self.error_fusion_gate = None
        else:
            self.absolute_error_head = None
            self.exemplar_error_head = None
            self.error_reference_aggregation = "mean"
            self.error_reference_gate = None
            self.error_fusion_mode = "mean"
            self.error_fusion_gate = None

    @staticmethod
    def _make_score_head(embed_dim: int, hidden_dim: int, dropout: float) -> nn.Module:
        if int(hidden_dim) > 0:
            return nn.Sequential(
                nn.Linear(embed_dim, int(hidden_dim)),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(int(hidden_dim), 1),
            )
        return nn.Linear(embed_dim, 1)

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2:
            raise ValueError(
                f"Expected clip features N x F, got {tuple(features.shape)}"
            )
        # Defensive guard: if a caller accidentally created reference features
        # inside torch.inference_mode(), make an ordinary tensor before the
        # trainable Linear projection has to save the input for backward.
        if hasattr(torch, "is_inference") and torch.is_inference(features):
            features = features.clone()
            if torch.is_inference(features):
                ordinary = torch.empty(
                    features.shape,
                    dtype=features.dtype,
                    device=features.device,
                )
                ordinary.copy_(features)
                features = ordinary
        tokens = self.token_projection(features).unsqueeze(0)  # 1,T,D
        if self.use_positional_encoding:
            tokens = tokens + _sinusoidal_encoding(
                tokens.shape[1], tokens.shape[2], tokens.device, tokens.dtype
            ).unsqueeze(0)
        return tokens

    def _pool(self, relation_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.pooling_mode == "mean":
            pooled = relation_tokens.mean(dim=1)
            weights = torch.full(
                (relation_tokens.shape[0], relation_tokens.shape[1]),
                1.0 / max(1, relation_tokens.shape[1]),
                device=relation_tokens.device,
                dtype=relation_tokens.dtype,
            )
            return pooled, weights
        return self.attentive_pool(relation_tokens)

    def _absolute_pool_tokens(
        self, target_tokens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.use_absolute_branch or self.absolute_pool is None:
            raise RuntimeError("Absolute branch is disabled.")
        if self.absolute_pooling_mode == "mean":
            pooled = target_tokens.mean(dim=1)
            weights = torch.full(
                (target_tokens.shape[0], target_tokens.shape[1]),
                1.0 / max(1, target_tokens.shape[1]),
                device=target_tokens.device,
                dtype=target_tokens.dtype,
            )
            return pooled, weights
        return self.absolute_pool(target_tokens)

    def _duration_embedding(
        self,
        duration_norm: Optional[torch.Tensor],
        target_tokens: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        if not self.use_duration_control:
            return None
        if self.duration_mlp is None:
            raise RuntimeError("Duration embedding module is unavailable.")
        if duration_norm is None:
            raise ValueError(
                "duration_control=True but a normalized duration was not provided."
            )
        duration = duration_norm.to(
            device=target_tokens.device,
            dtype=target_tokens.dtype,
        ).reshape(1, 1)
        return self.duration_mlp(duration)

    def _error_pool_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Paper-style temporal pooling for a video-level binary error."""
        if self.error_pooling_mode == "max":
            return torch.max(tokens, dim=1).values
        return torch.mean(tokens, dim=1)

    def forward(
        self,
        target_features: torch.Tensor,
        reference_features: Sequence[torch.Tensor],
        reference_scores_norm: torch.Tensor,
        target_duration_norm: Optional[torch.Tensor] = None,
        reference_durations_norm: Optional[torch.Tensor] = None,
        reference_error_targets: Optional[torch.Tensor] = None,
        return_details: bool = False,
    ):
        if len(reference_features) == 0:
            raise ValueError("The reference feature bank is empty.")
        if reference_scores_norm.numel() != len(reference_features):
            raise ValueError(
                "reference_scores_norm and reference_features have different lengths."
            )
        if self.use_duration_control:
            if reference_durations_norm is None:
                raise ValueError(
                    "duration_control=True but reference_durations_norm was not provided."
                )
            if reference_durations_norm.numel() != len(reference_features):
                raise ValueError(
                    "reference_durations_norm and reference_features have "
                    "different lengths."
                )
        if self.enable_error_prediction:
            if reference_error_targets is None:
                raise ValueError(
                    "Error prediction is enabled but reference_error_targets "
                    "was not provided."
                )
            if reference_error_targets.numel() != len(reference_features):
                raise ValueError(
                    "reference_error_targets and reference_features have "
                    "different lengths."
                )

        target_tokens = self.encode(target_features)
        target_duration_embedding = self._duration_embedding(
            target_duration_norm, target_tokens
        )

        # Absolute branch: direct target-video score.
        absolute_prediction: Optional[torch.Tensor] = None
        absolute_pooled: Optional[torch.Tensor] = None
        absolute_pool_weights: Optional[torch.Tensor] = None
        absolute_error_logit: Optional[torch.Tensor] = None
        absolute_error_pooled: Optional[torch.Tensor] = None
        if self.use_absolute_branch:
            absolute_pooled, absolute_pool_weights = self._absolute_pool_tokens(
                target_tokens
            )
            absolute_input = absolute_pooled
            if target_duration_embedding is not None:
                absolute_input = torch.cat(
                    [absolute_input, target_duration_embedding], dim=1
                )
            absolute_prediction = self.absolute_score_head(absolute_input).reshape(1)
            if self.enable_error_prediction:
                absolute_error_pooled = self._error_pool_tokens(target_tokens)
                absolute_error_logit = self.absolute_error_head(
                    absolute_error_pooled
                ).reshape(1)

        # Exemplar branch: target queries attend to each reference.
        per_reference_predictions: List[torch.Tensor] = []
        pooled_relations: List[torch.Tensor] = []
        per_reference_error_logits: List[torch.Tensor] = []
        pooled_error_relations: List[torch.Tensor] = []
        cross_weights: List[torch.Tensor] = []
        temporal_weights: List[torch.Tensor] = []

        for index, ref_features in enumerate(reference_features):
            reference_tokens = self.encode(ref_features)
            attended, attention_weights = self.cross_attention(
                query=target_tokens,
                key=reference_tokens,
                value=reference_tokens,
                need_weights=False,
            )
            relation_tokens = self.relation_norm(
                target_tokens + self.attention_dropout(attended)
            )
            pooled, pool_weights = self._pool(relation_tokens)
            relative_input = pooled
            if target_duration_embedding is not None:
                reference_duration_embedding = self._duration_embedding(
                    reference_durations_norm[index], target_tokens
                )
                duration_relation = (
                    target_duration_embedding - reference_duration_embedding
                )
                relative_input = torch.cat(
                    [relative_input, duration_relation], dim=1
                )
            delta = self.relative_score_head(relative_input).reshape(-1)
            prediction = delta + reference_scores_norm[index].reshape(1)

            if self.enable_error_prediction:
                error_pooled = self._error_pool_tokens(relation_tokens)
                error_input = error_pooled
                reference_error = reference_error_targets[index].to(
                    device=error_pooled.device,
                    dtype=error_pooled.dtype,
                ).reshape(1, 1)
                if self.error_use_reference_label:
                    centered_reference_error = 2.0 * reference_error - 1.0
                    error_input = torch.cat(
                        [error_input, centered_reference_error], dim=1
                    )
                error_logit = self.exemplar_error_head(error_input).reshape(1)
                per_reference_error_logits.append(error_logit)
                pooled_error_relations.append(error_pooled.squeeze(0))

            per_reference_predictions.append(prediction)
            pooled_relations.append(pooled.squeeze(0))
            if return_details:
                if attention_weights is not None:
                    cross_weights.append(attention_weights.detach())
                temporal_weights.append(pool_weights.detach())

        predictions = torch.cat(per_reference_predictions, dim=0)  # R
        pooled_stack = torch.stack(pooled_relations, dim=0)  # R,D

        if self.reference_aggregation == "mean":
            reference_weights = torch.full_like(
                predictions, 1.0 / max(1, predictions.numel())
            )
        else:
            gate_input = torch.cat(
                [pooled_stack, reference_scores_norm.reshape(-1, 1)], dim=1
            )
            gate_logits = self.reference_gate(gate_input).squeeze(-1)
            reference_weights = torch.softmax(gate_logits, dim=0)

        exemplar_prediction = torch.sum(reference_weights * predictions).reshape(1)
        exemplar_summary = torch.sum(
            reference_weights.reshape(-1, 1) * pooled_stack,
            dim=0,
            keepdim=True,
        )  # 1,D

        exemplar_error_logit: Optional[torch.Tensor] = None
        exemplar_error_summary: Optional[torch.Tensor] = None
        error_reference_weights: Optional[torch.Tensor] = None
        error_logits: Optional[torch.Tensor] = None
        if self.enable_error_prediction:
            error_logits = torch.cat(per_reference_error_logits, dim=0)
            error_relation_stack = torch.stack(pooled_error_relations, dim=0)
            centered_reference_errors = (
                2.0
                * reference_error_targets.to(
                    device=error_relation_stack.device,
                    dtype=error_relation_stack.dtype,
                ).reshape(-1, 1)
                - 1.0
            )
            if self.error_reference_aggregation == "mean":
                error_reference_weights = torch.full_like(
                    error_logits, 1.0 / max(1, error_logits.numel())
                )
            else:
                error_gate_input = torch.cat(
                    [error_relation_stack, centered_reference_errors], dim=1
                )
                error_gate_logits = self.error_reference_gate(
                    error_gate_input
                ).squeeze(-1)
                error_reference_weights = torch.softmax(error_gate_logits, dim=0)
            exemplar_error_logit = torch.sum(
                error_reference_weights * error_logits
            ).reshape(1)
            exemplar_error_summary = torch.sum(
                error_reference_weights.reshape(-1, 1) * error_relation_stack,
                dim=0,
                keepdim=True,
            )

        if self.prediction_mode == "exemplar_only":
            final_prediction = exemplar_prediction
            fusion_weight_absolute = torch.zeros_like(final_prediction)
        elif self.prediction_mode == "absolute_only":
            if absolute_prediction is None:
                raise RuntimeError("absolute_only requested but absolute branch is disabled.")
            final_prediction = absolute_prediction.reshape(1)
            fusion_weight_absolute = torch.ones_like(final_prediction)
        else:
            if absolute_prediction is None or absolute_pooled is None:
                raise RuntimeError("fused prediction requested but absolute branch is disabled.")
            if self.fusion_mode == "mean":
                fusion_weight_absolute = torch.full_like(exemplar_prediction, 0.5)
            else:
                fusion_input = torch.cat(
                    [
                        absolute_pooled.reshape(1, -1),
                        exemplar_summary.reshape(1, -1),
                        absolute_prediction.reshape(1, 1),
                        exemplar_prediction.reshape(1, 1),
                    ],
                    dim=1,
                )
                fusion_weight_absolute = torch.sigmoid(
                    self.fusion_gate(fusion_input)
                ).reshape(1)
            final_prediction = (
                fusion_weight_absolute * absolute_prediction.reshape(1)
                + (1.0 - fusion_weight_absolute) * exemplar_prediction.reshape(1)
            )

        error_logit: Optional[torch.Tensor] = None
        error_fusion_weight_absolute: Optional[torch.Tensor] = None
        if self.enable_error_prediction:
            if self.error_prediction_mode == "exemplar_only":
                error_logit = exemplar_error_logit
                error_fusion_weight_absolute = torch.zeros_like(error_logit)
            elif self.error_prediction_mode == "absolute_only":
                if absolute_error_logit is None:
                    raise RuntimeError(
                        "absolute_only error prediction requested but the "
                        "absolute branch is disabled."
                    )
                error_logit = absolute_error_logit
                error_fusion_weight_absolute = torch.ones_like(error_logit)
            else:
                if (
                    absolute_error_logit is None
                    or absolute_error_pooled is None
                    or exemplar_error_logit is None
                    or exemplar_error_summary is None
                ):
                    raise RuntimeError(
                        "Fused error prediction requires both error branches."
                    )
                if self.error_fusion_mode == "mean":
                    error_fusion_weight_absolute = torch.full_like(
                        exemplar_error_logit, 0.5
                    )
                else:
                    error_fusion_input = torch.cat(
                        [
                            absolute_error_pooled.reshape(1, -1),
                            exemplar_error_summary.reshape(1, -1),
                            absolute_error_logit.reshape(1, 1),
                            exemplar_error_logit.reshape(1, 1),
                        ],
                        dim=1,
                    )
                    error_fusion_weight_absolute = torch.sigmoid(
                        self.error_fusion_gate(error_fusion_input)
                    ).reshape(1)
                error_logit = (
                    error_fusion_weight_absolute * absolute_error_logit
                    + (1.0 - error_fusion_weight_absolute)
                    * exemplar_error_logit
                )

        if not return_details:
            return final_prediction
        return {
            "prediction": final_prediction,
            "absolute_prediction": absolute_prediction,
            "exemplar_prediction": exemplar_prediction,
            "fusion_weight_absolute": fusion_weight_absolute,
            "fusion_weight_exemplar": 1.0 - fusion_weight_absolute,
            "per_reference_predictions": predictions,
            "reference_weights": reference_weights,
            "pooled_relations": pooled_stack,
            "absolute_pooled": absolute_pooled,
            "exemplar_summary": exemplar_summary,
            "cross_attention_weights": cross_weights,
            "temporal_pooling_weights": temporal_weights,
            "absolute_pooling_weights": (
                absolute_pool_weights.detach()
                if absolute_pool_weights is not None and return_details
                else None
            ),
            "error_logit": error_logit,
            "absolute_error_logit": absolute_error_logit,
            "exemplar_error_logit": exemplar_error_logit,
            "per_reference_error_logits": error_logits,
            "error_reference_weights": error_reference_weights,
            "error_fusion_weight_absolute": error_fusion_weight_absolute,
            "error_fusion_weight_exemplar": (
                1.0 - error_fusion_weight_absolute
                if error_fusion_weight_absolute is not None
                else None
            ),
        }


class TrainableX3DStage4(nn.Module):
    """Selectable PyTorchVideo X3D backbone returning pre-classifier features."""

    def __init__(
        self,
        variant: str,
        pretrained: bool,
        hub_repo: str,
        force_reload: bool,
    ):
        super().__init__()
        self.variant = _normalize_x3d_variant(variant)
        self.model = torch.hub.load(
            hub_repo,
            self.variant,
            pretrained=pretrained,
            force_reload=force_reload,
        )
        blocks = getattr(self.model, "blocks", None)
        if blocks is None or len(blocks) < 6:
            raise RuntimeError(
                f"Unexpected {self.variant} structure: expected at least six blocks."
            )
        head = blocks[-1]
        projection = getattr(head, "proj", None)
        feature_dim = getattr(projection, "in_features", None)
        if feature_dim is None:
            weight = getattr(projection, "weight", None)
            if weight is not None and weight.ndim >= 2:
                feature_dim = int(weight.shape[1])
        if feature_dim is None:
            raise RuntimeError(
                f"Cannot determine the pre-classifier feature size for {self.variant}."
            )
        self.feature_dim = int(feature_dim)
        head.proj = nn.Identity()

    def configure_stage4_finetuning(self) -> dict:
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        for block in (self.model.blocks[-2], self.model.blocks[-1]):
            for parameter in block.parameters():
                parameter.requires_grad = True
        return {
            "variant": self.variant,
            "feature_dim": self.feature_dim,
            "trainable_stage": "stage4_and_head",
            "trainable_parameters": sum(
                parameter.numel()
                for parameter in self.model.parameters()
                if parameter.requires_grad
            ),
        }

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        features = self.model(clips)
        if features.ndim != 2:
            features = features.flatten(start_dim=1)
        if features.shape[1] != self.feature_dim:
            raise RuntimeError(
                f"{self.variant} returned feature shape {tuple(features.shape)}; "
                f"expected second dimension {self.feature_dim}."
            )
        return features


class X3DStage4MultiRefRegressor(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.backbone = TrainableX3DStage4(
            variant=str(config["x3d_variant"]),
            pretrained=bool(config.get("x3d_pretrained", True)),
            hub_repo=str(config.get("x3d_hub_repo", "facebookresearch/pytorchvideo")),
            force_reload=bool(config.get("x3d_force_reload", False)),
        )
        self.finetune_summary = self.backbone.configure_stage4_finetuning()
        self.head = MultiReferenceCrossAttentionHead(
            input_dim=self.backbone.feature_dim,
            config=config,
        )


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
        "ids": ids,
        "clip_counts": clip_counts,
    }


class LasanaX3DVideoDatasetWithDuration(LasanaX3DVideoDataset):
    """Fixed-K, full-span stratified clips plus normalized video duration."""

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
            self.config.get("augmentation_backend", "gpu")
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
            if backend == "gpu":
                # Keep uint8 data compact in host memory. prepare_clips()
                # performs the probability gate, temporally consistent GPU
                # augmentation, final crop, conversion, and normalization.
                clip = _center_crop_clip(
                    images,
                    int(self.config.get("frame_cache_size", 224)),
                )
            elif self.train and random.random() < augment_probability:
                if backend == "cpu":
                    frame_h, frame_w = images[0].shape[:2]
                    params = _clip_augmentation_parameters(
                        self.config, frame_h, frame_w, self.crop_size
                    )
                    clip = _apply_consistent_clip_augmentation(
                        images, params, self.crop_size
                    )
            else:
                clip = _center_crop_clip(images, self.crop_size)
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
        normalized_score = (record.score - self.score_mean) / self.score_std
        sample = {
            "clips": clips,
            "target": torch.tensor([normalized_score], dtype=torch.float32),
            "raw_target": torch.tensor([record.score], dtype=torch.float32),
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

        source_metadata = self.config.get(
            "duration_controlled_source_video_metadata", {}
        ).get(record.recording_id)
        if source_metadata is None:
            raise KeyError(
                f"Source-video timing is missing for {record.recording_id}."
            )
        duration_seconds = float(source_metadata["duration_seconds"])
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
        labels = self.config.get("error_labels_by_id", {})
        if record.recording_id not in labels:
            raise KeyError(
                f"No LASANA error label was loaded for {record.recording_id!r}."
            )
        sample["error_target"] = torch.tensor(
            [float(labels[record.recording_id])], dtype=torch.float32
        )
        return sample


def _configure_variable_duration_control(
    train_records: Sequence[LasanaRecord],
    val_records: Sequence[LasanaRecord],
    test_records: Sequence[LasanaRecord],
    config: dict,
) -> None:
    """Derive K at 2.5 Hz, then define one equal-size source-frame pool."""
    frames_per_clip = int(config["frames_per_clip"])
    candidate_stride = int(config.get("clip_candidate_stride_frames", 1))
    if frames_per_clip <= 0:
        raise ValueError("frames_per_clip must be positive.")
    if candidate_stride <= 0:
        raise ValueError("clip_candidate_stride_frames must be positive.")

    k_source_fps = float(
        config.get("duration_controlled_k_source_fps", 2.5)
    )
    if k_source_fps <= 0.0:
        raise ValueError("duration_controlled_k_source_fps must be positive.")

    records_by_id = {
        str(record.recording_id): record
        for record in (*train_records, *val_records, *test_records)
    }
    source_metadata_by_id = {
        recording_id: _probe_source_video(record)
        for recording_id, record in records_by_id.items()
    }

    train_counts: List[Tuple[int, str, int]] = []
    for record in train_records:
        reference_frame_count = _reference_grid_frame_count(
            source_metadata_by_id[str(record.recording_id)],
            k_source_fps,
        )
        num_clips = int(math.ceil(reference_frame_count / frames_per_clip))
        if num_clips <= 0:
            raise RuntimeError(f"No frames are available for {record.recording_id}.")
        train_counts.append(
            (num_clips, str(record.recording_id), reference_frame_count)
        )
    if not train_counts:
        raise ValueError("Official TRAIN records are empty; cannot derive fixed K.")

    median_reference_frames = float(np.median([item[2] for item in train_counts]))
    requested_fixed_k = int(config.get("duration_controlled_fixed_k", 0) or 0)
    existing_k_source = config.get("duration_controlled_k_source")
    fixed_k = (
        requested_fixed_k
        if requested_fixed_k > 0
        else int(math.ceil(median_reference_frames / frames_per_clip))
    )
    k_source = (
        str(existing_k_source)
        if requested_fixed_k > 0 and existing_k_source
        else (
            "explicit duration_controlled_fixed_k override"
            if requested_fixed_k > 0
            else (
                f"median {k_source_fps:g}-Hz-equivalent frame count across "
                "official TRAIN videos"
            )
        )
    )
    nearest_distance = min(
        abs(item[2] - median_reference_frames) for item in train_counts
    )
    source_records = sorted(
        recording_id for _, recording_id, num_frames in train_counts
        if abs(num_frames - median_reference_frames) == nearest_distance
    )

    resampled_frame_count = int(fixed_k * frames_per_clip)
    candidate_count = (
        1 + (resampled_frame_count - frames_per_clip) // candidate_stride
    )
    if candidate_count < fixed_k:
        raise RuntimeError(
            f"The resampled pool would provide only {candidate_count} valid "
            f"starts for K={fixed_k}. Reduce clip_candidate_stride_frames."
        )

    insufficient_videos: Dict[str, List[dict]] = {}
    for split_name, split_records in (
        ("train", train_records),
        ("validation", val_records),
        ("test", test_records),
    ):
        insufficient_records: List[dict] = []
        for record in split_records:
            source_frame_count = int(
                source_metadata_by_id[str(record.recording_id)][
                    "source_total_frames"
                ]
            )
            if source_frame_count < resampled_frame_count:
                insufficient_records.append(
                    {
                        "recording_id": str(record.recording_id),
                        "source_frame_count": source_frame_count,
                    }
                )
        insufficient_videos[split_name] = insufficient_records

    all_insufficient = [
        (split_name, item)
        for split_name, items in insufficient_videos.items()
        for item in items
    ]
    if all_insufficient:
        examples = ", ".join(
            f"{split}/{item['recording_id']} "
            f"({item['source_frame_count']} native frames)"
            for split, item in all_insufficient[:10]
        )
        raise RuntimeError(
            f"Fixed K={fixed_k} requires {resampled_frame_count} distinct source "
            f"frames, but {len(all_insufficient)} video(s) contain fewer: "
            f"{examples}. No source-frame repetition is permitted."
        )

    config["contiguous_duration_control"] = False
    config["variable_duration_control"] = True
    config["duration_controlled_fixed_k"] = int(fixed_k)
    config["duration_controlled_k_source"] = k_source
    config["duration_controlled_k_source_fps"] = k_source_fps
    config["duration_controlled_k_source_value_frames"] = median_reference_frames
    config["duration_controlled_k_source_recording_ids"] = source_records
    config["duration_controlled_frames_per_clip"] = frames_per_clip
    config["duration_controlled_candidate_stride_frames"] = candidate_stride
    config["duration_controlled_resampled_frames_per_video"] = (
        resampled_frame_count
    )
    config["duration_controlled_source_video_metadata"] = source_metadata_by_id
    config["duration_controlled_cache_strategy"] = (
        "uniformly select K*frames_per_clip distinct frames from the native "
        "source video before epoch-wise clip-start sampling"
    )
    config["duration_controlled_sampling_policy"] = (
        "one start per full-resampled-video temporal stratum; random for "
        "training targets and deterministic midpoint for evaluation and references"
    )
    config["duration_controlled_insufficient_videos"] = insufficient_videos
    print(
        "[VARIABLE DURATION CONTROL] "
        f"K={fixed_k} full-span clips/video; each source video is uniformly "
        f"resampled to {resampled_frame_count} distinct cached frames "
        f"({frames_per_clip}/clip). K source: {k_source}; official-TRAIN "
        f"median={median_reference_frames:g} frames at {k_source_fps:g} Hz. "
        "Training targets randomize one start per temporal stratum; validation, "
        "test, and references use stratum midpoints. Nearest median source "
        "record(s): "
        + ", ".join(source_records)
    )


def _duration_seconds_from_frame_dirs(
    records: Sequence[LasanaRecord],
    frame_dirs: Dict[str, str],
    config: dict,
) -> List[float]:
    source_metadata_by_id = config.get(
        "duration_controlled_source_video_metadata", {}
    )
    values: List[float] = []
    for record in records:
        metadata = source_metadata_by_id.get(str(record.recording_id))
        if metadata is None:
            metadata_path = Path(frame_dirs[record.recording_id]) / "metadata.json"
            if not metadata_path.exists():
                raise KeyError(
                    f"Duration metadata is missing for {record.recording_id}."
                )
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        values.append(float(metadata["duration_seconds"]))
    return values


def _make_grad_scaler(
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: str,
):
    """Use gradient scaling only for CUDA FP16 autocast."""
    dtype_name = str(amp_dtype).strip().lower()
    enabled = bool(
        amp_enabled
        and device.type == "cuda"
        and dtype_name not in {"bf16", "bfloat16"}
    )
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _total_regression_loss(
    details: dict,
    target: torch.Tensor,
    error_target: Optional[torch.Tensor],
    loss_fn: nn.Module,
    config: dict,
) -> torch.Tensor:
    """Score-regression and binary-error objectives for all active branches."""
    objective_mode = str(config.get("objective_mode", "joint")).strip().lower()
    if objective_mode not in {"joint", "regression_only", "error_only"}:
        raise ValueError(
            "objective_mode must be 'joint', 'regression_only', or 'error_only'."
        )

    total = details["prediction"].sum() * 0.0
    absolute_weight = float(config.get("absolute_aux_loss_weight", 0.0))
    exemplar_weight = float(config.get("exemplar_aux_loss_weight", 0.0))
    consistency_weight = float(config.get("consistency_loss_weight", 0.05))
    absolute_prediction = details.get("absolute_prediction")
    exemplar_prediction = details.get("exemplar_prediction")

    if objective_mode != "error_only":
        regression_total = loss_fn(details["prediction"], target)
        if absolute_weight > 0.0 and absolute_prediction is not None:
            regression_total = regression_total + absolute_weight * loss_fn(
                absolute_prediction, target
            )
        if exemplar_weight > 0.0 and exemplar_prediction is not None:
            regression_total = regression_total + exemplar_weight * loss_fn(
                exemplar_prediction, target
            )
        if (
            consistency_weight > 0.0
            and absolute_prediction is not None
            and exemplar_prediction is not None
        ):
            regression_total = regression_total + consistency_weight * torch.mean(
                (absolute_prediction - exemplar_prediction) ** 2
            )
        total = total + float(
            config.get("regression_loss_weight", 1.0)
        ) * regression_total

    if objective_mode != "regression_only":
        error_logit = details.get("error_logit")
        if error_target is None or error_logit is None:
            raise ValueError(
                "The selected objective requires an error target and active "
                "error-prediction heads."
            )
        error_target = error_target.to(
            device=error_logit.device, dtype=error_logit.dtype
        )
        pos_weight_value = float(config.get("error_pos_weight", 1.0))
        pos_weight = torch.tensor(
            [pos_weight_value], device=error_logit.device, dtype=error_logit.dtype
        )
        error_total = F.binary_cross_entropy_with_logits(
            error_logit, error_target, pos_weight=pos_weight
        )

        absolute_error_weight = float(
            config.get("absolute_error_aux_loss_weight", 0.0)
        )
        exemplar_error_weight = float(
            config.get("exemplar_error_aux_loss_weight", 0.0)
        )
        error_consistency_weight = float(
            config.get("error_consistency_loss_weight", 0.05)
        )
        absolute_error_logit = details.get("absolute_error_logit")
        exemplar_error_logit = details.get("exemplar_error_logit")
        if absolute_error_weight > 0.0 and absolute_error_logit is not None:
            error_total = error_total + absolute_error_weight * (
                F.binary_cross_entropy_with_logits(
                    absolute_error_logit, error_target, pos_weight=pos_weight
                )
            )
        if exemplar_error_weight > 0.0 and exemplar_error_logit is not None:
            error_total = error_total + exemplar_error_weight * (
                F.binary_cross_entropy_with_logits(
                    exemplar_error_logit, error_target, pos_weight=pos_weight
                )
            )
        if (
            error_consistency_weight > 0.0
            and absolute_error_logit is not None
            and exemplar_error_logit is not None
        ):
            error_total = error_total + error_consistency_weight * torch.mean(
                (
                    torch.sigmoid(absolute_error_logit)
                    - torch.sigmoid(exemplar_error_logit)
                ) ** 2
            )
        total = total + float(config.get("error_loss_weight", 0.25)) * error_total

    return total


def _extract_branch_details(details: dict) -> Dict[str, float]:
    values: Dict[str, float] = {}
    absolute_prediction = details.get("absolute_prediction")
    exemplar_prediction = details.get("exemplar_prediction")
    fusion_weight_absolute = details.get("fusion_weight_absolute")
    fusion_weight_exemplar = details.get("fusion_weight_exemplar")
    if absolute_prediction is not None:
        values["absolute_prediction_norm"] = float(
            absolute_prediction.detach().cpu().reshape(-1)[0].item()
        )
    else:
        values["absolute_prediction_norm"] = float("nan")
    if exemplar_prediction is not None:
        values["exemplar_prediction_norm"] = float(
            exemplar_prediction.detach().cpu().reshape(-1)[0].item()
        )
    else:
        values["exemplar_prediction_norm"] = float("nan")
    if fusion_weight_absolute is not None:
        values["fusion_weight_absolute"] = float(
            fusion_weight_absolute.detach().cpu().reshape(-1)[0].item()
        )
    else:
        values["fusion_weight_absolute"] = float("nan")
    if fusion_weight_exemplar is not None:
        values["fusion_weight_exemplar"] = float(
            fusion_weight_exemplar.detach().cpu().reshape(-1)[0].item()
        )
    else:
        values["fusion_weight_exemplar"] = float("nan")
    for key in (
        "error_logit",
        "absolute_error_logit",
        "exemplar_error_logit",
    ):
        value = details.get(key)
        scalar = (
            float(value.detach().cpu().reshape(-1)[0].item())
            if value is not None
            else float("nan")
        )
        values[key] = scalar
        probability_key = key.replace("logit", "probability")
        values[probability_key] = (
            float(1.0 / (1.0 + math.exp(-scalar)))
            if np.isfinite(scalar)
            else float("nan")
        )
    for key in (
        "error_fusion_weight_absolute",
        "error_fusion_weight_exemplar",
    ):
        value = details.get(key)
        values[key] = (
            float(value.detach().cpu().reshape(-1)[0].item())
            if value is not None
            else float("nan")
        )
    return values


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

        pred_raw = pred_norm * score_std + score_mean
        per_ref_raw = [value * score_std + score_mean for value in per_ref_norm]
        raw_target = float(batch["raw_target"].item())
        row = {
            "recording_id": batch["recording_id"],
            "split": batch["split"],
            "target": raw_target,
            "prediction": pred_raw,
            "normalized_prediction": pred_norm,
            "error_name": str(config.get("error_name", "")),
            "error_target": (
                float(error_target.reshape(-1)[0].item())
                if error_target is not None
                else float("nan")
            ),
            "error_probability": float(
                branch_details.get("error_probability", float("nan"))
            ),
            "error_prediction": int(
                float(branch_details.get("error_probability", float("nan")))
                >= float(config.get("error_threshold", 0.5))
            ) if np.isfinite(
                float(branch_details.get("error_probability", float("nan")))
            ) else -1,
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
        row["normalized_absolute_prediction"] = absolute_norm
        row["normalized_exemplar_prediction"] = exemplar_norm
        row["absolute_prediction"] = (
            absolute_norm * score_std + score_mean if np.isfinite(absolute_norm) else float("nan")
        )
        row["exemplar_prediction"] = (
            exemplar_norm * score_std + score_mean if np.isfinite(exemplar_norm) else float("nan")
        )
        row["fusion_weight_absolute"] = float(
            branch_details.get("fusion_weight_absolute", float("nan"))
        )
        row["fusion_weight_exemplar"] = float(
            branch_details.get("fusion_weight_exemplar", float("nan"))
        )
        for key in (
            "error_logit",
            "absolute_error_logit",
            "absolute_error_probability",
            "exemplar_error_logit",
            "exemplar_error_probability",
            "error_fusion_weight_absolute",
            "error_fusion_weight_exemplar",
        ):
            row[key] = float(branch_details.get(key, float("nan")))
        for index, (reference_id, reference_raw, pair_prediction, weight) in enumerate(
            zip(
                reference_bank["ids"],
                reference_bank["scores_raw"],
                per_ref_raw,
                ref_weights,
            ),
            1,
        ):
            row[f"reference_{index}_id"] = reference_id
            row[f"reference_{index}_score"] = float(reference_raw)
            row[f"reference_{index}_prediction"] = float(pair_prediction)
            row[f"reference_{index}_weight"] = float(weight)
            reference_errors = reference_bank.get("error_targets")
            if reference_errors is not None:
                row[f"reference_{index}_error"] = float(
                    reference_errors[index - 1].detach().cpu().item()
                )
        rows.append(row)
        losses.append(loss)
        _watchdog_touch(force=True)

    if not rows:
        raise RuntimeError("DataLoader produced no samples.")
    table = pd.DataFrame(rows)
    metrics = compute_metrics(table["target"], table["prediction"])
    metrics.update(
        compute_error_metrics(
            table["error_target"],
            table["error_probability"],
            threshold=float(config.get("error_threshold", 0.5)),
        )
    )
    return float(np.nanmean(losses)), metrics, table


# -----------------------------------------------------------------------------
# Robust checkpoints and evaluation
# -----------------------------------------------------------------------------


def _capture_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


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


def _restore_model_optimizer(
    checkpoint: dict,
    model: X3DStage4MultiRefRegressor,
    optimizer: Optional[torch.optim.Optimizer],
    load_optimizer: bool,
    restore_rng: bool,
) -> None:
    model.load_state_dict(checkpoint["model_state"], strict=True)
    if optimizer is not None and load_optimizer:
        optimizer_state = checkpoint.get("optimizer_state")
        if optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)
    if restore_rng:
        _restore_rng_state(checkpoint.get("rng_state"))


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
        "duration_controlled_k_source_fps",
        "duration_controlled_k_source_value_frames",
        "duration_controlled_k_source_recording_ids",
        "duration_controlled_frames_per_clip",
        "duration_controlled_candidate_stride_frames",
        "duration_controlled_resampled_frames_per_video",
        "duration_controlled_cache_strategy",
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
        f"{prefix} loss {loss:.4f} | CCC {metrics['ccc']:.3f} | "
        f"rho {metrics['spearman']:.3f} | MAE {metrics['mae']:.4f} | "
        f"error Acc {metrics.get('error_accuracy', float('nan')):.3f} | "
        f"error BAcc {metrics.get('error_balanced_accuracy', float('nan')):.3f}"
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
        config.get("prediction_mode", "absolute_only")
    ).strip().lower()
    prediction_mode = head_aliases.get(prediction_mode, prediction_mode)
    if prediction_mode not in {"absolute_only", "exemplar_only"}:
        raise ValueError(
            "This duration-control experiment has no fusion: prediction_mode "
            "must be 'absolute_only' or 'exemplar_only'."
        )
    config["prediction_mode"] = prediction_mode
    config["error_prediction_mode"] = prediction_mode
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

    error_labels, error_name = load_lasana_error_labels(
        root,
        task,
        annotation_dir=config.get("annotation_dir"),
    )
    missing_error_labels = [
        record.recording_id
        for record in records
        if record.recording_id not in error_labels
    ]
    if missing_error_labels:
        raise KeyError(
            f"Missing error labels for {len(missing_error_labels)} discovered "
            f"recordings. First: {missing_error_labels[:10]}"
        )
    config["error_labels_by_id"] = error_labels
    config["error_name"] = error_name
    configured_error_pooling = str(
        config.get("error_pooling_mode", "baseline")
    ).strip().lower()
    if configured_error_pooling in {"baseline", "paper", "auto"}:
        configured_error_pooling = LASANA_BASELINE_ERROR_POOLING[task]
    if configured_error_pooling not in {"mean", "max"}:
        raise ValueError(
            "error_pooling_mode must be 'baseline', 'mean', or 'max'."
        )
    config["error_pooling_mode"] = configured_error_pooling

    objective_mode = str(config.get("objective_mode", "joint")).strip().lower()
    if objective_mode not in {"joint", "regression_only", "error_only"}:
        raise ValueError(
            "objective_mode must be 'joint', 'regression_only', or 'error_only'."
        )
    config["objective_mode"] = objective_mode
    if objective_mode != "regression_only":
        config["enable_error_prediction"] = True
    elif "enable_error_prediction" not in config:
        config["enable_error_prediction"] = False

    training_error_values = np.asarray(
        [error_labels[record.recording_id] for record in train_records_all],
        dtype=np.float64,
    )
    requested_pos_weight = config.get("error_pos_weight", 1.0)
    if isinstance(requested_pos_weight, str):
        if requested_pos_weight.strip().lower() != "auto":
            raise ValueError("error_pos_weight must be numeric or 'auto'.")
        positives = int(np.sum(training_error_values == 1.0))
        negatives = int(np.sum(training_error_values == 0.0))
        if positives == 0:
            raise RuntimeError("Training split contains no positive error examples.")
        config["error_pos_weight"] = float(negatives / positives)
    else:
        config["error_pos_weight"] = float(requested_pos_weight)

    selection_metric = str(
        config.get(
            "selection_metric",
            "error_accuracy" if objective_mode == "error_only" else "ccc",
        )
    ).strip().lower()
    selection_aliases = {
        "accuracy": "error_accuracy",
        "balanced_accuracy": "error_balanced_accuracy",
        "bacc": "error_balanced_accuracy",
    }
    selection_metric = selection_aliases.get(selection_metric, selection_metric)
    if selection_metric not in {"ccc", "error_accuracy", "error_balanced_accuracy"}:
        raise ValueError(
            "selection_metric must be 'ccc', 'error_accuracy', or "
            "'error_balanced_accuracy'."
        )
    if (
        selection_metric.startswith("error_")
        and not bool(config.get("enable_error_prediction", True))
    ):
        raise ValueError(
            "An error-based selection_metric requires enable_error_prediction=True."
        )
    config["selection_metric"] = selection_metric

    score_mean = float(np.mean([r.score for r in train_records_all]))
    score_std = max(
        float(np.std([r.score for r in train_records_all], ddof=0)), 1e-8
    )

    # K must be known before the fixed-size frame pools are cached. Its source
    # remains the official-TRAIN median evaluated on the 2.5-Hz reference grid.
    _configure_variable_duration_control(
        train_records_all,
        val_records,
        test_records,
        config,
    )

    preset = str(config.get("preset_name", "native_100pct"))
    num_references = max(1, int(config.get("num_references", 3)))
    attention_dim = int(config.get("attention_dim", 128))
    attention_heads = int(config.get("attention_heads", 4))
    aggregation = str(config.get("reference_aggregation", "gated")).lower()
    prediction_mode = str(config.get("prediction_mode", "absolute_only")).lower()
    fusion_mode = str(config.get("fusion_mode", "gated")).lower()
    consistency_weight = float(config.get("consistency_loss_weight", 0.0))
    error_fusion_mode = str(config.get("error_fusion_mode", fusion_mode)).lower()
    duration_route = (
        "both" if bool(
            config.get(
                "duration_control",
                config.get("duration", config.get("use_duration_control", False)),
            )
        ) else "off"
    )
    x3d_variant = str(config["x3d_variant"])
    frames_per_clip = int(config["frames_per_clip"])
    fixed_k = int(config["duration_controlled_fixed_k"])
    k_source_fps = float(config["duration_controlled_k_source_fps"])
    k_source_fps_tag = f"{k_source_fps:g}".replace(".", "p")
    resampled_frames = int(
        config["duration_controlled_resampled_frames_per_video"]
    )
    sampling_name = (
        f"FULLSPAN_RESAMPLED_K{fixed_k}_F{frames_per_clip}_"
        f"N{resampled_frames}_KSRCFPS{k_source_fps_tag}"
    )
    method_name = (
        f"{x3d_variant.upper()}_Stage4_VariableDurationControl_LASANA_"
        f"{task}_{preset}_"
        f"R{num_references}_REF{config.get('reference_selection', 'top')}_"
        # f"A{attention_dim}_H{attention_heads}_AGG{aggregation}_"
        # f"P2048_PRED{prediction_mode}_NOFUSION_"
        # f"DUR{duration_route}_OBJ{objective_mode}_ERR{error_name}_"
        # f"EPOOL{configured_error_pooling}_"
        f"{sampling_name}_seed{seed}"
    )
    output_root = Path(
        config.get("output_root")
        or (Path(root) / "Results_X3D_Stage4_Variable_Duration_Control")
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
        "Duration input: "
        + (
            "training-standardized target duration in the absolute branch and "
            "target-minus-reference duration embedding in the exemplar branch"
            if duration_route == "both"
            else "disabled"
        )
    )
    split_error_summary = {}
    for split_name, split_records in (
        ("train", train_records_all),
        ("val", val_records),
        ("test", test_records),
    ):
        positives = int(
            sum(error_labels[record.recording_id] for record in split_records)
        )
        split_error_summary[split_name] = (
            positives, len(split_records) - positives
        )
    print(
        f"Error target: {error_name} | pooling={configured_error_pooling} | "
        f"objective={objective_mode} | selection={selection_metric} | "
        "duration excluded from error heads"
    )
    print(
        "Error positives/negatives: "
        + " | ".join(
            f"{name}={counts[0]}/{counts[1]}"
            for name, counts in split_error_summary.items()
        )
    )
    print(
        f"Device: {device} | score normalization TRAIN only: "
        f"mean={score_mean:.4f}, std={score_std:.4f}"
    )

    _watchdog_touch(force=True)
    frame_dirs = _cache_lasana_frame_grids_with_heartbeat(records, config)
    _watchdog_touch(force=True)
    print(
        "Sampling: uniform native-source frame resampling | "
        f"cached frames/video="
        f"{config['duration_controlled_resampled_frames_per_video']} | "
        f"frames/clip={config['frames_per_clip']} | "
        f"fixed K={config['duration_controlled_fixed_k']} | "
        f"K source={config['duration_controlled_k_source_fps']:g} Hz "
        "official-TRAIN median | training targets=random full-span strata | "
        "references/validation/test=deterministic full-span strata"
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
        train=True,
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
            f"{split_name:>5}: MAE={split_metrics['mae']:.4f} | "
            f"Spearman={split_metrics['spearman']:.4f} | "
            f"Pearson={split_metrics['pearson']:.4f} | "
            f"CCC={split_metrics['ccc']:.4f} | "
            f"Error accuracy={split_metrics['error_accuracy']:.4f} | "
            f"Error balanced accuracy="
            f"{split_metrics['error_balanced_accuracy']:.4f}"
        )

    predictions = pd.concat(final_tables, ignore_index=True)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    reference_table = pd.DataFrame(
        {
            "reference_id": final_reference_bank["ids"],
            "reference_score": final_reference_bank["scores_raw"],
            "reference_error": (
                final_reference_bank["error_targets"].detach().cpu().tolist()
                if final_reference_bank.get("error_targets") is not None
                else [float("nan")] * len(final_reference_bank["ids"])
            ),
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
        "score_mean_train": score_mean,
        "score_std_train": score_std,
        "parameters": parameters,
        "metrics": final_metrics,
        "config": config_for_output,
        "reference_bank": {
            "ids": final_reference_bank["ids"],
            "scores": final_reference_bank["scores_raw"],
            "errors": (
                final_reference_bank["error_targets"].detach().cpu().tolist()
                if final_reference_bank.get("error_targets") is not None
                else None
            ),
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
            "duration_used": bool(
                config.get(
                    "duration_control",
                    config.get(
                        "duration",
                        config.get("use_duration_control", False),
                    ),
                )
            ),
            "duration_route": duration_route,
            "objective_mode": objective_mode,
            "error_name": error_name,
            "error_pooling_mode": configured_error_pooling,
            "error_prediction_mode": config.get(
                "error_prediction_mode", config.get("prediction_mode", "absolute_only")
            ),
            "error_reference_aggregation": config.get(
                "error_reference_aggregation",
                config.get("reference_aggregation", "gated"),
            ),
            "error_fusion_used": False,
            "duration_used_by_error_heads": False,
        },
        "sampling": {
            "duration_controlled": True,
            "mode": "fixed_count_source_frame_resampling_full_span_stratified",
            "fixed_k": config.get("duration_controlled_fixed_k"),
            "k_source": config.get("duration_controlled_k_source"),
            "k_source_fps": config.get("duration_controlled_k_source_fps"),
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
            "resampled_frames_per_video": config.get(
                "duration_controlled_resampled_frames_per_video"
            ),
            "cache_strategy": config.get(
                "duration_controlled_cache_strategy"
            ),
            "training_selection": (
                "random start within each full-resampled-video stratum"
            ),
            "checkpoint_validation_selection": (
                "deterministic midpoint within each full-resampled-video stratum"
            ),
            "reference_selection": (
                "deterministic midpoint within each full-resampled-video stratum"
            ),
            "final_evaluation_selection": (
                "deterministic midpoint within each full-resampled-video stratum"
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


def _forward_watchdog_child_output(stream) -> None:
    """Relay child output to notebook and IDE consoles through the parent."""
    if stream is None:
        return
    try:
        while True:
            character = stream.read(1)
            if character == "":
                break
            sys.stdout.write(character)
            sys.stdout.flush()
    finally:
        stream.close()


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

def _probe_source_video(record: LasanaRecord) -> dict:
    """Return exact video timing by exhaustively counting valid frames."""
    capture = cv2.VideoCapture(record.video_path)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {record.video_path}")
    
    try:
        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        
        # Slow but 100% accurate: count frames by grabbing until physical EOF
        true_frame_count = 0
        while True:
            grabbed = capture.grab()
            if not grabbed:
                break
            true_frame_count += 1
            
    finally:
        capture.release()

    if not np.isfinite(source_fps) or source_fps <= 0.0:
        raise RuntimeError(
            f"Invalid source frame rate for {record.recording_id}: {source_fps}"
        )
    if true_frame_count <= 0:
        raise RuntimeError(
            f"Video {record.recording_id} contains no readable frames."
        )

    # Return keys perfectly match the original so _configure_variable_duration_control works without edits
    return {
        "source_fps": float(source_fps),
        "source_total_frames": int(true_frame_count),
        "duration_seconds": float(true_frame_count / source_fps),
    }

def _cache_one_fixed_count_frame_pool(
    record: LasanaRecord,
    config: dict,
) -> Path:
    """Uniformly cache exactly 4K unique native-source frames for one video."""
    output_dir = _fixed_count_frame_pool_dir(record, config)
    metadata_path = output_dir / "metadata.json"
    target_count = int(config["duration_controlled_resampled_frames_per_video"])
    output_size = int(config.get("frame_cache_size", 224))
    source_metadata_by_id = config.get(
        "duration_controlled_source_video_metadata", {}
    )
    if record.recording_id not in source_metadata_by_id:
        raise KeyError(
            f"Source-video metadata is missing for {record.recording_id}."
        )
        
    source_metadata = source_metadata_by_id[record.recording_id]
    true_source_frames = int(source_metadata["source_total_frames"])
    source_fps = float(source_metadata["source_fps"])
    
    if true_source_frames < target_count:
        raise RuntimeError(
            f"{record.recording_id} contains {true_source_frames} verified frames, "
            f"fewer than the {target_count} distinct frames required for K="
            f"{int(config['duration_controlled_fixed_k'])}."
        )

    reuse = bool(config.get("reuse_frame_grid", True))
    if reuse and metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            cached_files = list(output_dir.glob("*.jpg"))
            valid = (
                metadata.get("video_path") == record.video_path
                and int(metadata.get("source_total_frames", -1)) == true_source_frames
                and abs(float(metadata.get("source_fps", -1.0)) - source_fps) < 1e-6
                and int(metadata.get("resampled_frames", -1)) == target_count
                and int(metadata.get("output_size", -1)) == output_size
                and len(cached_files) == target_count
            )
            if valid:
                return output_dir
        except Exception:
            pass

    output_dir.mkdir(parents=True, exist_ok=True)
    for old_frame in output_dir.glob("*.jpg"):
        old_frame.unlink()

    # Generate mathematically perfect indices over the verified frame count
    source_indices = np.rint(
        np.linspace(
            0.0,
            float(true_source_frames - 1),
            num=target_count,
        )
    ).astype(np.int64)
    
    if np.unique(source_indices).size != target_count:
        raise RuntimeError(
            f"Uniform resampling produced repeated source indices for "
            f"{record.recording_id}."
        )

    capture = cv2.VideoCapture(record.video_path)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {record.video_path}")
        
    jpeg_quality = int(config.get("frame_jpeg_quality", 90))
    selected_position = 0
    current_frame_index = 0
    
    try:
        while selected_position < target_count:
            wanted_index = int(source_indices[selected_position])
            
            # Fast-forward to the wanted index using grab() for speed
            while current_frame_index < wanted_index:
                grabbed = capture.grab()
                if not grabbed:
                    raise RuntimeError(f"Unexpected EOF searching for verified frame {wanted_index} in {record.recording_id}")
                current_frame_index += 1
            
            # Now at the wanted frame, actually decode it using read()
            ok, bgr = capture.read()
            if not ok:
                raise RuntimeError(f"Failed to decode verified frame {wanted_index} in {record.recording_id}")
                
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image = _resize_short_side_center_crop(rgb, output_size)
            output_path = output_dir / f"{selected_position:06d}.jpg"
            bgr_output = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            written = cv2.imwrite(
                str(output_path),
                bgr_output,
                [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
            )
            if not written:
                raise RuntimeError(
                    f"Could not write cached frame: {output_path}"
                )
                
            selected_position += 1
            current_frame_index += 1 # read() automatically advances the stream by 1
    finally:
        capture.release()

    metadata = {
        "recording_id": record.recording_id,
        "video_path": record.video_path,
        "source_fps": source_fps,
        "source_total_frames": true_source_frames,
        "duration_seconds": float(source_metadata["duration_seconds"]),
        "k_source_fps": float(config["duration_controlled_k_source_fps"]),
        "fixed_k": int(config["duration_controlled_fixed_k"]),
        "frames_per_clip": int(config["frames_per_clip"]),
        "resampled_frames": target_count,
        "output_size": output_size,
        "source_indices": source_indices.tolist(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return output_dir

# Clear public entry point for this separate sampling experiment.
train_lasana_x3d_variable_duration_control = (
    train_lasana_x3d_multiref_attention
)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--watchdog-child":
        raise SystemExit(
            _watchdog_child_main(sys.argv[2], sys.argv[3], sys.argv[4])
        )
    raise SystemExit(
        "Import train_lasana_x3d_variable_duration_control from this "
        "module or use the supplied run script."
    )
