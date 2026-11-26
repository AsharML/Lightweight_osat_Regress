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

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from tqdm import tqdm

# Reuse the tested LASANA discovery/cache/dataset and robust loader utilities
# from Step 2. Keep both files in the same directory.
from lasana_osat.experiments.base import Experiment, require_x3d_xs
from lasana_osat.models import (
    X3D_VARIANT_SPECS,
    _normalize_x3d_variant,
)
from lasana_osat.runtime import (
    _watchdog_touch,
)
from lasana_osat.core import (
    LasanaRecord,
    LasanaX3DVideoDataset,
    _apply_consistent_clip_augmentation,
    _center_crop_clip,
    _clip_augmentation_parameters,
    _clips_uint8_to_tensor,
    _read_cached_jpeg_rgb,
)


VERSION = "2026-08-28-exaqa-fixed-k-source-resampling-gpu-aug-v3"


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


# Representative error targets used by the LASANA paper (one per task).

# The paper replaces global average pooling with global max pooling only for
# the two brief, localized error events below.


# -----------------------------------------------------------------------------
# Reference selection
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# Attention head: no TCN
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# Feature extraction, reference refresh, training, and prediction
# -----------------------------------------------------------------------------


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


# -----------------------------------------------------------------------------
# Robust checkpoints and evaluation
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# Main training entry point
# -----------------------------------------------------------------------------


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
            # Decoding every video can take longer than the hang-watchdog
            # timeout; report progress (rate-limited inside _watchdog_touch).
            _watchdog_touch()
            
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


_HEAD_ALIASES = {
    "absolute": "absolute_only",
    "abs_only": "absolute_only",
    "direct": "absolute_only",
    "exemplar": "exemplar_only",
    "relative": "exemplar_only",
    "reference": "exemplar_only",
}


def _single_head_config(config: dict, default_mode: str) -> None:
    """Fixed-count and residual models use one head: no fusion, consistency,
    auxiliary losses, or explicit duration input (Section 2.5.4)."""
    mode = str(config.get("prediction_mode", default_mode)).strip().lower()
    mode = _HEAD_ALIASES.get(mode, mode)
    if mode not in {"absolute_only", "exemplar_only"}:
        raise ValueError(
            "This experiment has no fusion: prediction_mode must be "
            "'absolute_only' or 'exemplar_only'."
        )
    config["prediction_mode"] = mode
    config["error_prediction_mode"] = mode
    for key in (
        "consistency_loss_weight",
        "error_consistency_loss_weight",
        "absolute_aux_loss_weight",
        "exemplar_aux_loss_weight",
        "absolute_error_aux_loss_weight",
        "exemplar_error_aux_loss_weight",
    ):
        config[key] = 0.0
    for key in (
        "duration_control",
        "duration",
        "use_duration_control",
        "contiguous_duration_control",
    ):
        config[key] = False
    config["variable_duration_control"] = True


FIXED_COUNT_CRITICAL_KEYS = (
    "x3d_variant",
    "sample_fps",
    "frames_per_clip",
    "clip_candidate_stride_frames",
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
    "augmentation_backend",
)


def build_fixed_count_datasets(dataset_cls, *, train_records, val_records, test_records,
                               reference_records, frame_dirs, score_mean, score_std,
                               config) -> dict:
    """Random stratum starts for training targets; deterministic stratum
    midpoints for references, validation, and test."""

    def make(records, train, policy, namespace):
        return dataset_cls(
            records, frame_dirs, score_mean, score_std, train=train, config=config,
            sampling_policy=policy, schedule_namespace=namespace,
        )

    det = "deterministic_stratified"
    return {
        "train": make(train_records, True, "random_stratified", "train-target"),
        "val": make(val_records, False, det, "validation"),
        "val_final": make(val_records, False, det, "final-validation"),
        "test_final": make(test_records, False, det, "final-test"),
        # Paper 2.7.1: training references are augmented at fixed starts.
        "reference_train": make(reference_records, True, det, "train-references"),
        "reference_eval": make(reference_records, False, det, "eval-references"),
    }


class FixedCountExperiment(Experiment):
    """Fixed-count sampling: K clips per recording within a task (Section 2.3.2)."""

    name = "fixed_count"
    version = VERSION
    default_ccc_smoothing = 0.5
    critical_config_keys = FIXED_COUNT_CRITICAL_KEYS

    def configure(self, config: dict) -> None:
        require_x3d_xs(config)
        _configure_x3d_sampling(config)
        _single_head_config(config, "absolute_only")

    def after_checkpoint_config(self, config: dict) -> None:
        require_x3d_xs(config)
        _configure_x3d_sampling(config)

    def before_output(self, config, train_records_all, val_records, test_records) -> None:
        # K comes from the official TRAIN split before references are set aside.
        _configure_variable_duration_control(
            train_records_all, val_records, test_records, config
        )

    def method_name(self, config: dict, task: str, seed: int) -> str:
        k_source_fps_tag = (
            f"{float(config['duration_controlled_k_source_fps']):g}".replace(".", "p")
        )
        sampling_name = (
            f"FULLSPAN_RESAMPLED_K{int(config['duration_controlled_fixed_k'])}_"
            f"F{int(config['frames_per_clip'])}_"
            f"N{int(config['duration_controlled_resampled_frames_per_video'])}_"
            f"KSRCFPS{k_source_fps_tag}"
        )
        return (
            f"{str(config['x3d_variant']).upper()}_Stage4_VariableDurationControl_LASANA_"
            f"{task}_{config.get('preset_name', 'native_100pct')}_"
            f"R{max(1, int(config.get('num_references', 3)))}_"
            f"REF{config.get('reference_selection', 'top')}_{sampling_name}_seed{seed}"
        )

    def default_output_root(self, root: str) -> Path:
        return Path(root) / "Results_X3D_Stage4_Variable_Duration_Control"

    def prepare_frames(self, *, records, train_records_all, val_records, test_records, config):
        return _cache_lasana_frame_grids_with_heartbeat(records, config)

    def describe_sampling(self, config: dict):
        return [
            "Sampling: uniform native-source frame resampling | "
            f"cached frames/video={config['duration_controlled_resampled_frames_per_video']} | "
            f"frames/clip={config['frames_per_clip']} | "
            f"fixed K={config['duration_controlled_fixed_k']} | "
            f"K source={config['duration_controlled_k_source_fps']:g} Hz "
            "official-TRAIN median | training targets=random full-span strata | "
            "references/validation/test=deterministic full-span strata"
        ]

    def duration_seconds(self, records, frame_dirs, config):
        return _duration_seconds_from_frame_dirs(records, frame_dirs, config)

    def build_datasets(self, **kwargs) -> dict:
        return build_fixed_count_datasets(LasanaX3DVideoDatasetWithDuration, **kwargs)

    def on_train_epoch(self, datasets: dict, epoch: int) -> None:
        datasets["train"].set_epoch(epoch - 1)

    def on_validation(self, datasets: dict, epoch: int, eval_every: int) -> None:
        datasets["val"].set_epoch((epoch - 1) // eval_every)

    def sampling_summary(self, config: dict) -> dict:
        stratum = "deterministic midpoint within each full-resampled-video stratum"
        return {
            "duration_controlled": True,
            "mode": "fixed_count_source_frame_resampling_full_span_stratified",
            "fixed_k": config.get("duration_controlled_fixed_k"),
            "k_source": config.get("duration_controlled_k_source"),
            "k_source_fps": config.get("duration_controlled_k_source_fps"),
            "k_source_value_frames": config.get("duration_controlled_k_source_value_frames"),
            "k_source_recording_ids": config.get("duration_controlled_k_source_recording_ids", []),
            "frames_per_clip": config.get("duration_controlled_frames_per_clip"),
            "candidate_stride_frames": config.get("duration_controlled_candidate_stride_frames"),
            "resampled_frames_per_video": config.get("duration_controlled_resampled_frames_per_video"),
            "cache_strategy": config.get("duration_controlled_cache_strategy"),
            "training_selection": "random start within each full-resampled-video stratum",
            "checkpoint_validation_selection": stratum,
            "reference_selection": stratum,
            "final_evaluation_selection": stratum,
            "insufficient_videos": config.get("duration_controlled_insufficient_videos", {}),
        }
