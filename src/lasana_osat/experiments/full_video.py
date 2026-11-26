"""
Stage-4 X3D-XS absolute + exemplar fusion for LASANA score regression and
video-level error recognition.

This is Step 6 in the proposed experimental sequence:

    Stage-4 X3D-XS + absolute target branch + exemplar cross-attention fusion

There is no TCN. Each video is represented as a sequence of native X3D-XS
clip tokens. The original 2048-D pretrained X3D representation is retained,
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
* X3D-XS stem and residual stages 1-3 are frozen.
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
The supplied runner uses the native X3D-XS temporal input convention:
4 consecutive frames from a 2.5-Hz cached frame grid. Clip counts and sampling
ratios come directly from the runner configuration.
Clip-start policies can be configured independently of augmentation through
``train_sampling_policy``, ``reference_train_sampling_policy``, and
``eval_sampling_policy``. Each accepts ``random_stratified`` or
``deterministic_stratified``. Defaults are random for training targets and
deterministic for training references and evaluation. Training references keep
``train=True`` so their augmentation is refreshed each epoch.

Recovery
--------
The code keeps the robust behaviour of the Stage-4 direct-regression script:
atomic best/last checkpoints, epoch rollback, RNG restoration, loader timeout,
worker fallback, crash reports, evaluation-only recovery, and visible final
split progress.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from tqdm import tqdm

# Reuse the tested LASANA discovery/cache/dataset and robust loader utilities
# from Step 2. Keep both files in the same directory.
from lasana_osat.experiments.base import Experiment, require_x3d_xs
from lasana_osat.runtime import (
    _watchdog_touch,
)
from lasana_osat.core import (
    X3D_XS_SPEC,
    LasanaRecord,
    LasanaX3DVideoDataset,
    _apply_consistent_clip_augmentation,
    _center_crop_clip,
    _clip_augmentation_parameters,
    _clips_uint8_to_tensor,
    _read_cached_jpeg_rgb,
    _resolve_clip_count,
    _stratified_starts,
    cache_one_video_frame_grid,
    
)


VERSION = "2026-10-24-exaqa-watchdog-configurable-stratified-v4"


def _cache_lasana_frame_grids_with_heartbeat(
    records: Sequence[LasanaRecord],
    config: dict,
) -> Dict[str, str]:
    """Cache one recording at a time so cache progress is also observable."""
    output: Dict[str, str] = {}
    iterator = tqdm(records, desc="Caching LASANA X3D-XS frame grids")
    for record in iterator:
        _watchdog_touch(force=True)
        output[record.recording_id] = str(
            cache_one_video_frame_grid(record, config)
        )
        _watchdog_touch(force=True)
    return output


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


def _normalize_sampling_policy(value: object) -> str:
    policy = str(value).strip().lower()
    if policy not in {"random_stratified", "deterministic_stratified"}:
        raise ValueError(
            "sampling_policy must be 'random_stratified' or "
            "'deterministic_stratified'."
        )
    return policy


class LasanaX3DVideoDatasetWithDuration(LasanaX3DVideoDataset):
    """Full-video clips with clip-start selection independent of augmentation.

    ``train`` controls augmentation and the train/evaluation clip budget.
    ``sampling_policy`` controls whether starts within the strata are random
    or deterministic. In particular, augmented training references can use
    deterministic starts while keeping ``train=True``.
    """

    def __init__(
        self,
        records: Sequence[LasanaRecord],
        frame_dirs: Dict[str, str],
        score_mean: float,
        score_std: float,
        train: bool,
        config: dict,
        sampling_policy: Optional[str] = None,
    ):
        if sampling_policy is None:
            key = "train_sampling_policy" if train else "eval_sampling_policy"
            default = "random_stratified" if train else "deterministic_stratified"
            sampling_policy = config.get(key, default)
        self.sampling_policy = _normalize_sampling_policy(sampling_policy)
        super().__init__(
            records, frame_dirs, score_mean, score_std, train=train, config=config
        )

    def __getitem__(self, index: int) -> dict:
        backend = str(self.config.get("augmentation_backend", "cpu")).strip().lower()
        if backend not in {"cpu", "gpu"}:
            raise ValueError("augmentation_backend must be 'cpu' or 'gpu'.")

        record = self.records[index]
        files = self.frame_files[record.recording_id]
        count = _resolve_clip_count(len(files), self.train, self.config)
        starts = _stratified_starts(
            len(files) - self.frames_per_clip,
            count,
            randomize=self.sampling_policy == "random_stratified",
        )

        # Keep the shared dataset's preprocessing and clip-count rules; only
        # the random/deterministic choice above is independent of self.train.
        clip_arrays: List[np.ndarray] = []
        augment_probability = float(self.config.get("augmentation_probability", 0.9))
        for start in starts:
            images = [
                _read_cached_jpeg_rgb(files[int(start) + offset], self.config)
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
                    # CUDA augmentation remains in prepare_clips().
                    cache_size = int(
                        self.config.get("frame_cache_size", X3D_XS_SPEC["cache_size"])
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
            clips = _clips_uint8_to_tensor(clips_np)
        else:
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
            "augmentation_backend": backend,
            "sampling_policy": self.sampling_policy,
        }
        grid_fps = max(
            float(
                self.config.get(
                    "frame_grid_fps", X3D_XS_SPEC["grid_fps"]
                )
            ),
            1e-8,
        )
        duration_seconds = float(len(files) / grid_fps)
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


def _duration_seconds_from_frame_dirs(
    records: Sequence[LasanaRecord],
    frame_dirs: Dict[str, str],
    config: dict,
) -> List[float]:
    grid_fps = max(
        float(config.get("frame_grid_fps", X3D_XS_SPEC["grid_fps"])),
        1e-8,
    )
    values: List[float] = []
    for record in records:
        frame_dir = Path(frame_dirs[record.recording_id])
        num_frames = len(list(frame_dir.glob("*.jpg")))
        values.append(float(num_frames / grid_fps))
    return values


# -----------------------------------------------------------------------------
# Robust checkpoints and evaluation
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# Main training entry point
# -----------------------------------------------------------------------------


class FullVideoExperiment(Experiment):
    """Full-video sampling: clip count grows with recording length (Section 2.3.1)."""

    name = "full_video"
    version = VERSION
    default_ccc_smoothing = 0.5
    critical_config_keys = (
        "train_sampling_policy",
        "reference_train_sampling_policy",
        "eval_sampling_policy",
    )

    def _normalize_policies(self, config: dict) -> None:
        for key, default in (
            ("train_sampling_policy", "random_stratified"),
            ("reference_train_sampling_policy", "deterministic_stratified"),
            ("eval_sampling_policy", "deterministic_stratified"),
        ):
            config[key] = _normalize_sampling_policy(config.get(key, default))

    def configure(self, config: dict) -> None:
        require_x3d_xs(config)
        self._normalize_policies(config)

    def after_checkpoint_config(self, config: dict) -> None:
        self._normalize_policies(config)

    def method_name(self, config: dict, task: str, seed: int) -> str:
        duration_route = "both" if bool(
            config.get(
                "duration_control",
                config.get("duration", config.get("use_duration_control", False)),
            )
        ) else "off"
        prediction_mode = str(config.get("prediction_mode", "fused")).lower()
        fusion_mode = str(config.get("fusion_mode", "gated")).lower()
        return (
            f"ExAQA_{task}_{config['objective_mode']}_DUR{duration_route}_P2048_"
            f"PRED{prediction_mode}_FUSE{fusion_mode}_seed{seed}"
        )

    def default_output_root(self, root: str) -> Path:
        return Path(root) / "Results_X3D_XS_Stage4_AbsExemplar_Fusion"

    def prepare_frames(self, *, records, train_records_all, val_records, test_records, config):
        return _cache_lasana_frame_grids_with_heartbeat(records, config)

    def describe_sampling(self, config: dict):
        return [
            f"Sampling: native grid={config.get('frame_grid_fps', 2.5)} Hz | "
            f"train ratio={config.get('train_sample_ratio', 0.0)} | "
            f"eval ratio={config.get('eval_sample_ratio', 0.0)}",
            f"Clip-start policies: train targets={config['train_sampling_policy']} | "
            f"train references={config['reference_train_sampling_policy']} | "
            f"evaluation={config['eval_sampling_policy']}",
        ]

    def duration_seconds(self, records, frame_dirs, config):
        return _duration_seconds_from_frame_dirs(records, frame_dirs, config)

    def build_datasets(self, *, train_records, val_records, test_records, reference_records,
                       frame_dirs, score_mean, score_std, config) -> dict:
        def make(records, train, policy_key):
            return LasanaX3DVideoDatasetWithDuration(
                records, frame_dirs, score_mean, score_std,
                train=train, config=config, sampling_policy=config[policy_key],
            )

        val = make(val_records, False, "eval_sampling_policy")
        return {
            "train": make(train_records, True, "train_sampling_policy"),
            "val": val,
            "val_final": val,
            "test_final": make(test_records, False, "eval_sampling_policy"),
            # Training references keep train=True (augmentation) with their own
            # deterministic start policy; evaluation references are unaugmented.
            "reference_train": make(reference_records, True, "reference_train_sampling_policy"),
            "reference_eval": make(reference_records, False, "eval_sampling_policy"),
        }

    def sampling_summary(self, config: dict) -> dict:
        return {
            "mode": "full_video_stratified",
            "frame_grid_fps": config.get("frame_grid_fps", 2.5),
            "train_sample_ratio": config.get("train_sample_ratio"),
            "eval_sample_ratio": config.get("eval_sample_ratio"),
            "max_train_clips": config.get("max_train_clips"),
            "max_eval_clips": config.get("max_eval_clips"),
            "train_sampling_policy": config.get("train_sampling_policy"),
            "reference_train_sampling_policy": config.get("reference_train_sampling_policy"),
            "eval_sampling_policy": config.get("eval_sampling_policy"),
        }
