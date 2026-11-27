"""Full-video sampling (Sections 2.3.1 and 2.4-2.5).

Every recording is cut into four-frame clips on a 2.5-Hz grid, and the number
of clips grows with recording length. Training targets draw one random clip
start per temporal stratum each epoch; training references, validation and
test use deterministic midpoint starts (``train_sampling_policy``,
``reference_train_sampling_policy`` and ``eval_sampling_policy``). Training
references keep ``train=True`` so their spatial augmentation is refreshed each
epoch.

The model, references, optimization and checkpoint selection are shared with
the other experiments through :mod:`lasana_osat.trainer`; ``prediction_mode``
selects Direct Regression (``absolute_only``), Exemplar-Relative Regression
(``exemplar_only``) or Mean Fusion + Consistency (``fused``).
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from tqdm import tqdm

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
        sample["duration_seconds"] = torch.tensor(
            [duration_seconds], dtype=torch.float32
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
        prediction_mode = str(config.get("prediction_mode", "fused")).lower()
        return f"FullVideo_{task}_{prediction_mode}_seed{seed}"

    def default_output_root(self, root: str) -> Path:
        return Path(root) / "Results_FullVideo"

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
