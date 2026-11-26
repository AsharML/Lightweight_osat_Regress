
"""
Stage-4 partial-fine-tuning X3D-XS direct-regression baseline for LASANA.

Purpose
-------
This is a clean direct-regression control for the proposed multi-reference
models. It fine-tunes a Kinetics-pretrained X3D-XS clip encoder directly on
LASANA and predicts one video-level GRS score by averaging clip features and
passing the result through a compact MLP.

Architecture
------------
LASANA RGB video
  -> model-native X3D-XS clips (4 frames at an effective 2.5 Hz)
  -> Kinetics-pretrained X3D-XS with only Stage 4 and the X3D head trainable
  -> temporal average of 2048-D clip features
  -> compact MLP: 2048 -> 256 -> 1
  -> video-level GRS score

The code preserves the official LASANA participant-separated train/validation/
test splits. Checkpoint selection uses validation CCC only; the official test
set is evaluated after the best validation checkpoint is restored.

Efficiency notes
----------------
* A one-time 2.5-Hz JPEG frame-grid cache is created from each raw video. The
  cached square is intentionally larger than the final X3D crop so that a new
  spatial crop and colour jitter can be sampled on every training pass. This
  avoids decoding complete MKV videos on every epoch while retaining useful
  pixel-level augmentation.
* Each optimization batch represents one video. When a video contains more
  clips than fit in GPU memory, an exact two-pass feature-gradient strategy is
  used: the video-level head gradient is first computed with detached clip
  features, then propagated through X3D in clip micro-batches.
* The default "quick" settings use a fixed number of clips per video. A
  LASANA-style 75%-coverage configuration is available from the run script.

Dependencies
------------
Python, PyTorch, OpenCV, NumPy, pandas, SciPy, tqdm, and internet access once
for the official PyTorchVideo X3D-XS checkpoint (unless already cached).
"""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import random
import time
import traceback
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

LASANA_TASKS = {
    "pegtransfer": "PegTransfer",
    "peg_transfer": "PegTransfer",
    "peg transfer": "PegTransfer",
    "circlecutting": "CircleCutting",
    "circle_cutting": "CircleCutting",
    "circle cutting": "CircleCutting",
    "balloonresection": "BalloonResection",
    "balloon_resection": "BalloonResection",
    "balloon resection": "BalloonResection",
    "sutureandknot": "SutureAndKnot",
    "suture_and_knot": "SutureAndKnot",
    "suture & knot": "SutureAndKnot",
    "suture and knot": "SutureAndKnot",
}

# Official PyTorchVideo X3D-XS model-zoo sampling convention.
X3D_XS_SPEC = {
    "variant": "x3d_xs",
    "label": "X3D-XS",
    "num_frames": 4,
    "sampling_rate": 12,
    "kinetics_fps": 30.0,
    "grid_fps": 30.0 / 12.0,  # 2.5 model input frames per second
    "cache_size": 224,
    "crop_size": 182,
    "feature_dim": 2048,
}

TASK_DEFAULT_LR = {
    "PegTransfer": 3e-5,
    "BalloonResection": 3e-5,
    "SutureAndKnot": 5e-5,
    "CircleCutting": 3e-5,
}


def canonical_lasana_task(task: str) -> str:
    value = str(task).strip()
    if value in set(LASANA_TASKS.values()):
        return value
    key = value.lower().replace("-", "_")
    if key in LASANA_TASKS:
        return LASANA_TASKS[key]
    compact = key.replace("_", "")
    if compact in LASANA_TASKS:
        return LASANA_TASKS[compact]
    raise ValueError(
        f"Unsupported LASANA task {task!r}. Use PegTransfer, CircleCutting, "
        "BalloonResection, or SutureAndKnot."
    )


def set_reproducible_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


def _find_column(df: pd.DataFrame, candidates: Sequence[str]) -> str:
    lookup = {str(c).strip().lower(): str(c) for c in df.columns}
    for candidate in candidates:
        key = candidate.strip().lower()
        if key in lookup:
            return lookup[key]
    raise KeyError(
        f"None of columns {list(candidates)} found. Available columns: {list(df.columns)}"
    )


@dataclass(frozen=True)
class LasanaRecord:
    task: str
    recording_id: str
    split: str
    video_path: str
    score: float


def discover_lasana_records(
    lasana_root: str,
    task: str,
    camera: str = "left",
    annotation_dir: Optional[str] = None,
    require_all_videos: bool = True,
) -> List[LasanaRecord]:
    task = canonical_lasana_task(task)
    camera = str(camera).strip().lower()
    if camera not in {"left", "right"}:
        raise ValueError("camera must be 'left' or 'right'.")

    root = Path(lasana_root)
    ann_dir = Path(annotation_dir) if annotation_dir else root / "Annotation"
    annotation_path = ann_dir / f"{task}.csv"
    split_path = ann_dir / f"{task}_split.csv"
    video_dir = root / task / camera

    if not annotation_path.exists():
        raise FileNotFoundError(f"Annotation file not found: {annotation_path}")
    if not split_path.exists():
        raise FileNotFoundError(f"Split file not found: {split_path}")
    if not video_dir.exists():
        raise FileNotFoundError(f"Video directory not found: {video_dir}")

    ann = pd.read_csv(annotation_path, sep=";")
    split = pd.read_csv(split_path, sep=";")

    ann_id = _find_column(ann, ["id", "recording_id", "video_id", "video"])
    score_col = _find_column(ann, ["GRS", "grs", "score", "rating"])
    split_id = _find_column(split, ["id", "recording_id", "video_id", "video"])
    split_col = _find_column(split, ["split", "set", "partition"])

    ann = ann[[ann_id, score_col]].copy()
    split = split[[split_id, split_col]].copy()
    ann.columns = ["recording_id", "score"]
    split.columns = ["recording_id", "split"]
    ann["recording_id"] = ann["recording_id"].astype(str).str.strip()
    split["recording_id"] = split["recording_id"].astype(str).str.strip()
    split["split"] = split["split"].astype(str).str.strip().str.lower()
    split["split"] = split["split"].replace(
        {"validation": "val", "valid": "val", "dev": "val"}
    )

    merged = ann.merge(split, on="recording_id", how="inner", validate="one_to_one")
    merged = merged[merged["split"].isin({"train", "val", "test"})]

    records: List[LasanaRecord] = []
    missing: List[str] = []
    for row in merged.itertuples(index=False):
        rid = str(row.recording_id)
        score = float(row.score)
        if not np.isfinite(score):
            continue
        split_value = str(row.split).strip().lower()
        if split_value in {"validation", "valid", "dev"}:
            split_value = "val"
        if split_value not in {"train", "val", "test"}:
            raise ValueError(f"Unexpected LASANA split {split_value!r} for {rid!r}")
        candidates = [
            video_dir / f"{rid}.mkv",
            video_dir / f"{rid}.MKV",
            video_dir / f"{rid}.mp4",
            video_dir / f"{rid}.avi",
            video_dir / rid,
        ]
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            missing.append(rid)
            continue
        records.append(
            LasanaRecord(
                task=task,
                recording_id=rid,
                split=split_value,
                video_path=str(path),
                score=score,
            )
        )

    if missing and require_all_videos:
        preview = ", ".join(missing[:10])
        raise FileNotFoundError(
            f"Missing {len(missing)} {camera}-camera videos in {video_dir}. First: {preview}"
        )
    if not records:
        raise RuntimeError(f"No usable LASANA records found for {task}.")
    return records


# -----------------------------------------------------------------------------
# One-time model-rate frame-grid cache
# -----------------------------------------------------------------------------


def _resize_short_side_center_crop(rgb: np.ndarray, output_size: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = float(output_size) / float(min(h, w))
    new_h = max(output_size, int(round(h * scale)))
    new_w = max(output_size, int(round(w * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=interpolation)
    top = max(0, (new_h - output_size) // 2)
    left = max(0, (new_w - output_size) // 2)
    crop = resized[top : top + output_size, left : left + output_size]
    if crop.shape[:2] != (output_size, output_size):
        crop = cv2.resize(crop, (output_size, output_size), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(crop)


def _frame_cache_dir(root: str, task: str, camera: str, recording_id: str, config: dict) -> Path:
    grid_fps = float(config.get("frame_grid_fps", X3D_XS_SPEC["grid_fps"]))
    size = int(config.get("frame_cache_size", X3D_XS_SPEC["cache_size"]))
    tag = f"x3d_xs_grid_{grid_fps:g}fps_{size}px"
    base = Path(config.get("frame_cache_root") or (Path(root) / "FrameGridCache"))
    return base / task / camera / tag / recording_id


def cache_one_video_frame_grid(record: LasanaRecord, config: dict) -> Path:
    out_dir = _frame_cache_dir(
        config["lasana_root"], record.task, str(config.get("camera", "left")), record.recording_id, config
    )
    metadata_path = out_dir / "metadata.json"
    reuse = bool(config.get("reuse_frame_grid", True))
    grid_fps = float(config.get("frame_grid_fps", X3D_XS_SPEC["grid_fps"]))
    output_size = int(config.get("frame_cache_size", X3D_XS_SPEC["cache_size"]))

    if reuse and metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            saved = int(metadata.get("saved_frames", 0))
            valid = (
                abs(float(metadata.get("grid_fps", -1.0)) - grid_fps) < 1e-6
                and int(metadata.get("output_size", -1)) == output_size
                and saved >= X3D_XS_SPEC["num_frames"]
                and len(list(out_dir.glob("*.jpg"))) >= saved
            )
            if valid:
                return out_dir
        except Exception:
            pass

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()

    cap = cv2.VideoCapture(record.video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {record.video_path}")
    source_fps = float(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(source_fps) or source_fps <= 0:
        source_fps = 20.0
    duration = total_frames / source_fps if total_frames > 0 else 0.0

    target_times = np.arange(0.0, max(duration, 1.0 / grid_fps), 1.0 / grid_fps)
    target_indices = np.unique(
        np.clip(np.rint(target_times * source_fps).astype(np.int64), 0, max(total_frames - 1, 0))
    )
    target_set = set(int(v) for v in target_indices.tolist())
    maximum = int(target_indices[-1]) if len(target_indices) else 0

    frame_idx = 0
    saved = 0
    last_image: Optional[np.ndarray] = None
    jpeg_quality = int(config.get("frame_jpeg_quality", 90))
    while frame_idx <= maximum:
        ok, bgr = cap.read()
        if not ok:
            break
        if frame_idx in target_set:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image = _resize_short_side_center_crop(rgb, output_size)
            bgr_out = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            path = out_dir / f"{saved:06d}.jpg"
            if not cv2.imwrite(str(path), bgr_out, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]):
                raise RuntimeError(f"Could not write cached frame: {path}")
            last_image = image
            saved += 1
        frame_idx += 1
    cap.release()

    # Very short/corrupt videos are padded to one valid X3D clip.
    if saved > 0 and saved < int(X3D_XS_SPEC["num_frames"]):
        assert last_image is not None
        bgr_out = cv2.cvtColor(last_image, cv2.COLOR_RGB2BGR)
        while saved < int(X3D_XS_SPEC["num_frames"]):
            path = out_dir / f"{saved:06d}.jpg"
            cv2.imwrite(str(path), bgr_out, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            saved += 1
    if saved == 0:
        raise RuntimeError(f"No frames could be cached from {record.video_path}")

    metadata = {
        "recording_id": record.recording_id,
        "video_path": record.video_path,
        "source_fps": source_fps,
        "source_total_frames": total_frames,
        "duration_seconds": duration,
        "grid_fps": grid_fps,
        "output_size": output_size,
        "saved_frames": saved,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out_dir


def cache_lasana_frame_grids(records: Sequence[LasanaRecord], config: dict) -> Dict[str, str]:
    output: Dict[str, str] = {}
    for record in tqdm(records, desc="Caching LASANA X3D-XS frame grids"):
        output[record.recording_id] = str(cache_one_video_frame_grid(record, config))
    return output


# -----------------------------------------------------------------------------
# Dynamic clip sampling and consistent clip augmentation
# -----------------------------------------------------------------------------


def _stratified_starts(max_start: int, count: int, randomize: bool) -> np.ndarray:
    count = max(1, int(count))
    if max_start <= 0:
        return np.zeros(count, dtype=np.int64)
    edges = np.linspace(0, max_start + 1, count + 1)
    starts: List[int] = []
    for i in range(count):
        lo = int(math.floor(edges[i]))
        hi = max(lo + 1, int(math.floor(edges[i + 1])))
        hi = min(hi, max_start + 1)
        if randomize:
            value = np.random.randint(lo, hi) if hi > lo else lo
        else:
            value = int(round((lo + max(lo, hi - 1)) / 2.0))
        starts.append(min(max_start, max(0, value)))
    return np.asarray(starts, dtype=np.int64)


def _resolve_clip_count(num_grid_frames: int, train: bool, config: dict) -> int:
    frames_per_clip = int(X3D_XS_SPEC["num_frames"])
    duration = num_grid_frames / float(config.get("frame_grid_fps", X3D_XS_SPEC["grid_fps"]))
    nominal_clip_duration = frames_per_clip / float(
        config.get("frame_grid_fps", X3D_XS_SPEC["grid_fps"])
    )

    if train:
        fixed = int(config.get("train_clips_per_video", 8))
        ratio = float(config.get("train_sample_ratio", 0.0))
        maximum = int(config.get("max_train_clips", 0))
    else:
        fixed = int(config.get("eval_clips_per_video", 16))
        ratio = float(config.get("eval_sample_ratio", 0.0))
        maximum = int(config.get("max_eval_clips", 0))

    if ratio > 0:
        count = int(math.ceil(max(nominal_clip_duration, duration * ratio) / nominal_clip_duration))
    else:
        count = max(1, fixed)
    if maximum > 0:
        count = min(count, maximum)
    return max(1, count)


def _clip_augmentation_parameters(
    config: dict, frame_height: int, frame_width: int, crop_size: int
) -> dict:
    """Sample one transform and reuse it for every frame in a clip.

    The random crop is sampled from the larger cached image. Keeping crop
    coordinates in this shared parameter dictionary prevents frame-to-frame
    spatial flicker.
    """
    max_top = max(0, int(frame_height) - int(crop_size))
    max_left = max(0, int(frame_width) - int(crop_size))
    random_crop = bool(config.get("augmentation_random_crop", True))
    crop_top = random.randint(0, max_top) if random_crop and max_top > 0 else max_top // 2
    crop_left = random.randint(0, max_left) if random_crop and max_left > 0 else max_left // 2

    return {
        "flip": random.random() < float(config.get("augmentation_flip_probability", 0.5)),
        "angle": random.uniform(
            -float(config.get("augmentation_rotation_degrees", 5.0)),
            float(config.get("augmentation_rotation_degrees", 5.0)),
        ),
        "scale": random.uniform(
            float(config.get("augmentation_scale_min", 0.95)),
            float(config.get("augmentation_scale_max", 1.05)),
        ),
        "tx": random.uniform(
            -float(config.get("augmentation_translate_pixels", 12.0)),
            float(config.get("augmentation_translate_pixels", 12.0)),
        ),
        "ty": random.uniform(
            -float(config.get("augmentation_translate_pixels", 12.0)),
            float(config.get("augmentation_translate_pixels", 12.0)),
        ),
        "brightness": random.uniform(
            float(config.get("augmentation_brightness_min", 0.8)),
            float(config.get("augmentation_brightness_max", 1.2)),
        ),
        "contrast": random.uniform(
            float(config.get("augmentation_contrast_min", 0.8)),
            float(config.get("augmentation_contrast_max", 1.2)),
        ),
        "saturation": random.uniform(
            float(config.get("augmentation_saturation_min", 0.8)),
            float(config.get("augmentation_saturation_max", 1.2)),
        ),
        "crop_top": crop_top,
        "crop_left": crop_left,
    }


def _apply_consistent_clip_augmentation(
    frames: Sequence[np.ndarray], params: dict, crop_size: int
) -> np.ndarray:
    augmented: List[np.ndarray] = []
    for rgb in frames:
        image = rgb
        if params["flip"]:
            image = np.ascontiguousarray(image[:, ::-1])
        h, w = image.shape[:2]
        matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), params["angle"], params["scale"])
        matrix[0, 2] += params["tx"]
        matrix[1, 2] += params["ty"]
        image = cv2.warpAffine(
            image,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        image = image.astype(np.float32)
        mean = image.mean(axis=(0, 1), keepdims=True)
        image = (image - mean) * params["contrast"] + mean
        image *= params["brightness"]
        hsv = cv2.cvtColor(np.clip(image, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        hsv = hsv.astype(np.float32)
        hsv[..., 1] *= params["saturation"]
        image = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)
        top = min(max(0, int(params["crop_top"])), max(0, h - crop_size))
        left = min(max(0, int(params["crop_left"])), max(0, w - crop_size))
        image = image[top : top + crop_size, left : left + crop_size]
        if image.shape[:2] != (crop_size, crop_size):
            image = cv2.resize(image, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
        augmented.append(np.ascontiguousarray(image))
    return np.stack(augmented, axis=0)

def _apply_consistent_gpu_augmentation(
    clips: torch.Tensor,
    config: dict,
    training: bool,
) -> torch.Tensor:
    """
    Prepare raw GPU clips for X3D.

    Input
    -----
    clips:
        [N, C, T, H, W], preferably torch.uint8, on CUDA.

    Output
    ------
    [N, C, T, crop_size, crop_size], normalized float tensor.

    One randomly sampled transform is applied consistently to every
    frame within a clip.
    """
    if clips.ndim != 5:
        raise ValueError(
            f"Expected [N,C,T,H,W], received {tuple(clips.shape)}."
        )

    crop_size = int(config.get("crop_size", 182))
    augmentation_probability = float(
        config.get("augmentation_probability", 0.90)
    )

    # uint8 [0,255] -> float [0,1]
    if clips.dtype == torch.uint8:
        clips = clips.float().div_(255.0)
    else:
        clips = clips.float()

    prepared_clips = []

    for clip_index in range(clips.shape[0]):
        # [C,T,H,W] -> [T,C,H,W]
        frames = clips[clip_index].permute(1, 0, 2, 3)

        apply_augmentation = (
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
            angle = (
                torch.empty((), device=clips.device)
                .uniform_(-rotation, rotation)
                .item()
            )

            scale = (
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

            # The same affine parameters are applied to all T frames.
            frames = TF.affine(
                frames,
                angle=angle,
                translate=[translate_x, translate_y],
                scale=scale,
                shear=[0.0, 0.0],
                interpolation=InterpolationMode.BILINEAR,
                fill=0.0,
            )

            brightness = (
                torch.empty((), device=clips.device)
                .uniform_(
                    float(config.get("augmentation_brightness_min", 0.80)),
                    float(config.get("augmentation_brightness_max", 1.20)),
                )
                .item()
            )
            contrast = (
                torch.empty((), device=clips.device)
                .uniform_(
                    float(config.get("augmentation_contrast_min", 0.80)),
                    float(config.get("augmentation_contrast_max", 1.20)),
                )
                .item()
            )
            saturation = (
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
            # Deterministic center crop for validation/test and
            # non-augmented training clips.
            frames = TF.center_crop(
                frames,
                output_size=[crop_size, crop_size],
            )

        # [T,C,H,W] -> [C,T,H,W]
        prepared_clips.append(frames.permute(1, 0, 2, 3))

    clips = torch.stack(prepared_clips, dim=0)

    # X3D/PyTorchVideo normalization.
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


def _center_crop_clip(frames: Sequence[np.ndarray], crop_size: int) -> np.ndarray:
    output: List[np.ndarray] = []
    for image in frames:
        h, w = image.shape[:2]
        top = max(0, (h - crop_size) // 2)
        left = max(0, (w - crop_size) // 2)
        crop = image[top : top + crop_size, left : left + crop_size]
        if crop.shape[:2] != (crop_size, crop_size):
            crop = cv2.resize(crop, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
        output.append(np.ascontiguousarray(crop))
    return np.stack(output, axis=0)


def _clips_uint8_to_tensor(clips: np.ndarray) -> torch.Tensor:
    # N,T,H,W,C -> N,C,T,H,W
    tensor = torch.from_numpy(clips).permute(0, 4, 1, 2, 3).float().div_(255.0)
    mean = torch.tensor([0.45, 0.45, 0.45], dtype=tensor.dtype).view(1, 3, 1, 1, 1)
    std = torch.tensor([0.225, 0.225, 0.225], dtype=tensor.dtype).view(1, 3, 1, 1, 1)
    return (tensor - mean) / std



def _read_cached_jpeg_rgb(path: Path, config: dict) -> np.ndarray:
    """Read a cached JPEG with bounded retries and an informative error."""
    retries = max(1, int(config.get("jpeg_read_retries", 3)))
    base_delay = max(0.0, float(config.get("jpeg_retry_delay_seconds", 0.10)))
    last_error: Optional[BaseException] = None

    for attempt in range(1, retries + 1):
        try:
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError("cv2.imread returned None")
            if bgr.ndim != 3 or bgr.shape[2] != 3:
                raise RuntimeError(f"unexpected decoded shape {tuple(bgr.shape)}")
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        except BaseException as exc:  # preserve the exact path in the final error
            last_error = exc
            if attempt < retries and base_delay > 0:
                time.sleep(base_delay * attempt)

    raise RuntimeError(
        f"Could not read cached JPEG after {retries} attempts: {path}"
    ) from last_error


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

    backend = str(
        config.get("augmentation_backend", "cpu")
    ).strip().lower()

    clips = clips.to(device, non_blocking=True)

    if backend == "cpu":
        # Already augmented, cropped and normalized.
        return clips

    if backend == "gpu":
        return _apply_consistent_gpu_augmentation(
            clips,
            config=config,
            training=training,
        )

    raise ValueError(
        "augmentation_backend must be 'cpu' or 'gpu'."
    )

class LasanaX3DVideoDataset(Dataset):
    def __init__(
        self,
        records: Sequence[LasanaRecord],
        frame_dirs: Dict[str, str],
        score_mean: float,
        score_std: float,
        train: bool,
        config: dict,
    ):
        self.records = list(records)
        self.frame_dirs = frame_dirs
        self.score_mean = float(score_mean)
        self.score_std = max(float(score_std), 1e-8)
        self.train = bool(train)
        self.config = dict(config)
        self.frames_per_clip = int(X3D_XS_SPEC["num_frames"])
        self.crop_size = int(config.get("crop_size", X3D_XS_SPEC["crop_size"]))
        self.frame_files: Dict[str, List[Path]] = {}
        for record in self.records:
            files = sorted(Path(self.frame_dirs[record.recording_id]).glob("*.jpg"))
            if len(files) < self.frames_per_clip:
                raise RuntimeError(
                    f"Insufficient cached frames for {record.recording_id}: {len(files)}"
                )
            self.frame_files[record.recording_id] = files

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        backend = str(self.config.get("augmentation_backend", "cpu")).strip().lower()

        if backend not in {"cpu", "gpu"}:
            raise ValueError(
                "augmentation_backend must be 'cpu' or 'gpu'."
        )
        record = self.records[index]
        files = self.frame_files[record.recording_id]
        max_start = len(files) - self.frames_per_clip
        count = _resolve_clip_count(len(files), self.train, self.config)
        starts = _stratified_starts(max_start, count, randomize=self.train)

        clip_arrays: List[np.ndarray] = []
        augment_probability = float(self.config.get("augmentation_probability", 0.9))
        for start in starts:
            images: List[np.ndarray] = []
            for offset in range(self.frames_per_clip):
                frame_path = files[int(start) + offset]
                images.append(_read_cached_jpeg_rgb(frame_path, self.config))
            if self.train and random.random() < augment_probability:
                if backend == "cpu":
                    frame_h, frame_w = images[0].shape[:2]
                    params = _clip_augmentation_parameters(
                        self.config,
                        frame_h,
                        frame_w,
                        self.crop_size,
                    )
                    clip = _apply_consistent_clip_augmentation(
                        images,
                        params,
                        self.crop_size,
                    )

                else:
                    # Do not augment here. Preserve the 224×224 images
                    # so the GPU can augment and crop later.
                    cache_size = int(
                        self.config.get(
                            "frame_cache_size",
                            X3D_XS_SPEC["cache_size"],
                        )
                    )
                    clip = _center_crop_clip(images, cache_size)

            else:
                clip = _center_crop_clip(
                    images,
                    self.crop_size if backend == "cpu" else
                    int(self.config.get("frame_cache_size", 224)),
                )
            clip_arrays.append(clip)
        if backend =='cpu':
            clips = _clips_uint8_to_tensor(np.stack(clip_arrays, axis=0))
        else:
            clips_np = np.stack(clip_arrays, axis=0)
            clips = (
                torch.from_numpy(clips_np)
                .permute(0, 4, 1, 2, 3)
                .contiguous()
)
        normalized_score = (record.score - self.score_mean) / self.score_std
        return {
            "clips": clips,
            "target": torch.tensor([normalized_score], dtype=torch.float32),
            "raw_target": torch.tensor([record.score], dtype=torch.float32),
            "recording_id": record.recording_id,
            "split": record.split,
            "num_clips": int(clips.shape[0]),
            "augmentation_backend":backend
        }


def single_video_collate(batch: Sequence[dict]) -> dict:
    if len(batch) != 1:
        raise ValueError("This baseline requires DataLoader batch_size=1 (one video per optimizer step).")
    return batch[0]


# -----------------------------------------------------------------------------
# End-to-end X3D-XS and compact direct-regression head
# -----------------------------------------------------------------------------


class TrainableX3DXS(nn.Module):
    def __init__(
        self,
        pretrained: bool = True,
        hub_repo: str = "facebookresearch/pytorchvideo",
        force_reload: bool = False,
    ):
        super().__init__()
        kwargs = {
            "pretrained": bool(pretrained),
            "force_reload": bool(force_reload),
            "trust_repo": True,
            "skip_validation": True,
        }
        try:
            model = torch.hub.load(hub_repo, "x3d_xs", **kwargs)
        except TypeError:
            kwargs.pop("skip_validation", None)
            try:
                model = torch.hub.load(hub_repo, "x3d_xs", **kwargs)
            except TypeError:
                kwargs.pop("trust_repo", None)
                model = torch.hub.load(hub_repo, "x3d_xs", **kwargs)
        if not hasattr(model, "blocks") or not model.blocks:
            raise RuntimeError("Unexpected PyTorchVideo X3D structure.")
        head = model.blocks[-1]
        if not hasattr(head, "proj"):
            raise RuntimeError("Unexpected PyTorchVideo X3D head: missing projection.")
        head.proj = nn.Identity()
        if hasattr(head, "activation"):
            head.activation = None
        # Disable the original classification-head dropout. The compact
        # regression head supplies its own dropout, and deterministic backbone
        # features are required by the two-pass feature-gradient algorithm.
        if hasattr(head, "dropout"):
            head.dropout = nn.Identity()
        self.model = model
        self.feature_dim = int(X3D_XS_SPEC["feature_dim"])

    def configure_stage4_finetuning(self) -> Dict[str, int]:
        """Freeze stem and residual stages 1-3; train residual stage 4 and X3D head.

        PyTorchVideo X3D exposes six top-level blocks:
          0 stem, 1-4 residual stages, 5 head.
        """
        if len(self.model.blocks) < 6:
            raise RuntimeError(
                f"Expected at least 6 X3D blocks, found {len(self.model.blocks)}."
            )
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        for block_index in (4, 5):
            for parameter in self.model.blocks[block_index].parameters():
                parameter.requires_grad = True
        return {
            "frozen_blocks": 4,
            "trainable_blocks": 2,
        }

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        output = self.model(clips)
        if output.ndim > 2:
            output = output.flatten(1)
        if output.ndim != 2 or output.shape[1] != self.feature_dim:
            raise RuntimeError(
                f"X3D-XS output shape {tuple(output.shape)}; expected (N, {self.feature_dim})."
            )
        return output


class CompactDirectRegressionHead(nn.Module):
    def __init__(self, input_dim: int = 2048, hidden_dim: int = 256, dropout: float = 0.5):
        super().__init__()
        if hidden_dim > 0:
            self.network = nn.Sequential(
                nn.Linear(input_dim, hidden_dim, bias=False),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(hidden_dim, 1, bias=True),
            )
        else:
            self.network = nn.Linear(input_dim, 1)

    def forward(self, clip_features: torch.Tensor) -> torch.Tensor:
        if clip_features.ndim != 2:
            raise ValueError(f"Expected N x F clip features, got {tuple(clip_features.shape)}")
        video_feature = clip_features.mean(dim=0, keepdim=True)
        return self.network(video_feature).view(-1)


class X3DXSDirectRegressor(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.backbone = TrainableX3DXS(
            pretrained=bool(config.get("x3d_pretrained", True)),
            hub_repo=str(config.get("x3d_hub_repo", "facebookresearch/pytorchvideo")),
            force_reload=bool(config.get("x3d_force_reload", False)),
        )
        self.finetune_summary = self.backbone.configure_stage4_finetuning()
        self.head = CompactDirectRegressionHead(
            input_dim=self.backbone.feature_dim,
            hidden_dim=int(config.get("head_hidden_dim", 256)),
            dropout=float(config.get("head_dropout", 0.5)),
        )

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(clips))


def freeze_batchnorm_stats(module: nn.Module) -> None:
    for child in module.modules():
        if isinstance(child, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            child.eval()


def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


# -----------------------------------------------------------------------------
# Metrics, micro-batched end-to-end training, and evaluation
# -----------------------------------------------------------------------------


def safe_spearman(y: Sequence[float], p: Sequence[float]) -> float:
    if len(y) < 2 or np.std(y) == 0 or np.std(p) == 0:
        return float("nan")
    return float(spearmanr(y, p).statistic)


def safe_pearson(y: Sequence[float], p: Sequence[float]) -> float:
    if len(y) < 2 or np.std(y) == 0 or np.std(p) == 0:
        return float("nan")
    return float(pearsonr(y, p).statistic)


def lin_ccc(y: Sequence[float], p: Sequence[float]) -> float:
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = np.asarray(p, dtype=np.float64)
    if len(y_arr) < 2:
        return float("nan")
    mean_y, mean_p = y_arr.mean(), p_arr.mean()
    var_y, var_p = y_arr.var(ddof=0), p_arr.var(ddof=0)
    covariance = np.mean((y_arr - mean_y) * (p_arr - mean_p))
    denominator = var_y + var_p + (mean_y - mean_p) ** 2
    return float(2.0 * covariance / denominator) if denominator > 0 else float("nan")


def compute_metrics(y: Sequence[float], p: Sequence[float]) -> Dict[str, float]:
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = np.asarray(p, dtype=np.float64)
    return {
        "mae": float(np.mean(np.abs(y_arr - p_arr))),
        "spearman": safe_spearman(y_arr, p_arr),
        "pearson": safe_pearson(y_arr, p_arr),
        "ccc": lin_ccc(y_arr, p_arr),
    }


def _amp_context(device: torch.device, enabled: bool, dtype_name: str):
    if not enabled or device.type != "cuda":
        return nullcontext()
    dtype_name = str(dtype_name).strip().lower()
    dtype = torch.bfloat16 if dtype_name in {"bf16", "bfloat16"} else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _backbone_features_no_grad(
    model: X3DXSDirectRegressor,
    clips: torch.Tensor,
    micro_batch: int,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: str,
) -> torch.Tensor:
    outputs: List[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, clips.shape[0], micro_batch):
            x = clips[start : start + micro_batch].to(device, non_blocking=True)
            # x = prepare_clips(
            #                     clips[start:start + micro_batch],
            #                     device=device,
            #                     config=config,
            #                     training=model.training,
            #                 )
            with _amp_context(device, amp_enabled, amp_dtype):
                feat = model.backbone(x)
            outputs.append(feat.float().detach())
    return torch.cat(outputs, dim=0)


def _backbone_features_no_grad(
    model: X3DXSDirectRegressor,
    clips: torch.Tensor,
    micro_batch: int,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: str,
    config: dict,
    training: bool = False,
) -> torch.Tensor:
    """
    Extract backbone features without gradients.

    CPU backend:
        clips are already augmented/cropped/normalized by the dataset.

    GPU backend:
        raw uint8 clips are transferred to CUDA, converted, cropped or
        augmented, and normalized by prepare_clips().
    """
    outputs: List[torch.Tensor] = []

    with torch.no_grad():
        for start in range(0, clips.shape[0], micro_batch):
            x = prepare_clips(
                clips=clips[start:start + micro_batch],
                device=device,
                config=config,
                training=training,
            )

            if not x.is_floating_point():
                raise RuntimeError(
                    "prepare_clips returned a non-floating tensor: "
                    f"dtype={x.dtype}, shape={tuple(x.shape)}"
                )

            with _amp_context(
                device,
                amp_enabled,
                amp_dtype,
            ):
                features = model.backbone(x)

            outputs.append(features.float().detach())

    if not outputs:
        raise RuntimeError(
            "No backbone features were generated."
        )

    return torch.cat(outputs, dim=0)


def train_one_video(
    model: X3DXSDirectRegressor,
    clips: torch.Tensor,
    target: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    config: dict,
) -> Tuple[float, float]:
    grad_micro = max(1, int(config.get("micro_batch_size_grad", 8)))
    nograd_micro = max(1, int(config.get("micro_batch_size_nograd", 32)))
    amp_enabled = bool(config.get("amp", True))
    amp_dtype = str(config.get("amp_dtype", "bfloat16"))
    grad_clip = float(config.get("grad_clip", 1.0))

    optimizer.zero_grad(set_to_none=True)
    target = target.to(device, non_blocking=True)

    # Exact feature-gradient strategy: compute the video-level head gradient on
    # detached clip features, then propagate that gradient through X3D in small
    # clip micro-batches. This avoids retaining all X3D activations at once.
    features = _backbone_features_no_grad(
        model, clips, nograd_micro, device, amp_enabled, amp_dtype
    )
    features.requires_grad_(True)
    prediction = model.head(features)
    loss = loss_fn(prediction, target)
    loss.backward()
    feature_gradient = features.grad.detach().clone()

    # Head gradients already exist. Re-run X3D with gradient tracking and inject
    # the exact gradient of the pooled video objective with respect to each clip.
    for start in range(0, clips.shape[0], grad_micro):
        # x = clips[start : start + grad_micro].to(device, non_blocking=True)
        x = prepare_clips(
                    clips[start:start + grad_micro],
                    device=device,
                    config=config,
                    training=model.training,
                )
        grad = feature_gradient[start : start + grad_micro]
        with _amp_context(device, amp_enabled, amp_dtype):
            output = model.backbone(x)
        torch.autograd.backward(output, grad_tensors=grad.to(output.dtype))

    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return float(loss.detach().cpu()), float(prediction.detach().cpu().item())

def train_one_video(
    model: X3DXSDirectRegressor,
    clips: torch.Tensor,
    target: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    config: dict,
) -> Tuple[float, float]:

    micro_batch = max(
        1,
        int(config.get("micro_batch_size_grad", 16)),
    )
    amp_enabled = bool(config.get("amp", True))
    amp_dtype = str(config.get("amp_dtype", "bfloat16"))
    grad_clip = float(config.get("grad_clip", 1.0))

    optimizer.zero_grad(set_to_none=True)
    target = target.to(device, non_blocking=True)

    feature_parts = []

    # X3D is now executed only once for every clip.
    for start in range(0, clips.shape[0], micro_batch):
        x = prepare_clips(
            clips[start : start + micro_batch],
            device=device,
            config=config,
            training=True,
        )

        with _amp_context(
            device,
            amp_enabled,
            amp_dtype,
        ):
            features_part = model.backbone(x)

        # Keep the autograd graph for this microbatch.
        feature_parts.append(features_part.float())

    # Concatenating retains the graphs from all clip microbatches.
    features = torch.cat(feature_parts, dim=0)

    prediction = model.head(features)
    loss = loss_fn(prediction, target)

    if not torch.isfinite(loss):
        raise FloatingPointError(
            f"Non-finite training loss: "
            f"{float(loss.detach().cpu())}"
        )

    loss.backward()

    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            grad_clip,
        )

    optimizer.step()

    return (
        float(loss.detach().cpu()),
        float(prediction.detach().cpu().item()),
    )

@torch.inference_mode()
def predict_one_video(
    model: X3DXSDirectRegressor,
    clips: torch.Tensor,
    device: torch.device,
    config: dict,
) -> float:
    micro = max(1, int(config.get("micro_batch_size_nograd", 32)))
    amp_enabled = bool(config.get("amp", True))
    amp_dtype = str(config.get("amp_dtype", "bfloat16"))
    features = _backbone_features_no_grad(
        model, clips, micro, device, amp_enabled, amp_dtype
    )
    prediction = model.head(features)
    return float(prediction.detach().cpu().item())

@torch.no_grad()
def predict_one_video(
    model: X3DXSDirectRegressor,
    clips: torch.Tensor,
    device: torch.device,
    config: dict,
) -> float:
    micro = max(
        1,
        int(config.get("micro_batch_size_nograd", 32)),
    )
    amp_enabled = bool(config.get("amp", True))
    amp_dtype = str(
        config.get("amp_dtype", "bfloat16")
    )

    features = _backbone_features_no_grad(
        model=model,
        clips=clips,
        micro_batch=micro,
        device=device,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
        config=config,
        training=False,
    )

    prediction = model.head(features)

    return float(
        prediction.detach().cpu().item()
    )


def _run_loader(
    model: X3DXSDirectRegressor,
    loader: DataLoader,
    device: torch.device,
    config: dict,
    score_mean: float,
    score_std: float,
    optimizer: Optional[torch.optim.Optimizer] = None,
    loss_fn: Optional[nn.Module] = None,
    progress_desc: Optional[str] = None,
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

    for batch in iterator:
        clips = batch["clips"]
        target = batch["target"]
        if training:
            assert loss_fn is not None
            loss, pred_norm = train_one_video(
                model, clips, target, optimizer, loss_fn, device, config
            )
        else:
            pred_norm = predict_one_video(model, clips, device, config)
            if loss_fn is not None:
                target_device = target.to(device, non_blocking=True)
                pred_device = torch.tensor(
                    [pred_norm], dtype=torch.float32, device=device
                )
                loss = float(loss_fn(pred_device, target_device).detach().cpu())
            else:
                loss = float("nan")

        pred_raw = pred_norm * score_std + score_mean
        raw_target = float(batch["raw_target"].item())
        rows.append(
            {
                "recording_id": batch["recording_id"],
                "split": batch["split"],
                "target": raw_target,
                "prediction": pred_raw,
                "normalized_prediction": pred_norm,
                "num_clips": int(batch["num_clips"]),
            }
        )
        losses.append(loss)

    if not rows:
        raise RuntimeError("DataLoader produced no samples.")
    table = pd.DataFrame(rows)
    metrics = compute_metrics(table["target"], table["prediction"])
    return float(np.nanmean(losses)), metrics, table


def _worker_init(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)
    cv2.setNumThreads(0)


def _loader_setting(config: dict, train: bool, name: str, default):
    prefix = "train" if train else "eval"
    return config.get(f"{prefix}_{name}", config.get(name, default))


def _make_loader(
    dataset: Dataset,
    train: bool,
    config: dict,
    worker_override: Optional[int] = None,
) -> DataLoader:
    workers = (
        max(0, int(worker_override))
        if worker_override is not None
        else max(0, int(_loader_setting(config, train, "num_workers", 4)))
    )
    persistent = bool(
        workers > 0
        and _loader_setting(config, train, "persistent_workers", train)
    )
    prefetch = max(1, int(_loader_setting(config, train, "prefetch_factor", 1)))
    timeout_seconds = max(
        0.0, float(_loader_setting(config, train, "loader_timeout_seconds", 300.0))
    )

    kwargs = {
        "dataset": dataset,
        "batch_size": 1,
        "shuffle": bool(train),
        "num_workers": workers,
        "pin_memory": bool(config.get("pin_memory", True)),
        "collate_fn": single_video_collate,
        "worker_init_fn": _worker_init if workers > 0 else None,
        "persistent_workers": persistent,
    }
    if workers > 0:
        kwargs["prefetch_factor"] = prefetch
        if timeout_seconds > 0:
            # Converts a silent worker hang into a catchable RuntimeError.
            kwargs["timeout"] = timeout_seconds
    return DataLoader(**kwargs)


def _shutdown_loader(loader: Optional[DataLoader]) -> None:
    if loader is None:
        return
    try:
        iterator = getattr(loader, "_iterator", None)
        if iterator is not None and hasattr(iterator, "_shutdown_workers"):
            iterator._shutdown_workers()  # PyTorch has no public equivalent.
    except Exception:
        pass
    gc.collect()


def _worker_fallback_sequence(config: dict, train: bool) -> List[int]:
    prefix = "train" if train else "eval"
    initial = max(0, int(_loader_setting(config, train, "num_workers", 4)))
    supplied = config.get(f"{prefix}_worker_fallback_sequence")
    if supplied is None:
        supplied = [initial, max(0, initial // 2), 2, 1, 0]

    sequence: List[int] = []
    for value in supplied:
        worker_count = max(0, int(value))
        if worker_count not in sequence:
            sequence.append(worker_count)
    if initial not in sequence:
        sequence.insert(0, initial)
    if 0 not in sequence:
        sequence.append(0)
    return sequence


def _is_recoverable_loader_error(exc: BaseException) -> bool:
    message = f"{type(exc).__name__}: {exc}".lower()
    if "cuda out of memory" in message:
        return False
    keywords = (
        "dataloader worker",
        "worker exited unexpectedly",
        "timed out after",
        "dataloader timed out",
        "broken pipe",
        "connection reset",
        "eoferror",
        "paging file is too small",
        "cannot allocate memory",
        "could not read cached jpeg",
        "could not read cached frame",
        "winerror 1455",
        "winerror 109",
        "winerror 232",
    )
    return isinstance(exc, (OSError, EOFError, BrokenPipeError)) or any(
        key in message for key in keywords
    )


def _write_crash_report(output_dir: Path, context: str, exc: BaseException) -> Path:
    path = output_dir / "last_crash.txt"
    report = (
        f"Context: {context}\n"
        f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"Exception: {type(exc).__name__}: {exc}\n\n"
        f"{traceback.format_exc()}"
    )
    path.write_text(report, encoding="utf-8")
    return path


def _format_metrics(prefix: str, loss: float, metrics: Dict[str, float]) -> str:
    return (
        f"{prefix} loss {loss:.4f} | CCC {metrics['ccc']:.3f} | "
        f"rho {metrics['spearman']:.3f} | MAE {metrics['mae']:.4f}"
    )


def _load_training_checkpoint(path: Path, device: torch.device) -> dict:
    """Load a full training checkpoint across PyTorch versions."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _atomic_torch_save(payload: dict, path: Path) -> None:
    """Write a checkpoint atomically so interruption cannot corrupt the final file."""
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _capture_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Optional[dict]) -> None:
    if not state:
        return
    try:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if torch.cuda.is_available() and state.get("cuda") is not None:
            torch.cuda.set_rng_state_all(state["cuda"])
    except Exception as exc:
        print(f"[RESUME WARNING] Could not restore RNG state exactly: {exc}")


def _checkpoint_payload(
    *,
    epoch: int,
    model: X3DXSDirectRegressor,
    optimizer: torch.optim.Optimizer,
    score_mean: float,
    score_std: float,
    parameters: Dict[str, int],
    config: dict,
    best_epoch: int,
    tracked_ccc: Optional[float],
    best_smoothed_ccc: float,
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
        "best_epoch": int(best_epoch),
        "checks_without_improvement": int(checks_without_improvement),
        "training_complete": bool(training_complete),
        "stop_reason": stop_reason,
        "config": config,
        "parameters": parameters,
        "rng_state": _capture_rng_state(),
    }


def _restore_model_optimizer(
    checkpoint: dict,
    model: X3DXSDirectRegressor,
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


def _load_history(history_path: Path) -> pd.DataFrame:
    if not history_path.exists():
        return pd.DataFrame()
    try:
        history = pd.read_csv(history_path)
        if "epoch" in history.columns:
            history = history.sort_values("epoch").drop_duplicates("epoch", keep="last")
        return history.reset_index(drop=True)
    except Exception as exc:
        print(f"[HISTORY WARNING] Could not read {history_path}: {exc}")
        return pd.DataFrame()


def _history_indicates_early_stop(
    history_df: pd.DataFrame,
    best_epoch: int,
    patience: int,
) -> bool:
    if patience <= 0 or history_df.empty or "epoch" not in history_df.columns:
        return False
    later = history_df[history_df["epoch"] > int(best_epoch)]
    if "val_ccc" in later.columns:
        later = later[pd.to_numeric(later["val_ccc"], errors="coerce").notna()]
    return len(later) >= int(patience)


def _reuse_checkpoint_config(config: dict, checkpoint: dict) -> dict:
    """Keep resumed/evaluated inputs identical to those used by the checkpoint."""
    if not bool(config.get("reuse_data_config_from_checkpoint", True)):
        return config
    saved = checkpoint.get("config") or {}
    critical = (
        "frame_grid_fps",
        "frame_cache_size",
        "crop_size",
        "frame_jpeg_quality",
        "train_clips_per_video",
        "train_sample_ratio",
        "max_train_clips",
        "eval_clips_per_video",
        "eval_sample_ratio",
        "max_eval_clips",
        "augmentation_random_crop",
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
        "head_hidden_dim",
        "head_dropout",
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


def _evaluate_dataset_with_retries(
    *,
    split_name: str,
    dataset: Dataset,
    model: X3DXSDirectRegressor,
    device: torch.device,
    config: dict,
    score_mean: float,
    score_std: float,
    loss_fn: nn.Module,
    output_dir: Path,
) -> Tuple[float, Dict[str, float], pd.DataFrame]:
    worker_sequence = _worker_fallback_sequence(config, train=False)
    max_retries = max(0, int(config.get("max_eval_loader_retries", len(worker_sequence) - 1)))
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
                output_dir, f"final evaluation split={split_name}, workers={workers}", exc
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

    assert last_error is not None
    raise RuntimeError(
        f"Final evaluation for {split_name} failed after all worker fallbacks."
    ) from last_error


def train_lasana_x3d_xs_direct(config: dict) -> str:
    config = copy.deepcopy(config)
    root = str(config["lasana_root"])
    task = canonical_lasana_task(config["task_name"])
    camera = str(config.get("camera", "left")).lower()
    seed = int(config.get("seed", 2))
    set_reproducible_seed(seed, deterministic=bool(config.get("deterministic", False)))
    cv2.setNumThreads(0)

    device = torch.device(config.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type != "cuda":
        raise RuntimeError("End-to-end X3D baseline training requires a CUDA GPU.")

    records = discover_lasana_records(
        root,
        task,
        camera=camera,
        annotation_dir=config.get("annotation_dir"),
        require_all_videos=bool(config.get("require_all_videos", True)),
    )
    train_records = [r for r in records if r.split == "train"]
    val_records = [r for r in records if r.split == "val"]
    test_records = [r for r in records if r.split == "test"]
    if not train_records or not val_records or not test_records:
        raise RuntimeError("Official LASANA train/val/test split is incomplete.")

    score_mean = float(np.mean([r.score for r in train_records]))
    score_std = max(float(np.std([r.score for r in train_records], ddof=0)), 1e-8)

    preset = str(config.get("preset_name", "quick"))
    method_name = (
        f"X3D_XS_Stage4_Direct_LASANA_{task}_{preset}_"
        f"TC{config.get('train_clips_per_video', 0)}_"
        f"TR{config.get('train_sample_ratio', 0)}_"
        f"H{config.get('head_hidden_dim', 256)}_seed{seed}"
    )
    output_root = Path(config.get("output_root") or (Path(root) / "Results_X3D_XS_Stage4_Direct"))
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

    # Load metadata before creating the frame cache so recovery/evaluation uses
    # exactly the same crop/cache/sampling settings as the saved model.
    metadata_checkpoint: Optional[dict] = None
    metadata_path: Optional[Path] = None
    if run_mode != "restart":
        if bool(config.get("resume_from_last_checkpoint", True)) and last_checkpoint_path.exists():
            metadata_path = last_checkpoint_path
        elif checkpoint_path.exists():
            metadata_path = checkpoint_path
        if metadata_path is not None:
            metadata_checkpoint = _load_training_checkpoint(metadata_path, torch.device("cpu"))
            config = _reuse_checkpoint_config(config, metadata_checkpoint)

    print(f"\n--- LASANA {task} ({camera} camera) ---")
    print(
        f"Records: {len(records)} | train={len(train_records)} | "
        f"val={len(val_records)} | test={len(test_records)}"
    )
    print("=" * 92)
    print(method_name)
    print("=" * 92)
    print(
        "Architecture: frozen stem/stages 1-3; trainable Stage 4 + X3D head "
        "-> mean clip pooling -> "
        f"2048->{int(config.get('head_hidden_dim', 256))}->1"
    )
    print(
        f"Sampling: train clips/video={config.get('train_clips_per_video', 8)} "
        f"or ratio={config.get('train_sample_ratio', 0.0)}; "
        f"eval clips/video={config.get('eval_clips_per_video', 16)}"
    )
    print(
        f"Device: {device} | score normalization TRAIN only: "
        f"mean={score_mean:.4f}, std={score_std:.4f}"
    )

    frame_dirs = cache_lasana_frame_grids(records, config)
    train_dataset = LasanaX3DVideoDataset(
        train_records, frame_dirs, score_mean, score_std, train=True, config=config
    )
    train_eval_dataset = LasanaX3DVideoDataset(
        train_records, frame_dirs, score_mean, score_std, train=False, config=config
    )
    val_dataset = LasanaX3DVideoDataset(
        val_records, frame_dirs, score_mean, score_std, train=False, config=config
    )
    test_dataset = LasanaX3DVideoDataset(
        test_records, frame_dirs, score_mean, score_std, train=False, config=config
    )

    model = X3DXSDirectRegressor(config).to(device)
    parameters = count_parameters(model)
    print(
        f"Model parameters: total={parameters['total']:,} | "
        f"trainable={parameters['trainable']:,}"
    )

    task_lr = TASK_DEFAULT_LR[task]
    backbone_lr = float(config.get("backbone_learning_rate", task_lr))
    head_lr = float(config.get("head_learning_rate", max(backbone_lr, 1e-4)))
    trainable_backbone_parameters = [
        parameter for parameter in model.backbone.parameters() if parameter.requires_grad
    ]
    if not trainable_backbone_parameters:
        raise RuntimeError("No trainable Stage-4/X3D-head backbone parameters were found.")
    optimizer = torch.optim.Adam(
        [
            {"params": trainable_backbone_parameters, "lr": backbone_lr},
            {"params": model.head.parameters(), "lr": head_lr},
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=float(config.get("weight_decay", 0.0)),
    )
    loss_fn = nn.HuberLoss(
        delta=float(config.get("huber_delta", 0.5)), reduction="mean"
    )

    max_epochs = int(config.get("max_epochs", 120))
    eval_every = max(1, int(config.get("eval_every", 1)))
    patience = int(config.get("patience", 25))
    smoothing = float(config.get("ccc_smoothing_factor", 0.5))
    min_delta = float(config.get("selection_min_delta", 0.0))
    train_tol = float(config.get("train_improvement_tol",0.005))
    print_every = max(1, int(config.get("print_every", 1)))

    history_df = _load_history(history_path)
    history: List[dict] = history_df.to_dict(orient="records")
    best_smoothed_ccc = -float("inf")
    tracked_ccc: Optional[float] = None
    best_epoch = 0
    checks_without_improvement = 0
    start_epoch = 1
    training_complete = False
    stop_reason: Optional[str] = None

    if run_mode == "evaluate":
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"run_mode='evaluate' requires a saved best checkpoint: {checkpoint_path}"
            )
        checkpoint = _load_training_checkpoint(checkpoint_path, device)
        _restore_model_optimizer(checkpoint, model, optimizer, False, False)
        best_epoch = int(checkpoint.get("epoch", 0))
        tracked_ccc = checkpoint.get("tracked_val_ccc")
        best_smoothed_ccc = float(
            checkpoint.get("best_smoothed_ccc", tracked_ccc or -float("inf"))
        )
        training_complete = True
        stop_reason = "evaluation_only"
        print(f"[EVALUATION ONLY] Loaded best checkpoint from epoch {best_epoch}.")

    elif run_mode == "auto" and bool(config.get("resume_from_last_checkpoint", True)) and last_checkpoint_path.exists():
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
        checks_without_improvement = int(
            checkpoint.get("checks_without_improvement", 0)
        )
        training_complete = bool(checkpoint.get("training_complete", False))
        stop_reason = checkpoint.get("stop_reason")
        if not history_df.empty and "epoch" in history_df.columns:
            history_df = history_df[history_df["epoch"] <= completed_epoch]
            history = history_df.to_dict(orient="records")
        print(
            f"[RESUME LAST] Loaded epoch {completed_epoch}; next epoch={start_epoch}; "
            f"best epoch={best_epoch}; complete={training_complete}."
        )

    elif run_mode == "auto" and checkpoint_path.exists():
        checkpoint = _load_training_checkpoint(checkpoint_path, device)
        checkpoint_best_epoch = int(checkpoint.get("epoch", 0))
        inferred_complete = bool(config.get("infer_early_stop_from_history", True)) and _history_indicates_early_stop(
            history_df, checkpoint_best_epoch, patience
        )

        if inferred_complete:
            _restore_model_optimizer(checkpoint, model, optimizer, False, False)
            best_epoch = checkpoint_best_epoch
            tracked_ccc = checkpoint.get("tracked_val_ccc")
            best_smoothed_ccc = float(
                checkpoint.get("best_smoothed_ccc", tracked_ccc or -float("inf"))
            )
            checks_without_improvement = patience
            training_complete = True
            stop_reason = "early_stop_inferred_from_history"
            print(
                f"[RECOVERY] History contains at least {patience} validation checks "
                f"after best epoch {best_epoch}. Training is treated as complete; "
                "continuing directly to final evaluation."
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
                checkpoint.get("best_smoothed_ccc", tracked_ccc or -float("inf"))
            )
            checks_without_improvement = 0
            if not history_df.empty and "epoch" in history_df.columns:
                history_df = history_df[history_df["epoch"] <= best_epoch]
                history = history_df.to_dict(orient="records")
            print(
                f"[START FROM BEST] Loaded epoch {best_epoch}; "
                f"training will continue at epoch {start_epoch}."
            )

    if not training_complete:
        # Establish a rollback point before entering the first/recovered epoch.
        initial_payload = _checkpoint_payload(
            epoch=start_epoch - 1,
            model=model,
            optimizer=optimizer,
            score_mean=score_mean,
            score_std=score_std,
            parameters=parameters,
            config=config,
            best_epoch=best_epoch,
            tracked_ccc=tracked_ccc,
            best_smoothed_ccc=best_smoothed_ccc,
            checks_without_improvement=checks_without_improvement,
            raw_val_metrics=None,
            training_complete=False,
            stop_reason=None,
        )
        if bool(config.get("save_last_checkpoint", True)):
            _atomic_torch_save(initial_payload, last_checkpoint_path)

    training_start = time.perf_counter()
    train_worker_sequence = _worker_fallback_sequence(config, train=True)
    eval_worker_sequence = _worker_fallback_sequence(config, train=False)
    active_train_worker_index = 0
    active_eval_worker_index = 0
    train_loader: Optional[DataLoader] = None
    val_loader: Optional[DataLoader] = None

    try:
        if not training_complete:
            train_loader = _make_loader(
                train_dataset, True, config, worker_override=train_worker_sequence[0]
            )
            val_loader = _make_loader(
                val_dataset, False, config, worker_override=eval_worker_sequence[0]
            )
            tracked_tr_ccc = 0.0
            for epoch in range(start_epoch, max_epochs + 1):
                max_epoch_retries = max(0, int(config.get("max_epoch_loader_retries", 3)))
                attempt = 0

                while True:
                    epoch_start = time.perf_counter()
                    try:
                        assert train_loader is not None and val_loader is not None
                        train_loss, train_metrics, _ = _run_loader(
                            model,
                            train_loader,
                            device,
                            config,
                            score_mean,
                            score_std,
                            optimizer=optimizer,
                            loss_fn=loss_fn,
                        )
                        val_loss = float("nan")
                        val_metrics = {
                            "mae": float("nan"),
                            "spearman": float("nan"),
                            "pearson": float("nan"),
                            "ccc": float("nan"),
                        }
                        improved = False

                        if epoch % eval_every == 0 or epoch == max_epochs:
                            val_loss, val_metrics, _ = _run_loader(
                                model,
                                val_loader,
                                device,
                                config,
                                score_mean,
                                score_std,
                                optimizer=None,
                                loss_fn=loss_fn,
                            )
                            current_ccc = val_metrics["ccc"]
                            if np.isfinite(current_ccc):
                                tracked_ccc = (
                                    current_ccc
                                    if tracked_ccc is None
                                    else smoothing * tracked_ccc
                                    + (1.0 - smoothing) * current_ccc
                                )
                                if tracked_ccc > best_smoothed_ccc + min_delta:
                                    best_smoothed_ccc = tracked_ccc
                                    best_epoch = epoch
                                    if train_metrics['ccc']>tracked_tr_ccc+train_tol:
                                        checks_without_improvement = 0
                                        improved = True
                                    else:
                                        checks_without_improvement += 1
                                    
                                else:
                                    checks_without_improvement += 1
                                tracked_tr_ccc = train_metrics['ccc']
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
                                f"[TRAINING ERROR] Could not recover automatically. "
                                f"The last completed epoch is safely stored in "
                                f"{last_checkpoint_path}. Report: {report}"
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

                        rollback = _load_training_checkpoint(last_checkpoint_path, device)
                        _restore_model_optimizer(
                            rollback,
                            model,
                            optimizer,
                            load_optimizer=True,
                            restore_rng=bool(config.get("restore_rng_on_retry", True)),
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
                        checks_without_improvement = int(
                            rollback.get("checks_without_improvement", 0)
                        )

                        if active_train_worker_index < len(train_worker_sequence) - 1:
                            active_train_worker_index += 1
                        if active_eval_worker_index < len(eval_worker_sequence) - 1:
                            active_eval_worker_index += 1
                        train_workers = train_worker_sequence[active_train_worker_index]
                        eval_workers = eval_worker_sequence[active_eval_worker_index]
                        print(
                            f"[EPOCH RETRY] Rolling back to completed epoch "
                            f"{rollback.get('epoch', 0)} and retrying epoch {epoch} "
                            f"with train_workers={train_workers}, "
                            f"eval_workers={eval_workers}."
                        )
                        train_loader = _make_loader(
                            train_dataset, True, config, worker_override=train_workers
                        )
                        val_loader = _make_loader(
                            val_dataset, False, config, worker_override=eval_workers
                        )
                        attempt += 1

                epoch_seconds = time.perf_counter() - epoch_start
                elapsed = time.perf_counter() - training_start
                epochs_completed_this_run = max(1, epoch - start_epoch + 1)
                average_epoch_seconds = elapsed / epochs_completed_this_run
                remaining = max(0.0, average_epoch_seconds * (max_epochs - epoch))
                row = {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    **{f"train_{k}": v for k, v in train_metrics.items()},
                    "val_loss": val_loss,
                    **{f"val_{k}": v for k, v in val_metrics.items()},
                    "tracked_val_ccc": tracked_ccc,
                    "best_epoch": best_epoch,
                    "epoch_seconds": epoch_seconds,
                    "estimated_remaining_hours": remaining / 3600.0,
                    "train_workers": train_worker_sequence[active_train_worker_index],
                    "val_workers": eval_worker_sequence[active_eval_worker_index],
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
                    best_epoch=best_epoch,
                    tracked_ccc=tracked_ccc,
                    best_smoothed_ccc=best_smoothed_ccc,
                    checks_without_improvement=checks_without_improvement,
                    raw_val_metrics=val_metrics,
                    training_complete=False,
                    stop_reason=None,
                )
                if improved:
                    _atomic_torch_save(payload, checkpoint_path)
                if bool(config.get("save_last_checkpoint", True)):
                    _atomic_torch_save(payload, last_checkpoint_path)

                if epoch == 1 or epoch % print_every == 0 or improved:
                    msg = f"Epoch {epoch:03d} | {_format_metrics('train', train_loss, train_metrics)}"
                    if np.isfinite(val_loss):
                        msg += f" | {_format_metrics('val', val_loss, val_metrics)}"
                        msg += f" | tracked CCC {tracked_ccc:.3f} | best {best_epoch}"
                    msg += (
                        f" | workers train={train_worker_sequence[active_train_worker_index]}"
                        f"/val={eval_worker_sequence[active_eval_worker_index]}"
                        f" | {epoch_seconds/60.0:.1f} min | ETA {remaining/3600.0:.1f} h"
                    )
                    print(msg)

                if patience > 0 and checks_without_improvement >= patience:
                    training_complete = True
                    stop_reason = "early_stop"
                    print(
                        f"[EARLY STOP] No smoothed validation CCC improvement for "
                        f"{patience} validation checks."
                    )
                    complete_payload = _checkpoint_payload(
                        epoch=epoch,
                        model=model,
                        optimizer=optimizer,
                        score_mean=score_mean,
                        score_std=score_std,
                        parameters=parameters,
                        config=config,
                        best_epoch=best_epoch,
                        tracked_ccc=tracked_ccc,
                        best_smoothed_ccc=best_smoothed_ccc,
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
                final_epoch = max_epochs
                complete_payload = _checkpoint_payload(
                    epoch=final_epoch,
                    model=model,
                    optimizer=optimizer,
                    score_mean=score_mean,
                    score_std=score_std,
                    parameters=parameters,
                    config=config,
                    best_epoch=best_epoch,
                    tracked_ccc=tracked_ccc,
                    best_smoothed_ccc=best_smoothed_ccc,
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

    evaluation_items: List[Tuple[str, Dataset]] = [
        ("val", val_dataset),
        ("test", test_dataset),
    ]
    if bool(config.get("evaluate_train_at_end", False)):
        evaluation_items.insert(0, ("train", train_eval_dataset))
    else:
        print(
            "[FINAL EVAL] Training-set evaluation is disabled. "
            "Only validation and test will be evaluated."
        )

    final_tables: List[pd.DataFrame] = []
    final_metrics: Dict[str, dict] = {}
    for split_name, dataset in evaluation_items:
        split_loss, split_metrics, table = _evaluate_dataset_with_retries(
            split_name=split_name,
            dataset=dataset,
            model=model,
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
            f"Pearson={split_metrics['pearson']:.4f} | CCC={split_metrics['ccc']:.4f}"
        )

    predictions = pd.concat(final_tables, ignore_index=True)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    summary = {
        "method_name": method_name,
        "task": task,
        "camera": camera,
        "best_epoch": int(best_checkpoint["epoch"]),
        "tracked_validation_ccc": float(best_checkpoint["tracked_val_ccc"]),
        "score_mean_train": score_mean,
        "score_std_train": score_std,
        "parameters": parameters,
        "metrics": final_metrics,
        "config": config,
        "recovery": {
            "run_mode": run_mode,
            "training_complete": training_complete,
            "stop_reason": stop_reason,
            "last_checkpoint": str(last_checkpoint_path),
            "best_checkpoint": str(checkpoint_path),
        },
        "records": {
            "train": len(train_records),
            "val": len(val_records),
            "test": len(test_records),
        },
    }
    (output_dir / "config_and_metrics.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return str(output_dir)


if __name__ == "__main__":
    raise SystemExit(
        "Import train_lasana_x3d_xs_direct from this module or use the supplied run script."
    )
