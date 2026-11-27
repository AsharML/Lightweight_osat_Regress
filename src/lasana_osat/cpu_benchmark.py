"""
Direct-video CPU inference benchmark for trained Stage-4 X3D-XS absolute +
exemplar-fusion LASANA checkpoints: wall-clock inference time and GFLOPs.

Nothing is trained, no frame-grid cache is read or written, and no existing file
in the run folder is modified. Outputs go to
``<run_dir>/cpu_inference_benchmark/``.

Input protocol (identical to the trained run, decoded directly from video)
-------------------------------------------------------------------------
Every setting below is read from the checkpoint config, so it matches the run
that produced the reported predictions.

1. Source frames at ``round(k / frame_grid_fps * source_fps)`` for
   ``k = 0, 1, ...`` over the container duration (2.5 Hz), decoded sequentially.
   Non-grid frames are only grabbed, never colour-converted.
2. Each grid frame: short-side resize to ``frame_cache_size`` (224) with
   INTER_AREA when downscaling, centre crop to 224 x 224, then centre crop to
   ``crop_size`` (182; offset 21), RGB.
3. Clip count and clip start positions use the same deterministic evaluation
   rule as the trained run (``_resolve_clip_count`` and ``_stratified_starts``
   with ``randomize=False``); each clip is 4 consecutive grid frames.
4. Scaling to [0, 1] and normalization with mean 0.45 and SD 0.225, giving
   float32 ``[N, 3, 4, 182, 182]`` contiguous model input.

The cached run stored each 224 x 224 grid frame as a quality-90 JPEG. Direct
decoding removes that compression step, so no resolution, frame rate, or
quality is lost. ``match_cache_jpeg=True`` applies the same JPEG round trip in
memory, which reproduces the cached frames exactly and is intended only as a
parity check against the saved predictions.

Timing definitions (v10)
------------------------
* Timed unit = one end-to-end trial (``repeat_decode=True``, default): decode
  the source video onto the 2.5-Hz grid, resize and crop, assemble and
  normalize clips, X3D-XS encoding, and the prediction head, measured with one
  wall clock (``end_to_end_seconds``). Decode, clip-assembly, backbone, and head
  times are also recorded inside each trial.
* ``timing_repeats`` trials per recording and thread setting; every reported
  time is the median across trials, and ``end_to_end_seconds_min/_max/_trials``
  keep the spread.
* File I/O: each source file is read once, untimed, before its trials
  (``first_decode_seconds_untimed``), so timed trials read from the OS file
  cache, which is not cleared.
* Warm-up: ``warmup_iterations`` backbone passes at start, one micro-batch
  after every thread switch, and one untimed end-to-end trial on the first
  ``warmup_videos`` recording(s) for each thread setting.
* Reference caching (one-off): the checkpoint references are timed with the
  same trial protocol (no head).
* ``repeat_decode=False`` restores the v9 behaviour (decode once, reuse it).
* Float32 on CPU without autocast. Decoding and inference run sequentially.
* ``benchmark_subdir`` names the output folder inside each run folder, so a
  rerun does not overwrite earlier results.
* ``build_s5_report`` writes Table S5, the thread-scaling evidence, the
  reference-encoding cost, environment and protocol sheets, and a Markdown
  draft of Supplementary Section S5 with all values filled in.

CPU execution settings
----------------------
None of these settings changes the input clips, precision, GFLOPs, or model.

* ``cpu_threads``: one value or a list of integers or tokens (``"physical"``,
  ``"logical"``, ``"fastest"``; for example ``[1, "fastest"]``). Each
  video is timed under every listed thread count, with an
  untimed warm-up after each switch. Output tables are in long format with a
  ``torch_threads`` column.
* ``cpu_micro_batch_size`` and ``cpu_memory_format`` (``"contiguous"`` or
  ``"channels_last_3d"``): layout and batching only.
* ``videos_per_split``: ``None`` (default) times every recording in each
  split. An integer keeps that many recordings spread over the length range
  (3 = shortest, median-length, and longest), ranked by 2.5-Hz grid length
  from the frame-cache metadata, or by container frame count if any metadata
  file is missing. Clip counts, inputs, and the model are unchanged.
  With ``splits=["train"]`` (timing only), a chosen recording may also be one
  of the three references; this is allowed, because timing depends only on
  length. Validation and test splits must still exclude the references.
* ``build_length_summary(run_dirs, path)``: one row per task and thread count,
  recordings ordered by length, each value the median across seeds.
* ``sweep_cpu_settings(config)``: a short, one-off timing sweep over thread
  counts, micro-batch sizes, and memory formats on a training-split reference
  recording, used to choose one fixed setting before the full benchmark. It
  also reports the maximum feature difference between settings, and writes the
  fastest micro-batch size and memory format for every thread count to
  ``cpu_settings_sweep.json``. With ``use_sweep_settings=True`` the benchmark
  applies that per-thread profile, so single-threaded and multi-threaded runs
  are each timed with their own fastest configuration.

Memory
------
Process resident memory (RSS; the working set on Windows) is sampled in a
background thread during one pass per video, reference, and setting. By default
this is a separate untimed end-to-end trial that includes decoding
(``memory_mode="separate_pass"``, ``memory_scope="end_to_end"``), so the sampler
never touches the timed trials. Reported per pass:

* ``rss_before_mib``: process memory just before the pass (Python, libraries,
  model, reference bank, and the decoded frame grid of the current video).
* ``peak_rss_mib``: highest sampled process memory during the pass; the total
  RAM needed to run inference in this process.
* ``peak_rss_increase_mib``: ``peak_rss_mib - rss_before_mib``; transient
  working memory of the pass (clip batch tensors, activations, features).

Static sizes are also reported: model parameters and buffers, cached reference
features, and each decoded frame grid. 1 MiB = 1,048,576 bytes.

Excel output
------------
``build_benchmark_workbook`` combines the saved per-run files into one
workbook with a README, settings, environment, per-task and per-seed
summaries, and separate per-video and reference sheets for every execution
setting. The sweep writes its own workbook with one sheet per thread count.

GFLOPs
------
Counted with ``torch.utils.flop_counter.FlopCounterMode``, which counts TWO
FLOPs per multiply-accumulate for convolution, linear, and matrix-multiply
operations. Halve these values for the multiply-accumulate convention of fvcore
and the published X3D model card (``build_length_summary`` reports the halved values).
Normalization, activation, and element-wise operations are not counted.

* Backbone: counted exactly for one clip and multiplied by the number of clips;
  a two-clip linearity check is reported.
* Head: counted per video with the real target and reference token counts. If
  the CPU attention kernel is not visible to the counter, the attention
  matrix-multiply term (2 x T_target x T_reference x attention_dim per
  reference) is added analytically and flagged.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import platform
import threading
import time
from datetime import datetime
from contextlib import nullcontext
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from lasana_osat.core import (
    X3D_XS_SPEC,
    LasanaRecord,
    _frame_cache_dir,
    _load_training_checkpoint,
    _resize_short_side_center_crop,
    _resolve_clip_count,
    _stratified_starts,
    canonical_lasana_task,
    compute_metrics,
    count_parameters,
    discover_lasana_records,
)
from lasana_osat.models import X3DXSStage4MultiRefRegressor
from lasana_osat.references import choose_train_reference_bank
from lasana_osat.trainer import CODE_VERSION as TRAINING_CODE_VERSION


BENCHMARK_CODE_VERSION = "2026-11-27-lasana-cpu-direct-video-benchmark-v10"

_NORM_MEAN = torch.tensor([0.45, 0.45, 0.45], dtype=torch.float32).view(1, 3, 1, 1, 1)
_NORM_STD = torch.tensor([0.225, 0.225, 0.225], dtype=torch.float32).view(1, 3, 1, 1, 1)


# -----------------------------------------------------------------------------
# Run-folder and configuration restoration
# -----------------------------------------------------------------------------


def _run_dir_candidates(config: dict, task: str) -> List[str]:
    """Run-folder names this checkpoint may have: the unified trainer's
    ``FullVideo_{task}_{mode}_seed{seed}`` first, then the legacy
    ``ExAQA_..._PRED{mode}_FUSE{fusion}_seed{seed}`` name of earlier runs."""
    prediction_mode = str(config.get("prediction_mode", "fused")).lower()
    fusion_mode = str(config.get("fusion_mode", "mean")).lower()
    seed = int(config.get("seed", 2))
    return [
        f"FullVideo_{task}_{prediction_mode}_seed{seed}",
        f"ExAQA_{task}_regression_only_DURoff_P2048_PRED{prediction_mode}_FUSE{fusion_mode}_seed{seed}",
    ]


DEFAULT_BENCHMARK_SUBDIR = "cpu_inference_benchmark"


def _benchmark_dir(run_dir, subdir: Optional[str] = None) -> Path:
    """Benchmark output folder inside a run folder (configurable so a rerun
    does not overwrite earlier results)."""
    return Path(run_dir) / str(subdir or DEFAULT_BENCHMARK_SUBDIR)


def _resolve_run_dir(config: dict, task: str) -> Path:
    explicit = config.get("run_dir")
    if explicit:
        return Path(explicit)
    root = Path(config["output_root"])
    candidates = _run_dir_candidates(config, task)
    for name in candidates:
        if (root / name).is_dir():
            return root / name
    raise FileNotFoundError(f"No run folder in {root}; looked for {candidates}. Set run_dir explicitly.")


def _inference_config(config: dict, checkpoint: dict) -> dict:
    """Use the full saved training config; override only paths and CPU keys."""
    saved = copy.deepcopy(checkpoint.get("config") or {})
    if not saved:
        raise RuntimeError(
            "The checkpoint has no saved config; the trained architecture and "
            "input protocol cannot be restored safely."
        )
    for key in ("lasana_root", "frame_cache_root", "annotation_dir", "camera"):
        if config.get(key) is not None:
            saved[key] = config[key]
    saved["amp"] = False
    saved["device"] = "cpu"
    saved["match_cache_jpeg"] = bool(config.get("match_cache_jpeg", False))
    saved["micro_batch_size_nograd"] = max(
        1,
        int(config.get("cpu_micro_batch_size", saved.get("micro_batch_size_nograd", 40))),
    )
    return saved


def _clean_id(value) -> str:
    text = str(value).strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    return text.strip("'\"")


# -----------------------------------------------------------------------------
# Direct video decoding with the trained run's input protocol
# -----------------------------------------------------------------------------


def _input_protocol(config: dict) -> dict:
    grid_fps = float(config.get("frame_grid_fps", X3D_XS_SPEC["grid_fps"]))
    square_size = int(config.get("frame_cache_size", X3D_XS_SPEC["cache_size"]))
    crop_size = int(config.get("crop_size", X3D_XS_SPEC["crop_size"]))
    backend = str(config.get("augmentation_backend", "cpu")).strip().lower()
    if crop_size > square_size:
        raise ValueError(f"crop_size={crop_size} exceeds frame_cache_size={square_size}.")
    if backend == "gpu":
        # torchvision centre crop used by the GPU evaluation path.
        offset = int(round((square_size - crop_size) / 2.0))
    else:
        # _center_crop_clip used by the CPU evaluation path.
        offset = (square_size - crop_size) // 2
    return {
        "grid_fps": grid_fps,
        "square_size": square_size,
        "crop_size": crop_size,
        "crop_offset": offset,
        "frames_per_clip": int(X3D_XS_SPEC["num_frames"]),
        "augmentation_backend": backend,
        "match_cache_jpeg": bool(config.get("match_cache_jpeg", False)),
        "jpeg_quality": int(config.get("frame_jpeg_quality", 90)),
        "eval_clips_per_video": config.get("eval_clips_per_video"),
        "eval_sample_ratio": config.get("eval_sample_ratio"),
        "max_eval_clips": config.get("max_eval_clips"),
    }


def decode_video_grid(video_path: str, protocol: dict) -> Tuple[np.ndarray, dict]:
    """Return RGB uint8 grid frames ``[N, 3, crop, crop]`` straight from video."""
    grid_fps = protocol["grid_fps"]
    square = protocol["square_size"]
    crop = protocol["crop_size"]
    offset = protocol["crop_offset"]
    min_frames = protocol["frames_per_clip"]
    match_jpeg = protocol["match_cache_jpeg"]
    jpeg_params = [cv2.IMWRITE_JPEG_QUALITY, protocol["jpeg_quality"]]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        source_fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fourcc_code = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        source_codec = "".join(chr((fourcc_code >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00 ")
        try:
            decode_backend = str(cap.getBackendName())
        except Exception:
            decode_backend = "unknown"
        try:
            decoder_threads = int(cap.get(getattr(cv2, "CAP_PROP_N_THREADS", 70)))
        except Exception:
            decoder_threads = -1
        if not np.isfinite(source_fps) or source_fps <= 0:
            source_fps = 20.0
        duration = total_frames / source_fps if total_frames > 0 else 0.0
        target_times = np.arange(0.0, max(duration, 1.0 / grid_fps), 1.0 / grid_fps)
        target_indices = np.unique(
            np.clip(
                np.rint(target_times * source_fps).astype(np.int64),
                0,
                max(total_frames - 1, 0),
            )
        ).tolist()

        frames = np.empty((max(len(target_indices), min_frames), 3, crop, crop), dtype=np.uint8)
        maximum = int(target_indices[-1])
        target_position = 0
        frame_index = 0
        saved = 0
        while frame_index <= maximum and target_position < len(target_indices):
            # read() == grab() + retrieve(); skipped frames avoid colour conversion.
            if not cap.grab():
                break
            if frame_index == target_indices[target_position]:
                ok, bgr = cap.retrieve()
                if not ok or bgr is None:
                    break
                square_bgr = _resize_short_side_center_crop(bgr, square)
                if match_jpeg:
                    encoded_ok, buffer = cv2.imencode(".jpg", square_bgr, jpeg_params)
                    if not encoded_ok:
                        raise RuntimeError(f"In-memory JPEG encoding failed: {video_path}")
                    square_bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
                # BGR -> RGB and HWC -> CHW in one copy into the preallocated grid.
                frames[saved] = square_bgr[
                    offset:offset + crop, offset:offset + crop, ::-1
                ].transpose(2, 0, 1)
                saved += 1
                target_position += 1
            frame_index += 1
    finally:
        cap.release()

    if saved == 0:
        raise RuntimeError(f"No frames could be decoded from {video_path}")
    if saved < min_frames:
        # Same padding rule as the trained run for very short recordings.
        frames[saved:min_frames] = frames[saved - 1]
        saved = min_frames

    try:
        source_file_mib = os.path.getsize(video_path) / float(2 ** 20)
    except OSError:
        source_file_mib = float("nan")
    metadata = {
        "source_fps": source_fps,
        "source_total_frames": total_frames,
        "source_duration_seconds": float(duration),
        "source_width": source_width,
        "source_height": source_height,
        "source_codec": source_codec,
        "source_file_mib": source_file_mib,
        "decode_backend": decode_backend,
        "decoder_threads_reported": decoder_threads,
        "grid_frames": int(saved),
    }
    return frames[:saved], metadata


def _evaluation_clip_starts(num_grid_frames: int, config: dict, frames_per_clip: int) -> np.ndarray:
    count = _resolve_clip_count(num_grid_frames, False, config)
    return _stratified_starts(num_grid_frames - frames_per_clip, count, randomize=False)


def _memory_format(name) -> torch.memory_format:
    value = str(name or "contiguous").strip().lower()
    if value in {"contiguous", "contiguous_format", "channels_first"}:
        return torch.contiguous_format
    if value in {"channels_last_3d", "channels_last"}:
        return torch.channels_last_3d
    raise ValueError("cpu_memory_format must be 'contiguous' or 'channels_last_3d'.")


def _set_backbone_memory_format(model, name) -> None:
    """Change only the storage layout of 5-D backbone weights (values unchanged)."""
    model.backbone.to(memory_format=_memory_format(name))


def _clips_to_model_input(
    frames: np.ndarray,
    starts: np.ndarray,
    frames_per_clip: int,
    memory_format: torch.memory_format = torch.contiguous_format,
) -> torch.Tensor:
    """Gather ``[B, T, C, H, W]`` uint8 clips and return normalized float32 ``[B, C, T, H, W]``."""
    index = starts.reshape(-1, 1) + np.arange(frames_per_clip).reshape(1, -1)
    gathered = torch.from_numpy(frames[index])
    batch, time_steps, channels, height, width = gathered.shape
    x = torch.empty(
        (batch, channels, time_steps, height, width),
        dtype=torch.float32,
        memory_format=memory_format,
    )
    x.copy_(gathered.permute(0, 2, 1, 3, 4))
    x.div_(255.0).sub_(_NORM_MEAN).div_(_NORM_STD)
    return x


def _prepared_video(record: LasanaRecord, protocol: dict, config: dict) -> dict:
    t0 = time.perf_counter()
    frames, metadata = decode_video_grid(record.video_path, protocol)
    decode_seconds = time.perf_counter() - t0
    starts = _evaluation_clip_starts(frames.shape[0], config, protocol["frames_per_clip"])
    duration_seconds = float(frames.shape[0] / max(protocol["grid_fps"], 1e-8))
    return {
        "record": record,
        "frames": frames,
        "starts": starts,
        "num_clips": int(len(starts)),
        "decode_seconds": decode_seconds,
        "duration_seconds": duration_seconds,
        **metadata,
    }


def _cached_grid_frame_count(record: LasanaRecord, config: dict) -> Optional[int]:
    """Read only the cache metadata (no frames) to verify grid length."""
    if not config.get("frame_cache_root"):
        return None
    metadata_path = _frame_cache_dir(
        config["lasana_root"], record.task, str(config.get("camera", "left")), record.recording_id, config
    ) / "metadata.json"
    if not metadata_path.exists():
        return None
    try:
        return int(json.loads(metadata_path.read_text(encoding="utf-8")).get("saved_frames"))
    except Exception:
        return None


# -----------------------------------------------------------------------------
# CPU threading and environment
# -----------------------------------------------------------------------------

# Captured once per interpreter; importlib.reload keeps this value, so a previous
# run that changed the thread count cannot redefine the PyTorch default.
if "_INITIAL_TORCH_THREADS" not in globals():
    _INITIAL_TORCH_THREADS = torch.get_num_threads()


def _container_frame_count(record: LasanaRecord) -> int:
    """Frame count from the video container header (no decoding)."""
    capture = cv2.VideoCapture(str(record.video_path))
    try:
        return int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        capture.release()


def _select_records_by_length(records: List[LasanaRecord], config: dict, count) -> List[LasanaRecord]:
    """Keep ``count`` recordings spread over the length range.

    Recordings are ranked by 2.5-Hz grid length from the frame-cache metadata
    (or, if any metadata file is missing, by container frame count, so one unit
    is used throughout). The shortest and longest are always kept and the rest
    are taken at evenly spaced ranks, so ``count=3`` gives shortest, median, and
    longest. ``None`` or a count of at least the split size keeps everything.
    """
    if count is None or int(count) <= 0 or int(count) >= len(records):
        return list(records)
    count = int(count)
    lengths = [_cached_grid_frame_count(r, config) for r in records]
    unit = "grid frames"
    if any(not value for value in lengths):
        lengths = [_container_frame_count(r) for r in records]
        unit = "container frames"
    ranked = sorted(zip(records, lengths), key=lambda item: (item[1], str(item[0].recording_id)))
    if count == 1:
        positions = [(len(ranked) - 1) // 2]
    else:
        positions = sorted({int(round(k * (len(ranked) - 1) / (count - 1))) for k in range(count)})
    selected = [ranked[p] for p in positions]
    print(
        f"[SUBSET] {len(selected)} of {len(records)} recordings by length ({unit}): "
        + ", ".join(f"{record.recording_id}={length}" for record, length in selected)
    )
    return [record for record, _ in selected]


def _physical_cores() -> Optional[int]:
    try:
        import psutil  # optional

        value = psutil.cpu_count(logical=False)
        return int(value) if value else None
    except Exception:
        return None


def _resolve_thread_settings(requested, sweep_best: Optional[Dict[int, dict]] = None) -> List[int]:
    """Resolve thread tokens to integers.

    ``None``/``"default"`` = PyTorch default, ``"physical"`` = physical cores,
    ``"logical"`` = logical CPUs, ``"fastest"`` = thread count with the lowest
    ms/clip in the settings sweep, or explicit integers. Duplicates and counts
    above the logical CPU count are dropped.
    """
    logical = os.cpu_count() or _INITIAL_TORCH_THREADS
    values = requested if isinstance(requested, (list, tuple)) else [requested]
    resolved: List[int] = []
    for value in values:
        token = "default" if value is None else str(value).strip().lower()
        if token == "default":
            count = _INITIAL_TORCH_THREADS
        elif token == "physical":
            count = _physical_cores() or _INITIAL_TORCH_THREADS
        elif token == "logical":
            count = logical
        elif token == "fastest":
            if not sweep_best:
                raise ValueError("'fastest' requires cpu_settings_file written by sweep_cpu_settings().")
            count = min(sweep_best, key=lambda threads: sweep_best[threads]["ms_per_clip"])
        else:
            count = int(value)
        count = max(1, int(count))
        if count > logical:
            print(f"[THREADS] Skipping {count} threads: only {logical} logical CPUs are available.")
            continue
        if count not in resolved:
            resolved.append(count)
    if not resolved:
        raise ValueError(f"No usable thread settings resolved from {requested!r}.")
    return resolved


def _load_sweep_settings(path) -> Tuple[Optional[Dict[int, dict]], Optional[dict]]:
    """Read the fastest micro-batch size and memory format per thread count."""
    if not path:
        return None, None
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"CPU settings file not found: {path}. Run RUN_MODE='sweep' first "
            "or set use_sweep_settings=False."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    best = {
        int(threads): value
        for threads, value in (payload.get("best_by_threads") or {}).items()
    }
    if not best:
        raise RuntimeError(f"{path} has no 'best_by_threads' entries; rerun the sweep.")
    return best, payload.get("environment")


def _thread_configs(
    eval_config: dict,
    thread_settings: Sequence[int],
    sweep_best: Optional[Dict[int, dict]],
) -> Dict[int, dict]:
    """One execution profile per thread count; inputs and model are identical."""
    profiles: Dict[int, dict] = {}
    for threads in thread_settings:
        profile = {
            "micro_batch_size_nograd": int(eval_config["micro_batch_size_nograd"]),
            "cpu_memory_format": str(eval_config["cpu_memory_format"]),
            "cpu_settings_source": "runner",
        }
        if sweep_best is not None:
            if threads in sweep_best:
                profile = {
                    "micro_batch_size_nograd": int(sweep_best[threads]["micro_batch_size"]),
                    "cpu_memory_format": str(sweep_best[threads]["cpu_memory_format"]),
                    "cpu_settings_source": "sweep",
                }
            else:
                print(
                    f"[THREADS] {threads} threads were not in the sweep; using runner "
                    f"micro-batch={profile['micro_batch_size_nograd']} and "
                    f"format={profile['cpu_memory_format']}."
                )
        profiles[int(threads)] = {**eval_config, **profile}
    return profiles


class _ThreadState:
    """Apply a thread/micro-batch/memory-format profile and warm up once after
    each actual change, so switches never land inside a timed pass."""

    def __init__(self):
        self.active: Optional[Tuple[int, int, str]] = None

    def activate(self, threads: int, model, video: dict, protocol: dict, config: dict) -> None:
        micro = max(1, int(config.get("micro_batch_size_nograd", 40)))
        format_name = str(config.get("cpu_memory_format", "contiguous")).strip().lower()
        key = (int(threads), micro, format_name)
        if self.active == key:
            return
        torch.set_num_threads(int(threads))
        _set_backbone_memory_format(model, format_name)
        with torch.inference_mode():
            model.backbone(
                _clips_to_model_input(
                    video["frames"], video["starts"][:micro], protocol["frames_per_clip"],
                    _memory_format(format_name),
                )
            )
        self.active = key


def _cpu_details() -> dict:
    """CPU model, nominal and maximum clock, from the operating system where possible."""
    details: Dict[str, object] = {
        "cpu_name": None,
        "cpu_nominal_mhz": None,
        "cpu_max_mhz": None,
        "cpu_current_mhz": None,
    }
    system = platform.system()
    if system == "Windows":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            details["cpu_name"] = str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
            details["cpu_nominal_mhz"] = int(winreg.QueryValueEx(key, "~MHz")[0])
        except Exception:
            pass
    elif system == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    details["cpu_name"] = line.split(":", 1)[1].strip()
                    break
        except Exception:
            pass
    elif system == "Darwin":
        try:
            import subprocess

            details["cpu_name"] = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
        except Exception:
            pass
    if not details["cpu_name"]:
        try:
            import cpuinfo  # optional: pip install py-cpuinfo

            details["cpu_name"] = str(cpuinfo.get_cpu_info().get("brand_raw") or "")
        except Exception:
            pass
    if not details["cpu_name"]:
        details["cpu_name"] = platform.processor() or "unknown"
    try:
        import psutil

        frequency = psutil.cpu_freq()
        if frequency is not None:
            details["cpu_max_mhz"] = float(frequency.max) if frequency.max else None
            details["cpu_current_mhz"] = float(frequency.current) if frequency.current else None
    except Exception:
        pass
    return details


def _cpu_name() -> str:
    return str(_cpu_details()["cpu_name"])


def _ram_total_gib() -> Optional[float]:
    try:
        import psutil

        return float(psutil.virtual_memory().total) / float(2 ** 30)
    except Exception:
        return None


def _torch_parallel_info() -> Tuple[str, str]:
    """Return PyTorch's parallel-backend summary and the full parallel_info text."""
    try:
        text = str(torch.__config__.parallel_info())
    except Exception:
        return "unknown", ""
    keep = [
        line.strip()
        for line in text.splitlines()
        if any(token in line for token in ("parallel backend", "MKL", "OpenMP", "oneDNN", "MKLDNN"))
    ]
    return "; ".join(keep) if keep else "unknown", text


def _opencv_video_io() -> str:
    """Video I/O lines of the OpenCV build (FFmpeg and library versions)."""
    try:
        text = cv2.getBuildInformation()
    except Exception:
        return "unknown"
    keep: List[str] = []
    inside = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("Video I/O"):
            inside = True
            continue
        if inside:
            if stripped and not line.startswith("    "):
                break
            if stripped:
                keep.append(" ".join(stripped.split()))
    return "; ".join(keep) if keep else "unknown"


_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "KMP_AFFINITY",
    "OMP_PROC_BIND",
    "CUDA_VISIBLE_DEVICES",
)


def _environment(config: dict) -> dict:
    cpu = _cpu_details()
    parallel_summary, parallel_full = _torch_parallel_info()
    try:
        import psutil

        psutil_version = psutil.__version__
    except Exception:
        psutil_version = "not installed"
    return {
        "benchmark_code_version": BENCHMARK_CODE_VERSION,
        "training_code_version": TRAINING_CODE_VERSION,
        # Hardware
        "cpu_name": cpu["cpu_name"],
        "cpu_nominal_mhz": cpu["cpu_nominal_mhz"],
        "cpu_max_mhz": cpu["cpu_max_mhz"],
        "cpu_current_mhz": cpu["cpu_current_mhz"],
        "physical_cores": _physical_cores(),
        "logical_cpus": os.cpu_count(),
        "ram_total_gib": _ram_total_gib(),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "platform": platform.platform(),
        "cuda_available": bool(torch.cuda.is_available()),
        # Software
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "opencv_version": cv2.__version__,
        "psutil_version": psutil_version,
        "torch_parallel_backend": parallel_summary,
        "torch_parallel_info": parallel_full,
        "torch_default_threads": _INITIAL_TORCH_THREADS,
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "torch_thread_control": "torch.set_num_threads(n) per setting; inter-op threads left at default",
        "mkldnn_available": bool(torch.backends.mkldnn.is_available()),
        "mkl_available": bool(getattr(torch.backends, "mkl", None) and torch.backends.mkl.is_available()),
        "opencv_num_threads": cv2.getNumThreads(),
        "opencv_video_io": _opencv_video_io(),
        **{f"env_{name}": os.environ.get(name, "") for name in _THREAD_ENV_VARS},
        "cpu_memory_format": str(config.get("cpu_memory_format", "contiguous")),
        "precision": "float32 (no autocast)",
    }


# -----------------------------------------------------------------------------
# FLOP helpers
# -----------------------------------------------------------------------------


def _math_sdpa_context():
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        return sdpa_kernel(SDPBackend.MATH)
    except Exception:
        return nullcontext()


def _count_flops(fn: Callable[[], object]) -> Tuple[int, Dict[str, int]]:
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError as exc:
        raise ImportError("torch.utils.flop_counter requires PyTorch >= 2.1.") from exc
    counter = FlopCounterMode(display=False)
    with torch.no_grad(), counter:
        fn()
    per_op = {
        str(op): int(value)
        for op, value in counter.get_flop_counts().get("Global", {}).items()
    }
    return int(counter.get_total_flops()), per_op


def _describe(values: Sequence[float], prefix: str) -> Dict[str, float]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return {}
    return {
        f"{prefix}_mean": float(np.mean(array)),
        f"{prefix}_sd": float(np.std(array, ddof=1)) if array.size > 1 else float("nan"),
        f"{prefix}_median": float(np.median(array)),
        f"{prefix}_min": float(np.min(array)),
        f"{prefix}_max": float(np.max(array)),
    }


# -----------------------------------------------------------------------------
# Memory measurement (sampled process resident memory)
# -----------------------------------------------------------------------------

_MIB = float(2 ** 20)
_MEMORY_MODES = {"separate_pass", "during_timing", "off"}
if "_PSUTIL_WARNING_SHOWN" not in globals():
    _PSUTIL_WARNING_SHOWN = False


def _psutil_process():
    global _PSUTIL_WARNING_SHOWN
    try:
        import psutil

        return psutil.Process(os.getpid())
    except Exception:
        if not _PSUTIL_WARNING_SHOWN:
            print("[MEMORY WARNING] psutil is not installed; memory columns will be NaN (pip install psutil).")
            _PSUTIL_WARNING_SHOWN = True
        return None


def _current_rss_mib() -> float:
    process = _psutil_process()
    return float(process.memory_info().rss) / _MIB if process is not None else float("nan")


def _lifetime_peak_rss_mib() -> float:
    """Process lifetime peak: Windows peak working set, or Linux ru_maxrss."""
    process = _psutil_process()
    if process is not None:
        peak = getattr(process.memory_info(), "peak_wset", None)
        if peak:
            return float(peak) / _MIB
    try:
        import resource

        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        return float("nan")


def _tensor_mib(tensors) -> float:
    return float(sum(t.numel() * t.element_size() for t in tensors)) / _MIB


def _memory_settings(config: dict) -> Tuple[str, float]:
    mode = str(config.get("memory_mode", "separate_pass")).strip().lower()
    if mode not in _MEMORY_MODES:
        raise ValueError(f"memory_mode must be one of {sorted(_MEMORY_MODES)}.")
    interval = max(0.5, float(config.get("memory_sample_interval_ms", 2.0))) / 1000.0
    return mode, interval


class _PeakRSSMonitor:
    """Sample process resident memory in a background thread."""

    def __init__(self, interval_seconds: float):
        self.interval = float(interval_seconds)
        self.process = _psutil_process()
        self.baseline = float("nan")
        self.peak = float("nan")
        self.samples = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _rss(self) -> float:
        return float(self.process.memory_info().rss)

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            value = self._rss()
            if value > self.peak:
                self.peak = value
            self.samples += 1

    def __enter__(self):
        if self.process is not None:
            gc.collect()
            self.baseline = self._rss()
            self.peak = self.baseline
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> bool:
        if self.process is not None and self._thread is not None:
            self._stop.set()
            self._thread.join()
            self.peak = max(self.peak, self._rss())
        return False

    def result(self) -> dict:
        return {
            "rss_before_mib": self.baseline / _MIB,
            "peak_rss_mib": self.peak / _MIB,
            "peak_rss_increase_mib": (self.peak - self.baseline) / _MIB,
            "memory_samples": int(self.samples),
        }


def _empty_memory() -> dict:
    return {
        "rss_before_mib": float("nan"),
        "peak_rss_mib": float("nan"),
        "peak_rss_increase_mib": float("nan"),
        "memory_samples": 0,
    }


def _setting_tag(threads: int, micro: int, memory_format: str) -> str:
    layout = "cl3d" if _memory_format(memory_format) == torch.channels_last_3d else "contig"
    return f"t{int(threads)}_mb{int(micro)}_{layout}"


# -----------------------------------------------------------------------------
# Timed model passes
# -----------------------------------------------------------------------------


def _timed_backbone_features(model, video: dict, protocol: dict, config: dict) -> Tuple[torch.Tensor, float, float]:
    micro = max(1, int(config.get("micro_batch_size_nograd", 40)))
    memory_format = _memory_format(config.get("cpu_memory_format"))
    starts = video["starts"]
    tensorize_seconds = 0.0
    backbone_seconds = 0.0
    outputs: List[torch.Tensor] = []
    for first in range(0, len(starts), micro):
        t0 = time.perf_counter()
        x = _clips_to_model_input(
            video["frames"], starts[first:first + micro], protocol["frames_per_clip"], memory_format
        )
        t1 = time.perf_counter()
        outputs.append(model.backbone(x).float())
        t2 = time.perf_counter()
        tensorize_seconds += t1 - t0
        backbone_seconds += t2 - t1
    t3 = time.perf_counter()
    features = torch.cat(outputs, dim=0)
    backbone_seconds += time.perf_counter() - t3
    return features, tensorize_seconds, backbone_seconds


def _run_head(model, target_features, bank: dict):
    return model.head(target_features, bank["features"], bank["scores_norm"], return_details=False)


def _memory_pass(
    model,
    video: dict,
    protocol: dict,
    setting_config: dict,
    interval: float,
    bank: Optional[dict] = None,
) -> dict:
    """One untimed inference pass under the memory sampler."""
    with _PeakRSSMonitor(interval) as monitor:
        with torch.inference_mode():
            features, _, _ = _timed_backbone_features(model, video, protocol, setting_config)
            if bank is not None:
                _run_head(model, features, bank)
        del features
    return monitor.result()


_VIDEO_METADATA_KEYS = (
    "source_fps",
    "source_total_frames",
    "source_duration_seconds",
    "source_width",
    "source_height",
    "source_codec",
    "source_file_mib",
    "decode_backend",
    "decoder_threads_reported",
    "grid_frames",
    "num_clips",
    "duration_seconds",
)
_TRIAL_KEYS = (
    "decode_seconds",
    "tensorize_seconds",
    "backbone_seconds",
    "head_seconds",
    "end_to_end_seconds",
)


def _warm_subset(video: dict, clips: int, frames_per_clip: int) -> dict:
    """Small copy of the first clips of a decoded video, used only for untimed
    warm-ups after a thread switch, so the full frame grid need not stay in memory."""
    starts = np.asarray(video["starts"][: max(1, int(clips))]).copy()
    last = int(starts.max()) + int(frames_per_clip)
    return {"frames": video["frames"][:last].copy(), "starts": starts}


def _end_to_end_trial(
    model,
    record: LasanaRecord,
    protocol: dict,
    eval_config: dict,
    setting_config: dict,
    bank: Optional[dict] = None,
    video: Optional[dict] = None,
) -> dict:
    """One end-to-end scoring trial, timed with one wall clock.

    With ``video=None`` the source file is decoded inside the trial (the default
    protocol). With a decoded ``video`` the earlier decode time is added instead
    (the v9 behaviour, kept for comparison). ``bank=None`` encodes the clips only,
    as for a reference recording.
    """
    start = time.perf_counter()
    if video is None:
        video = _prepared_video(record, protocol, eval_config)
        decode_seconds = float(video["decode_seconds"])
        reused_decode = 0.0
    else:
        decode_seconds = float(video["decode_seconds"])
        reused_decode = decode_seconds
    head_seconds = 0.0
    output = None
    with torch.inference_mode():
        features, tensorize_seconds, backbone_seconds = _timed_backbone_features(
            model, video, protocol, setting_config
        )
        if bank is not None:
            t0 = time.perf_counter()
            output = _run_head(model, features, bank)
            head_seconds = time.perf_counter() - t0
    end_to_end_seconds = time.perf_counter() - start + reused_decode
    return {
        "video": video,
        "features": features,
        "output": output,
        "decode_seconds": decode_seconds,
        "tensorize_seconds": float(tensorize_seconds),
        "backbone_seconds": float(backbone_seconds),
        "head_seconds": float(head_seconds),
        "end_to_end_seconds": float(end_to_end_seconds),
    }


def _memory_pass_end_to_end(
    model,
    record: LasanaRecord,
    protocol: dict,
    eval_config: dict,
    setting_config: dict,
    interval: float,
    bank: Optional[dict] = None,
) -> dict:
    """One untimed end-to-end trial (decoding included) under the memory sampler."""
    gc.collect()
    with _PeakRSSMonitor(interval) as monitor:
        trial = _end_to_end_trial(model, record, protocol, eval_config, setting_config, bank=bank)
        del trial
    return monitor.result()


def _summarize_trials(trials: Sequence[dict]) -> dict:
    """Median of every timed component across trials, plus the spread of end-to-end time."""
    summary: Dict[str, object] = {}
    for key in _TRIAL_KEYS:
        values = np.asarray([float(trial[key]) for trial in trials], dtype=np.float64)
        summary[f"{key}_median"] = float(np.median(values))
    end_to_end = np.asarray([float(t["end_to_end_seconds"]) for t in trials], dtype=np.float64)
    summary["end_to_end_seconds_min"] = float(end_to_end.min())
    summary["end_to_end_seconds_max"] = float(end_to_end.max())
    summary["end_to_end_seconds_trials"] = json.dumps([round(float(v), 4) for v in end_to_end])
    summary["timed_trials"] = int(len(trials))
    return summary



def _backbone_flops_per_clip(model, video: dict, protocol: dict) -> dict:
    one_clip = _clips_to_model_input(video["frames"], video["starts"][:1], protocol["frames_per_clip"])
    flops_one, per_op = _count_flops(lambda: model.backbone(one_clip))
    result = {
        "backbone_input_shape_per_clip": list(one_clip.shape[1:]),
        "backbone_flops_per_clip": flops_one,
        "backbone_gflops_per_clip": flops_one / 1e9,
        "backbone_flops_by_op": per_op,
        "backbone_linearity_check": "not_run",
    }
    if len(video["starts"]) >= 2:
        two_clips = _clips_to_model_input(video["frames"], video["starts"][:2], protocol["frames_per_clip"])
        flops_two, _ = _count_flops(lambda: model.backbone(two_clips))
        linear = abs(flops_two - 2 * flops_one) <= 1e-6 * max(1, flops_two)
        result["backbone_linearity_check"] = (
            "passed" if linear else f"FAILED: 2 clips={flops_two}, 2 x 1 clip={2 * flops_one}"
        )
        if not linear:
            print(f"[FLOPS WARNING] {result['backbone_linearity_check']}")
    return result


def _head_flops(model, target_features: torch.Tensor, flop_bank: dict) -> Tuple[int, str]:
    target = target_features.clone()  # ordinary tensor outside inference mode
    with _math_sdpa_context():
        total, per_op = _count_flops(lambda: _run_head(model, target, flop_bank))
    attention_counted = any(
        ("bmm" in name) or ("scaled_dot_product" in name) or ("attention" in name)
        for name, value in per_op.items()
        if value > 0
    )
    if attention_counted:
        return total, "counted"
    attention_dim = int(model.head.attention_dim)
    analytic = sum(
        2 * int(target.shape[0]) * int(reference.shape[0]) * attention_dim
        for reference in flop_bank["features"]
    )
    return total + analytic, "analytic_attention_added"


# -----------------------------------------------------------------------------
# Shared run restoration
# -----------------------------------------------------------------------------


def _load_run(config: dict) -> dict:
    config = copy.deepcopy(config)
    task = canonical_lasana_task(config["task_name"])
    seed = int(config.get("seed", 2))
    camera = str(config.get("camera", "left")).lower()
    config["camera"] = camera
    # 0 keeps OpenCV resize single-threaded (as in the trained run) so no idle
    # OpenCV worker threads compete with the timed PyTorch passes.
    cv2.setNumThreads(int(config.get("opencv_threads", 0)))

    run_dir = _resolve_run_dir(config, task)
    checkpoint_path = run_dir / "best_model.pth"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Trained checkpoint not found: {checkpoint_path}")
    output_dir = _benchmark_dir(run_dir, config.get("benchmark_subdir"))
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = _load_training_checkpoint(checkpoint_path, torch.device("cpu"))
    eval_config = _inference_config(config, checkpoint)
    eval_config["cpu_memory_format"] = str(config.get("cpu_memory_format", "contiguous"))
    _memory_format(eval_config["cpu_memory_format"])  # validate early
    protocol = _input_protocol(eval_config)
    score_mean = float(checkpoint["score_mean"])
    score_std = float(checkpoint["score_std"])

    root = str(eval_config["lasana_root"])
    records = discover_lasana_records(
        root,
        task,
        camera=camera,
        annotation_dir=eval_config.get("annotation_dir"),
        require_all_videos=bool(eval_config.get("require_all_videos", True)),
    )
    train_records_all = [r for r in records if r.split == "train"]

    # Protocol guard: normalization must come from the official TRAIN split.
    recomputed_mean = float(np.mean([r.score for r in train_records_all]))
    recomputed_std = max(float(np.std([r.score for r in train_records_all], ddof=0)), 1e-8)
    if not (
        math.isclose(recomputed_mean, score_mean, rel_tol=1e-6, abs_tol=1e-6)
        and math.isclose(recomputed_std, score_std, rel_tol=1e-6, abs_tol=1e-6)
    ):
        raise RuntimeError(
            "Checkpoint score normalization does not match the official training split: "
            f"checkpoint=({score_mean}, {score_std}), recomputed=({recomputed_mean}, {recomputed_std})."
        )

    saved_reference_ids = checkpoint.get("reference_ids")
    if not saved_reference_ids:
        raise RuntimeError("The checkpoint does not store reference_ids.")
    reference_records = choose_train_reference_bank(
        train_records_all,
        num_references=len(saved_reference_ids),
        strategy=str(eval_config.get("reference_selection", "top")),
        explicit_ids=saved_reference_ids,
    )

    model = X3DXSStage4MultiRefRegressor(eval_config)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model = model.to(torch.device("cpu")).eval()
    _set_backbone_memory_format(model, eval_config["cpu_memory_format"])

    return {
        "config": config,
        "task": task,
        "seed": seed,
        "run_dir": run_dir,
        "output_dir": output_dir,
        "checkpoint": checkpoint,
        "eval_config": eval_config,
        "protocol": protocol,
        "score_mean": score_mean,
        "score_std": score_std,
        "records": records,
        "train_records_all": train_records_all,
        "reference_records": reference_records,
        "model": model,
    }


# -----------------------------------------------------------------------------
# Optional settings sweep (run once per machine, before the full benchmark)
# -----------------------------------------------------------------------------


def sweep_cpu_settings(config: dict) -> pd.DataFrame:
    """Time the X3D-XS backbone on a fixed clip budget from the first reference
    recording (training split) across thread counts, micro-batch sizes, and
    weight/input memory layouts. Inputs, precision, and predictions are
    unchanged by every setting; only execution speed differs.
    """
    run = _load_run(config)
    model, protocol = run["model"], run["protocol"]
    eval_config = run["eval_config"]
    print(f"\n{'=' * 100}\nCPU settings sweep | {run['task']} | seed {run['seed']}\n{'=' * 100}")

    video = _prepared_video(run["reference_records"][0], protocol, eval_config)
    budget = max(1, min(int(config.get("sweep_clips", 80)), video["num_clips"]))
    sweep_video = {**video, "starts": video["starts"][:budget], "num_clips": budget}
    threads = _resolve_thread_settings(config.get("sweep_threads", [1, "physical"]))
    micro_sizes = [max(1, int(v)) for v in config.get("sweep_micro_batch_sizes", [8, 16, 40])]
    formats = [str(v).strip().lower() for v in config.get("sweep_memory_formats", ["contiguous", "channels_last_3d"])]
    repeats = max(1, int(config.get("sweep_repeats", 3)))
    memory_mode, memory_interval = _memory_settings(config)

    baseline: Optional[torch.Tensor] = None
    rows: List[dict] = []
    for memory_format in formats:
        _set_backbone_memory_format(model, memory_format)
        for thread_count in threads:
            torch.set_num_threads(thread_count)
            for micro in micro_sizes:
                setting_config = {
                    **eval_config,
                    "micro_batch_size_nograd": micro,
                    "cpu_memory_format": memory_format,
                }
                timings: List[float] = []
                with torch.inference_mode():
                    _timed_backbone_features(model, sweep_video, protocol, setting_config)  # warm-up
                    for _ in range(repeats):
                        gc.collect()
                        features, _, seconds = _timed_backbone_features(
                            model, sweep_video, protocol, setting_config
                        )
                        timings.append(seconds)
                    if baseline is None:
                        baseline = features.clone()
                    max_feature_difference = float((features - baseline).abs().max())
                seconds = float(np.median(timings))
                memory = (
                    _memory_pass(model, sweep_video, protocol, setting_config, memory_interval)
                    if memory_mode != "off"
                    else _empty_memory()
                )
                rows.append(
                    {
                        "setting_tag": _setting_tag(thread_count, micro, memory_format),
                        "cpu_memory_format": memory_format,
                        "torch_threads": thread_count,
                        "micro_batch_size": micro,
                        "clips": budget,
                        "median_seconds": seconds,
                        "ms_per_clip": 1000.0 * seconds / budget,
                        "clips_per_second": budget / max(seconds, 1e-12),
                        "max_abs_feature_difference_vs_first_setting": max_feature_difference,
                        **memory,
                    }
                )
                print(
                    f"format={memory_format:<16} threads={thread_count:>3} micro={micro:>3} | "
                    f"{rows[-1]['ms_per_clip']:.2f} ms/clip | peak RSS {memory['peak_rss_mib']:.0f} MiB "
                    f"(+{memory['peak_rss_increase_mib']:.0f}) | max feature diff {max_feature_difference:.2e}"
                )

    _set_backbone_memory_format(model, "contiguous")
    torch.set_num_threads(_INITIAL_TORCH_THREADS)
    table = pd.DataFrame(rows).sort_values(["torch_threads", "ms_per_clip"]).reset_index(drop=True)
    best = table.loc[table.groupby("torch_threads")["ms_per_clip"].idxmin()].reset_index(drop=True)
    single = best.loc[best["torch_threads"] == 1, "ms_per_clip"]
    if not single.empty:
        best["speedup_vs_1_thread"] = float(single.iloc[0]) / best["ms_per_clip"]
    output_path = Path(config.get("sweep_output_path") or (Path(config["output_root"]) / "cpu_settings_sweep.csv"))
    table.to_csv(output_path, index=False)
    print("\nFastest setting per thread count:")
    print(best.to_string(index=False))
    fastest = best.loc[best["ms_per_clip"].idxmin()]
    print(
        f"Fastest overall: threads={int(fastest['torch_threads'])}, "
        f"micro-batch={int(fastest['micro_batch_size'])}, format={fastest['cpu_memory_format']} "
        f"({fastest['ms_per_clip']:.2f} ms/clip)"
    )
    settings_path = output_path.with_suffix(".json")
    with open(settings_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "environment": _environment(eval_config),
                "input_protocol": protocol,
                "sweep_recording_id": run["reference_records"][0].recording_id,
                "sweep_clips": budget,
                "sweep_repeats": repeats,
                "best_by_threads": {
                    str(int(row.torch_threads)): {
                        "micro_batch_size": int(row.micro_batch_size),
                        "cpu_memory_format": str(row.cpu_memory_format),
                        "ms_per_clip": float(row.ms_per_clip),
                    }
                    for row in best.itertuples(index=False)
                },
            },
            handle,
            indent=2,
            default=str,
        )
    environment_table = pd.DataFrame(
        [{"item": key, "value": str(value)} for key, value in _environment(eval_config).items()]
        + [{"item": f"protocol_{key}", "value": str(value)} for key, value in protocol.items()]
        + [
            {"item": "sweep_recording_id", "value": run["reference_records"][0].recording_id},
            {"item": "sweep_clips", "value": str(budget)},
            {"item": "sweep_repeats", "value": str(repeats)},
            {"item": "memory_mode", "value": memory_mode},
            {"item": "memory_sample_interval_ms", "value": str(memory_interval * 1000.0)},
        ]
    )
    sheets: Dict[str, pd.DataFrame] = {
        "README": _readme_table(sweep=True),
        "environment": environment_table,
        "best_by_threads": best,
        "all_settings": table,
    }
    for thread_count, group in table.groupby("torch_threads"):
        sheets[f"threads_{int(thread_count)}"] = group.sort_values("ms_per_clip").reset_index(drop=True)
    workbook_path = _write_workbook(sheets, output_path.with_suffix(".xlsx"))
    print(f"Saved: {output_path}\nSaved: {settings_path}\nSaved: {workbook_path}")
    return table


# -----------------------------------------------------------------------------
# Reference caching (one-off) and per-video inference
# -----------------------------------------------------------------------------


def _timed_reference_bank(
    *,
    model,
    reference_records: Sequence[LasanaRecord],
    protocol: dict,
    config: dict,
    score_mean: float,
    score_std: float,
    backbone_flops_per_clip: int,
    thread_configs: Dict[int, dict],
    thread_state: _ThreadState,
    first_video: dict,
    memory_mode: str,
    memory_interval: float,
    timing_repeats: int = 1,
    repeat_decode: bool = True,
    memory_scope: str = "end_to_end",
) -> Tuple[dict, pd.DataFrame]:
    """Encode the reference recordings once per model (cached bank), timing the
    one-off cost with the same end-to-end trial protocol as target recordings."""
    features: List[torch.Tensor] = []
    rows: List[dict] = []
    normalized_scores: List[float] = []
    clip_counts: List[int] = []
    repeats = max(1, int(timing_repeats))
    warm_clips = max(int(c["micro_batch_size_nograd"]) for c in thread_configs.values())

    for index, record in enumerate(reference_records):
        # Untimed first read of the file; timed trials then read it from the OS cache.
        video = first_video if index == 0 else _prepared_video(record, protocol, config)
        first_decode_seconds = float(video["decode_seconds"])
        metadata = {key: video[key] for key in _VIDEO_METADATA_KEYS}
        warm_video = _warm_subset(video, warm_clips, protocol["frames_per_clip"])
        stored_features: Optional[torch.Tensor] = None
        for thread_count, setting_config in thread_configs.items():
            thread_state.activate(thread_count, model, warm_video, protocol, setting_config)
            if stored_features is None:
                with torch.inference_mode():
                    stored_features, _, _ = _timed_backbone_features(model, video, protocol, setting_config)
            trials: List[dict] = []
            memory = _empty_memory()
            for repeat in range(repeats):
                gc.collect()
                sample_memory = memory_mode == "during_timing" and repeat == 0
                monitor = _PeakRSSMonitor(memory_interval) if sample_memory else nullcontext()
                with monitor:
                    trial = _end_to_end_trial(
                        model, record, protocol, config, setting_config,
                        bank=None, video=None if repeat_decode else video,
                    )
                if sample_memory:
                    memory = monitor.result()
                trials.append({key: trial[key] for key in _TRIAL_KEYS})
                del trial
            if memory_mode == "separate_pass":
                if memory_scope == "end_to_end":
                    memory = _memory_pass_end_to_end(
                        model, record, protocol, config, setting_config, memory_interval
                    )
                else:
                    memory = _memory_pass(model, video, protocol, setting_config, memory_interval)
            timing = _summarize_trials(trials)
            rows.append(
                {
                    "setting_tag": _setting_tag(
                        thread_count, setting_config["micro_batch_size_nograd"], setting_config["cpu_memory_format"]
                    ),
                    "torch_threads": thread_count,
                    "torch_threads_actual": torch.get_num_threads(),
                    "micro_batch_size": int(setting_config["micro_batch_size_nograd"]),
                    "cpu_memory_format": setting_config["cpu_memory_format"],
                    "reference_id": record.recording_id,
                    "reference_score": float(record.score),
                    **metadata,
                    "cached_grid_frames": _cached_grid_frame_count(record, config),
                    "first_decode_seconds_untimed": first_decode_seconds,
                    "repeat_decode": bool(repeat_decode),
                    **timing,
                    # v9 column names, now medians across trials
                    "decode_seconds_excluded": timing["decode_seconds_median"],
                    "tensorize_seconds_excluded": timing["tensorize_seconds_median"],
                    "backbone_seconds": timing["backbone_seconds_median"],
                    "end_to_end_seconds": timing["end_to_end_seconds_median"],
                    "backbone_gflops": video["num_clips"] * backbone_flops_per_clip / 1e9,
                    "decoded_grid_mib": video["frames"].nbytes / _MIB,
                    "reference_features_mib": _tensor_mib([stored_features]),
                    "memory_mode": memory_mode,
                    "memory_scope": memory_scope,
                    **memory,
                }
            )
        features.append(stored_features)
        normalized_scores.append((float(record.score) - score_mean) / score_std)
        clip_counts.append(int(video["num_clips"]))
        del video, warm_video

    bank = {
        "features": features,
        "scores_norm": torch.tensor(normalized_scores, dtype=torch.float32),
        "scores_raw": [float(r.score) for r in reference_records],
        "ids": [str(r.recording_id) for r in reference_records],
        "clip_counts": clip_counts,
    }
    return bank, pd.DataFrame(rows)


def _benchmark_split(
    *,
    split_name: str,
    records: Sequence[LasanaRecord],
    model,
    bank: dict,
    flop_bank: dict,
    backbone_flops_per_clip: int,
    protocol: dict,
    config: dict,
    score_mean: float,
    score_std: float,
    timing_repeats: int,
    warmup_videos: int,
    thread_configs: Dict[int, dict],
    thread_state: _ThreadState,
    memory_mode: str,
    memory_interval: float,
    repeat_decode: bool = True,
    memory_scope: str = "end_to_end",
) -> pd.DataFrame:
    """Time end-to-end scoring of every recording under every thread setting.

    Per recording: one untimed read of the source file (I/O warm-up; its decode
    time is reported as first_decode_seconds_untimed), FLOP counting, then for
    each thread setting an optional untimed warm-up trial and ``timing_repeats``
    timed end-to-end trials, each decoding the source file again
    (``repeat_decode=True``). Every timed component is the median across trials.
    """
    rows: List[dict] = []
    repeats = max(1, int(timing_repeats))
    warm_clips = max(int(c["micro_batch_size_nograd"]) for c in thread_configs.values())
    first_config = next(iter(thread_configs.values()))
    for index, record in enumerate(tqdm(records, desc=f"CPU inference {split_name}", dynamic_ncols=True)):
        video = _prepared_video(record, protocol, config)
        first_decode_seconds = float(video["decode_seconds"])
        metadata = {key: video[key] for key in _VIDEO_METADATA_KEYS}
        decoded_grid_mib = video["frames"].nbytes / _MIB
        cached_grid_frames = _cached_grid_frame_count(record, config)
        num_clips = int(video["num_clips"])

        # Thread-independent FLOP count, once per video (untimed).
        with torch.inference_mode():
            flop_features, _, _ = _timed_backbone_features(model, video, protocol, first_config)
        head_flops, attention_source = _head_flops(model, flop_features, flop_bank)
        del flop_features
        warm_video = _warm_subset(video, warm_clips, protocol["frames_per_clip"])
        reuse_video = None if repeat_decode else video
        if repeat_decode:
            del video  # each timed trial decodes the file again

        for thread_count, setting_config in thread_configs.items():
            thread_state.activate(thread_count, model, warm_video, protocol, setting_config)
            if index < max(0, int(warmup_videos)):
                warm = _end_to_end_trial(
                    model, record, protocol, config, setting_config, bank=bank, video=reuse_video
                )
                del warm

            trials: List[dict] = []
            prediction_norm = float("nan")
            memory = _empty_memory()
            for repeat in range(repeats):
                gc.collect()
                sample_memory = memory_mode == "during_timing" and repeat == 0
                monitor = _PeakRSSMonitor(memory_interval) if sample_memory else nullcontext()
                with monitor:
                    trial = _end_to_end_trial(
                        model, record, protocol, config, setting_config, bank=bank, video=reuse_video
                    )
                if sample_memory:
                    memory = monitor.result()
                prediction_norm = float(trial["output"].reshape(-1)[0].item())
                trials.append({key: trial[key] for key in _TRIAL_KEYS})
                del trial

            if memory_mode == "separate_pass":
                if memory_scope == "end_to_end":
                    memory = _memory_pass_end_to_end(
                        model, record, protocol, config, setting_config, memory_interval, bank=bank
                    )
                else:
                    memory_video = reuse_video or _prepared_video(record, protocol, config)
                    memory = _memory_pass(
                        model, memory_video, protocol, setting_config, memory_interval,
                        bank=bank,
                    )
                    del memory_video

            timing = _summarize_trials(trials)
            inference_seconds = timing["backbone_seconds_median"] + timing["head_seconds_median"]
            end_to_end_seconds = timing["end_to_end_seconds_median"]
            source_duration = float(metadata["source_duration_seconds"]) or float(metadata["duration_seconds"])
            backbone_flops = int(num_clips * backbone_flops_per_clip)
            rows.append(
                {
                    "setting_tag": _setting_tag(
                        thread_count, setting_config["micro_batch_size_nograd"], setting_config["cpu_memory_format"]
                    ),
                    "torch_threads": thread_count,
                    "torch_threads_actual": torch.get_num_threads(),
                    "micro_batch_size": int(setting_config["micro_batch_size_nograd"]),
                    "cpu_memory_format": setting_config["cpu_memory_format"],
                    "recording_id": record.recording_id,
                    "split": split_name,
                    "target": float(record.score),
                    "prediction_cpu": prediction_norm * score_std + score_mean,
                    **metadata,
                    "cached_grid_frames": cached_grid_frames,
                    "first_decode_seconds_untimed": first_decode_seconds,
                    "repeat_decode": bool(repeat_decode),
                    **timing,
                    # v9 column names, now medians across trials
                    "decode_seconds_excluded": timing["decode_seconds_median"],
                    "tensorize_seconds_excluded": timing["tensorize_seconds_median"],
                    "backbone_seconds": timing["backbone_seconds_median"],
                    "head_seconds": timing["head_seconds_median"],
                    "inference_seconds": inference_seconds,
                    "end_to_end_seconds": end_to_end_seconds,
                    "end_to_end_percent_of_duration": 100.0 * end_to_end_seconds / max(source_duration, 1e-9),
                    "end_to_end_seconds_per_video_minute": 60.0 * end_to_end_seconds / max(source_duration, 1e-9),
                    "inference_ms_per_clip": 1000.0 * inference_seconds / max(1, num_clips),
                    "backbone_gflops": backbone_flops / 1e9,
                    "head_gflops": head_flops / 1e9,
                    "total_gflops": (backbone_flops + head_flops) / 1e9,
                    "head_attention_flops_source": attention_source,
                    "timing_repeats": repeats,
                    "decoded_grid_mib": decoded_grid_mib,
                    "memory_mode": memory_mode,
                    "memory_scope": memory_scope,
                    **memory,
                }
            )
        del warm_video, reuse_video
    return pd.DataFrame(rows)



def _fidelity_check(table: pd.DataFrame, run_dir: Path, split_name: str, score_std: float, tolerance_std: float) -> dict:
    """Compare direct-video CPU predictions and clip counts with the saved run."""
    table = table.reset_index(drop=True)
    cpu_metrics = compute_metrics(table["target"], table["prediction_cpu"])
    known_cache = table["cached_grid_frames"].notna()
    result = {
        "cpu_ccc": float(cpu_metrics["ccc"]),
        "cpu_mae": float(cpu_metrics["mae"]),
        "grid_frames_checked_against_cache": int(known_cache.sum()),
        "grid_frame_mismatches": int(
            (table.loc[known_cache, "grid_frames"] != table.loc[known_cache, "cached_grid_frames"]).sum()
        ),
    }
    if result["grid_frame_mismatches"] > 0:
        print(f"[FIDELITY WARNING] {result['grid_frame_mismatches']} videos differ in grid length from the cached run.")

    saved_path = run_dir / f"predictions_{split_name}.csv"
    result["saved_predictions_found"] = saved_path.exists()
    if not saved_path.exists():
        print(f"[FIDELITY] {saved_path.name} not found; prediction comparison skipped.")
        return result

    saved = pd.read_csv(saved_path)
    saved["recording_id"] = saved["recording_id"].map(_clean_id)
    saved = saved.rename(columns={"prediction": "prediction_saved", "num_clips": "num_clips_saved"})
    merged = table[["recording_id", "prediction_cpu", "num_clips", "target"]].merge(
        saved[["recording_id", "prediction_saved", "num_clips_saved"]],
        on="recording_id",
        how="left",
    )
    differences = (merged["prediction_cpu"] - merged["prediction_saved"]).abs()
    result["prediction_saved"] = merged["prediction_saved"].to_numpy()
    result["abs_prediction_difference"] = differences.to_numpy()
    matched = merged.dropna(subset=["prediction_saved"])
    if matched.empty:
        print(f"[FIDELITY WARNING] No recording IDs matched {saved_path.name}.")
        result["matched_videos"] = 0
        return result

    saved_metrics = compute_metrics(matched["target"], matched["prediction_saved"])
    result.update(
        {
            "saved_ccc": float(saved_metrics["ccc"]),
            "saved_mae": float(saved_metrics["mae"]),
            "matched_videos": int(len(matched)),
            "max_abs_prediction_difference": float(differences.max()),
            "mean_abs_prediction_difference": float(differences.mean()),
            "num_clips_mismatches": int((matched["num_clips"] != matched["num_clips_saved"]).sum()),
        }
    )
    if result["num_clips_mismatches"] > 0:
        print(f"[FIDELITY WARNING] {result['num_clips_mismatches']} videos differ in clip count from the saved run.")
    if result["max_abs_prediction_difference"] > tolerance_std * score_std:
        print(
            "[FIDELITY WARNING] Maximum direct-video vs saved prediction difference "
            f"{result['max_abs_prediction_difference']:.4f} exceeds {tolerance_std} training SD "
            f"({tolerance_std * score_std:.4f})."
        )
    print(
        f"[FIDELITY] {split_name}: CPU CCC={result['cpu_ccc']:.4f} vs saved CCC={result['saved_ccc']:.4f} | "
        f"max |diff|={result['max_abs_prediction_difference']:.5f} | "
        f"clip-count mismatches={result['num_clips_mismatches']} | "
        f"grid-length mismatches={result['grid_frame_mismatches']}"
    )
    return result


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------


def resolve_run_dir(config: dict) -> Path:
    return _resolve_run_dir(config, canonical_lasana_task(config["task_name"]))


def benchmark_lasana_cpu_inference(config: dict) -> List[dict]:
    """Return one summary row per execution setting for this task and seed."""
    summary_rows_path = (
        _benchmark_dir(resolve_run_dir(config), config.get("benchmark_subdir")) / "cpu_inference_summary_rows.csv"
    )
    if bool(config.get("skip_completed_runs", False)) and summary_rows_path.exists():
        print(f"[SKIP] Completed benchmark found: {summary_rows_path}")
        return pd.read_csv(summary_rows_path).to_dict(orient="records")

    memory_mode, memory_interval = _memory_settings(config)
    timing_repeats = max(1, int(config.get("timing_repeats", 1)))
    repeat_decode = bool(config.get("repeat_decode", True))
    memory_scope = str(config.get("memory_scope", "end_to_end")).strip().lower()
    if memory_scope not in {"end_to_end", "inference"}:
        raise ValueError("memory_scope must be 'end_to_end' or 'inference'.")
    run = _load_run(config)
    config = run["config"]
    task, seed, run_dir, output_dir = run["task"], run["seed"], run["run_dir"], run["output_dir"]
    model, protocol, eval_config = run["model"], run["protocol"], run["eval_config"]
    score_mean, score_std = run["score_mean"], run["score_std"]
    checkpoint = run["checkpoint"]
    sweep_best, sweep_environment = (None, None)
    if bool(config.get("use_sweep_settings", False)):
        sweep_best, sweep_environment = _load_sweep_settings(config.get("cpu_settings_file"))
        if sweep_environment and sweep_environment.get("cpu_name") != _cpu_name():
            print(
                "[THREADS WARNING] The settings sweep was run on a different CPU: "
                f"{sweep_environment.get('cpu_name')!r}. Rerun the sweep on this machine."
            )
    thread_settings = _resolve_thread_settings(config.get("cpu_threads"), sweep_best)
    thread_configs = _thread_configs(eval_config, thread_settings, sweep_best)
    thread_state = _ThreadState()

    print(f"\n{'=' * 100}\nDirect-video CPU inference benchmark | {task} | seed {seed}\n{run_dir}\n{'=' * 100}")
    print(
        f"Input protocol (from checkpoint): {protocol['grid_fps']:g} Hz grid | "
        f"short-side resize + centre crop {protocol['square_size']} | "
        f"centre crop {protocol['crop_size']} (offset {protocol['crop_offset']}) | "
        f"{protocol['frames_per_clip']} frames/clip | eval ratio={protocol['eval_sample_ratio']}, "
        f"clips/video={protocol['eval_clips_per_video']}, max={protocol['max_eval_clips']} | "
        f"JPEG round trip={'on (parity check)' if protocol['match_cache_jpeg'] else 'off'}"
    )

    reference_records = run["reference_records"]
    reference_ids = {str(r.recording_id) for r in reference_records}
    splits = [str(s).lower() for s in config.get("splits", ["test"])]
    split_records: Dict[str, List[LasanaRecord]] = {}
    for split_name in splits:
        chosen = [r for r in run["records"] if r.split == split_name]
        if not chosen:
            raise RuntimeError(f"No LASANA records found for split={split_name!r}.")
        overlap = reference_ids.intersection(str(r.recording_id) for r in chosen)
        if overlap and split_name == "train":
            print(f"[SUBSET] Train split used for timing only; {len(overlap)} reference recordings remain eligible.")
        elif overlap:
            raise RuntimeError(f"Reference recordings appear in {split_name}: {sorted(overlap)}")
        split_records[split_name] = _select_records_by_length(chosen, eval_config, config.get("videos_per_split"))

    parameters = count_parameters(model)
    environment = _environment(eval_config)
    model_parameters_mib = _tensor_mib(list(model.parameters()) + list(model.buffers()))
    process_rss_after_model_load_mib = _current_rss_mib()
    print(
        f"Parameters: total={parameters['total']:,} ({model_parameters_mib:.1f} MiB incl. buffers) | "
        f"process RSS after load {process_rss_after_model_load_mib:.0f} MiB | "
        f"physical cores={environment['physical_cores']} | logical CPUs={environment['logical_cpus']} | "
        f"CPU={environment['cpu_name']} | memory mode={memory_mode}"
    )
    for thread_count, setting_config in thread_configs.items():
        print(
            f"Execution profile: threads={thread_count} | micro-batch={setting_config['micro_batch_size_nograd']} | "
            f"format={setting_config['cpu_memory_format']} | source={setting_config['cpu_settings_source']}"
        )
    first_threads = thread_settings[0]
    first_config = thread_configs[first_threads]
    micro = int(first_config["micro_batch_size_nograd"])

    # Decode the first reference once: warm-up and exact per-clip FLOPs (untimed).
    first_reference = _prepared_video(reference_records[0], protocol, eval_config)
    thread_state.activate(first_threads, model, first_reference, protocol, first_config)
    warmup_iterations = max(0, int(config.get("warmup_iterations", 2)))
    with torch.inference_mode():
        warm_input = _clips_to_model_input(
            first_reference["frames"],
            first_reference["starts"][:micro],
            protocol["frames_per_clip"],
            _memory_format(first_config["cpu_memory_format"]),
        )
        for _ in range(warmup_iterations):
            model.backbone(warm_input)
    del warm_input
    backbone_flop_info = _backbone_flops_per_clip(model, first_reference, protocol)
    backbone_flops_per_clip = int(backbone_flop_info["backbone_flops_per_clip"])
    print(
        f"Backbone: {backbone_flop_info['backbone_gflops_per_clip']:.4f} GFLOPs/clip | "
        f"input {backbone_flop_info['backbone_input_shape_per_clip']} | "
        f"linearity {backbone_flop_info['backbone_linearity_check']}"
    )

    # ---------------- Reference caching (one-off, timed separately) ----------
    bank, reference_table = _timed_reference_bank(
        model=model,
        reference_records=reference_records,
        protocol=protocol,
        config=eval_config,
        score_mean=score_mean,
        score_std=score_std,
        backbone_flops_per_clip=backbone_flops_per_clip,
        thread_configs=thread_configs,
        thread_state=thread_state,
        first_video=first_reference,
        memory_mode=memory_mode,
        memory_interval=memory_interval,
        timing_repeats=timing_repeats,
        repeat_decode=repeat_decode,
        memory_scope=memory_scope,
    )
    reference_bank_features_mib = _tensor_mib(bank["features"])
    del first_reference
    reference_table.insert(0, "seed", seed)
    reference_table.insert(0, "task", task)
    reference_table.to_csv(output_dir / "cpu_reference_cache.csv", index=False)
    flop_bank = {key: (value.clone() if torch.is_tensor(value) else value) for key, value in bank.items() if key != "features"}
    flop_bank["features"] = [feature.clone() for feature in bank["features"]]
    if bool(config.get("save_reference_bank", True)):
        torch.save(
            {**flop_bank, "score_mean": score_mean, "score_std": score_std, "input_protocol": protocol},
            output_dir / "reference_bank_cpu.pt",
        )

    reference_summaries: Dict[int, dict] = {}
    for thread_count, group in reference_table.groupby("torch_threads"):
        reference_summaries[int(thread_count)] = {
            "num_references": int(len(group)),
            "total_clips": int(group["num_clips"].sum()),
            "model_seconds": float(group["backbone_seconds"].sum()),
            "decode_seconds_excluded": float(group["decode_seconds_excluded"].sum()),
            "tensorize_seconds_excluded": float(group["tensorize_seconds_excluded"].sum()),
            "end_to_end_seconds": float(group["end_to_end_seconds"].sum()),
            "gflops": float(group["backbone_gflops"].sum()),
            "peak_rss_mib_max": float(group["peak_rss_mib"].max()),
            "peak_rss_increase_mib_max": float(group["peak_rss_increase_mib"].max()),
            "reference_bank_features_mib": reference_bank_features_mib,
        }
        print(
            f"Reference cache | threads={thread_count}: {reference_summaries[int(thread_count)]['total_clips']} clips | "
            f"model {reference_summaries[int(thread_count)]['model_seconds']:.2f} s | "
            f"{reference_summaries[int(thread_count)]['gflops']:.2f} GFLOPs | "
            f"peak RSS {reference_summaries[int(thread_count)]['peak_rss_mib_max']:.0f} MiB"
        )

    # ---------------- Per-video inference ------------------------------------
    flat_rows: Dict[int, dict] = {
        thread_count: {
            "task": task,
            "seed": seed,
            "setting_tag": _setting_tag(
                thread_count,
                thread_configs[thread_count]["micro_batch_size_nograd"],
                thread_configs[thread_count]["cpu_memory_format"],
            ),
            "torch_threads": thread_count,
            "cpu_name": environment["cpu_name"],
            "physical_cores": environment["physical_cores"],
            "micro_batch_size": int(thread_configs[thread_count]["micro_batch_size_nograd"]),
            "cpu_memory_format": thread_configs[thread_count]["cpu_memory_format"],
            "cpu_settings_source": thread_configs[thread_count]["cpu_settings_source"],
            "match_cache_jpeg": protocol["match_cache_jpeg"],
            "parameters_total": int(parameters["total"]),
            "backbone_gflops_per_clip": backbone_flop_info["backbone_gflops_per_clip"],
            "reference_cache_clips": reference_summaries[thread_count]["total_clips"],
            "reference_cache_model_seconds": reference_summaries[thread_count]["model_seconds"],
            "reference_cache_end_to_end_seconds": reference_summaries[thread_count]["end_to_end_seconds"],
            "reference_cache_gflops": reference_summaries[thread_count]["gflops"],
            "reference_cache_peak_rss_mib_max": reference_summaries[thread_count]["peak_rss_mib_max"],
            "reference_cache_peak_rss_increase_mib_max": reference_summaries[thread_count]["peak_rss_increase_mib_max"],
            "memory_mode": memory_mode,
            "memory_scope": memory_scope,
            "timing_repeats": timing_repeats,
            "repeat_decode": repeat_decode,
            "model_parameters_mib": model_parameters_mib,
            "reference_bank_features_mib": reference_bank_features_mib,
            "process_rss_after_model_load_mib": process_rss_after_model_load_mib,
            "benchmark_code_version": BENCHMARK_CODE_VERSION,
        }
        for thread_count in thread_settings
    }
    split_summaries: Dict[str, Dict[int, dict]] = {}
    tolerance_std = float(config.get("fidelity_tolerance_std", 0.05))
    for split_name, chosen in split_records.items():
        table = _benchmark_split(
            split_name=split_name,
            records=chosen,
            model=model,
            bank=bank,
            flop_bank=flop_bank,
            backbone_flops_per_clip=backbone_flops_per_clip,
            protocol=protocol,
            config=eval_config,
            score_mean=score_mean,
            score_std=score_std,
            timing_repeats=timing_repeats,
            warmup_videos=int(config.get("warmup_videos", 1)),
            repeat_decode=repeat_decode,
            memory_scope=memory_scope,
            thread_configs=thread_configs,
            thread_state=thread_state,
            memory_mode=memory_mode,
            memory_interval=memory_interval,
        )
        table.insert(0, "seed", seed)
        table.insert(0, "task", task)
        split_summaries[split_name] = {}
        table["prediction_saved"] = np.nan
        table["abs_prediction_difference"] = np.nan
        for thread_count in thread_settings:
            mask = table["torch_threads"] == thread_count
            group = table.loc[mask].reset_index(drop=True)
            print(f"--- {split_name} | threads={thread_count} ---")
            fidelity = _fidelity_check(group, run_dir, split_name, score_std, tolerance_std)
            if "prediction_saved" in fidelity:
                table.loc[mask, "prediction_saved"] = fidelity.pop("prediction_saved")
                table.loc[mask, "abs_prediction_difference"] = fidelity.pop("abs_prediction_difference")

            summary = {
                "num_videos": int(len(group)),
                "total_clips": int(group["num_clips"].sum()),
                "inference_seconds_total": float(group["inference_seconds"].sum()),
                "inference_ms_per_clip_overall": float(
                    1000.0 * group["inference_seconds"].sum() / max(1, group["num_clips"].sum())
                ),
                "gflops_total": float(group["total_gflops"].sum()),
                "head_attention_flops_source": sorted(group["head_attention_flops_source"].unique().tolist()),
                **_describe(group["num_clips"], "clips_per_video"),
                **_describe(group["inference_seconds"], "inference_seconds"),
                **_describe(group["backbone_seconds"], "backbone_seconds"),
                **_describe(group["head_seconds"], "head_seconds"),
                **_describe(group["decode_seconds_excluded"], "decode_seconds_excluded"),
                **_describe(group["end_to_end_seconds"], "end_to_end_seconds"),
                **_describe(group["total_gflops"], "gflops_per_video"),
                **_describe(group["head_gflops"], "head_gflops_per_video"),
                **_describe(group["peak_rss_mib"], "peak_rss_mib"),
                **_describe(group["peak_rss_increase_mib"], "peak_rss_increase_mib"),
                **_describe(group["decoded_grid_mib"], "decoded_grid_mib"),
                "fidelity": fidelity,
            }
            split_summaries[split_name][thread_count] = summary
            print(
                f"[{split_name} | threads={thread_count}] {summary['num_videos']} videos | inference "
                f"{summary['inference_seconds_mean']:.2f} ± {summary['inference_seconds_sd']:.2f} s/video | "
                f"{summary['inference_ms_per_clip_overall']:.1f} ms/clip | "
                f"{summary['gflops_per_video_mean']:.2f} GFLOPs/video (mean) | "
                f"decode {summary['decode_seconds_excluded_mean']:.2f} s/video | "
                f"end-to-end {summary['end_to_end_seconds_mean']:.2f} s/video | "
                f"peak RSS {summary.get('peak_rss_mib_max', float('nan')):.0f} MiB (max)"
            )
            row = flat_rows[thread_count]
            for key in (
                "num_videos", "total_clips", "clips_per_video_mean",
                "inference_seconds_mean", "inference_seconds_sd", "inference_seconds_median",
                "backbone_seconds_mean", "head_seconds_mean", "inference_ms_per_clip_overall",
                "gflops_per_video_mean", "gflops_per_video_sd", "gflops_per_video_median",
                "head_gflops_per_video_mean", "decode_seconds_excluded_mean", "end_to_end_seconds_mean",
                "peak_rss_mib_mean", "peak_rss_mib_max",
                "peak_rss_increase_mib_mean", "peak_rss_increase_mib_max",
                "decoded_grid_mib_mean", "decoded_grid_mib_max",
            ):
                row[f"{split_name}_{key}"] = summary.get(key)
            for key in (
                "cpu_ccc", "saved_ccc", "max_abs_prediction_difference",
                "num_clips_mismatches", "grid_frame_mismatches",
            ):
                row[f"{split_name}_{key}"] = fidelity.get(key)
        table.to_csv(output_dir / f"cpu_inference_per_video_{split_name}.csv", index=False)

    full_summary = {
        "task": task,
        "seed": seed,
        "run_dir": str(run_dir),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "environment": environment,
        "input_protocol": protocol,
        "parameters": parameters,
        "thread_settings": thread_settings,
        "execution_profiles": {
            int(threads): {
                "micro_batch_size": int(profile["micro_batch_size_nograd"]),
                "cpu_memory_format": profile["cpu_memory_format"],
                "source": profile["cpu_settings_source"],
            }
            for threads, profile in thread_configs.items()
        },
        "warmup_iterations": warmup_iterations,
        "timing_repeats": timing_repeats,
        "protocol": {
            "timed_unit": (
                "one end-to-end trial: decode the source video onto the 2.5-Hz grid, resize and crop, "
                "assemble and normalize clips, X3D-XS encoding, prediction head"
                if repeat_decode
                else "decode once per recording; trials repeat clip assembly, encoding and head; "
                "end-to-end = decode time + trial time"
            ),
            "repeat_decode": repeat_decode,
            "timed_trials_per_recording_and_setting": timing_repeats,
            "aggregation": "median across trials per recording; Table S5 reports median and range across recordings",
            "clock": "time.perf_counter (wall clock)",
            "warm_up": (
                f"{warmup_iterations} untimed backbone passes at start; one untimed micro-batch after every "
                f"change of thread setting; {int(config.get('warmup_videos', 1))} untimed end-to-end trial(s) "
                "on the first recording(s) of each split for each thread setting"
            ),
            "file_io": (
                "each source file was read once, untimed, before its timed trials, so timed trials read "
                "from the operating-system file cache, which was not cleared; the untimed first decode "
                "time is reported per recording (first_decode_seconds_untimed)"
            ),
            "reference_encoding": "three references encoded once per model with the same trial protocol, no head",
            "thread_control": "torch.set_num_threads per setting; OpenCV threads set by opencv_threads",
            "opencv_threads_setting": int(config.get("opencv_threads", 0)),
            "precision": "float32, no autocast",
            "memory": (
                f"process resident memory (working set on Windows) sampled every {memory_interval * 1000.0:g} ms "
                f"by a background thread (psutil); mode={memory_mode}, scope={memory_scope}"
            ),
        },
        "timing_definition": (
            "end_to_end_seconds = median wall-clock time of one complete trial; inference_seconds = "
            "backbone + head medians; decode and tensorize medians reported separately"
        ),
        "flops_convention": (
            "torch.utils.flop_counter (multiply-adds for conv/linear/matmul); "
            "backbone = clips x exact per-clip count; head counted per video"
        ),
        "backbone_flops": {k: v for k, v in backbone_flop_info.items() if k != "backbone_flops_by_op"},
        "backbone_flops_by_op": backbone_flop_info["backbone_flops_by_op"],
        "reference_cache": reference_summaries,
        "memory": {
            "mode": memory_mode,
            "sample_interval_ms": memory_interval * 1000.0,
            "model_parameters_mib": model_parameters_mib,
            "reference_bank_features_mib": reference_bank_features_mib,
            "process_rss_after_model_load_mib": process_rss_after_model_load_mib,
            "process_lifetime_peak_rss_mib": _lifetime_peak_rss_mib(),
        },
        "splits": split_summaries,
    }
    with open(output_dir / "cpu_inference_summary.json", "w", encoding="utf-8") as handle:
        json.dump(full_summary, handle, indent=2, default=str)
    lifetime_peak = _lifetime_peak_rss_mib()
    for row in flat_rows.values():
        row["process_lifetime_peak_rss_mib"] = lifetime_peak
    pd.DataFrame([flat_rows[t] for t in thread_settings]).to_csv(summary_rows_path, index=False)
    print(f"Saved: {output_dir}")

    torch.set_num_threads(_INITIAL_TORCH_THREADS)
    _set_backbone_memory_format(model, "contiguous")
    del model, bank, flop_bank
    run.clear()
    gc.collect()
    return [flat_rows[thread_count] for thread_count in thread_settings]


# -----------------------------------------------------------------------------
# Excel workbooks
# -----------------------------------------------------------------------------


def _readme_table(sweep: bool = False) -> pd.DataFrame:
    rows = [
        ("setting_tag", "t<threads>_mb<micro-batch>_<layout>; contig = contiguous, cl3d = channels_last_3d."),
        ("torch_threads", "PyTorch intra-op threads (1 = multi-threading off)."),
        ("micro_batch_size", "Clips per X3D-XS forward pass. Does not change inputs, GFLOPs, or predictions."),
        ("rss_before_mib", "Process resident memory (Windows working set) just before the measured pass, in MiB (1 MiB = 1,048,576 bytes). Includes Python, libraries, model, reference bank, and the current decoded frame grid."),
        ("peak_rss_mib", "Highest sampled process resident memory during the pass: total RAM needed to run inference in this process."),
        ("peak_rss_increase_mib", "peak_rss_mib minus rss_before_mib: transient working memory (clip batch tensors, activations, features). Memory the allocator keeps from earlier passes is not counted again."),
        ("memory_mode", "separate_pass = memory from an extra untimed pass (timings untouched); during_timing = sampled during the first timed pass."),
    ]
    if sweep:
        rows += [
            ("ms_per_clip", "Median backbone time per clip over the sweep repeats (fixed clip budget from one training-split reference recording)."),
            ("max_abs_feature_difference_vs_first_setting", "Largest X3D-XS feature difference against the first setting; floating-point noise only."),
            ("best_by_threads", "Fastest micro-batch size and layout for each thread count; used by the benchmark when use_sweep_settings=True."),
            ("threads_<n>", "All micro-batch and layout combinations for n threads, fastest first."),
        ]
    else:
        rows += [
            ("end_to_end_seconds", "Median wall-clock time of one complete scoring trial from the source file: decoding and 2.5-Hz frame-grid construction, clip assembly and normalization, X3D-XS encoding, and the prediction head."),
            ("end_to_end_seconds_min / _max / _trials", "Fastest and slowest timed trial, and every trial's end-to-end time."),
            ("end_to_end_percent_of_duration", "end_to_end_seconds as a percentage of the source video duration (frame count / fps)."),
            ("decode_seconds_excluded", "Median decoding and 2.5-Hz frame-grid construction time per trial (name kept from v9; it is part of end_to_end_seconds)."),
            ("tensorize_seconds_excluded", "Median clip assembly and normalization time per trial (part of end_to_end_seconds)."),
            ("inference_seconds", "Median backbone + head time (the model only)."),
            ("first_decode_seconds_untimed", "Decode time of the first, untimed read of the file (I/O warm-up); timed trials read the file from the OS cache."),
            ("source_width / source_height / source_fps / source_codec", "Properties of the source video file as reported by OpenCV."),
            ("backbone_gflops / head_gflops / total_gflops", "GFLOPs per video (multiply-adds for conv/linear/matmul)."),
            ("decoded_grid_mib", "RGB uint8 frame grid held for the current video (preprocessing buffer)."),
            ("reference_features_mib", "Cached X3D-XS features of one reference recording."),
            ("model_parameters_mib", "Model parameters and buffers (float32)."),
            ("reference_bank_features_mib", "All cached reference features."),
            ("process_rss_after_model_load_mib", "Process resident memory after the model is loaded, before any video."),
            ("process_lifetime_peak_rss_mib", "Lifetime peak of the Python process at the end of the run (includes FLOP counting and all settings)."),
            ("summary_by_task", "Mean and SD across seeds for each task and setting."),
            ("videos_<tag> / refs_<tag>", "Per-video and per-reference rows for one execution setting, across all tasks and seeds."),
        ]
    return pd.DataFrame(rows, columns=["term", "definition"])


def _write_workbook(sheets: Dict[str, pd.DataFrame], path: Path) -> Path:
    """Write sheets to .xlsx; fall back to a timestamped name or CSVs if needed."""
    path = Path(path)
    safe: Dict[str, pd.DataFrame] = {}
    for name, frame in sheets.items():
        clean = "".join("_" if ch in '[]:*?/\\' else ch for ch in str(name))[:31]
        safe[clean] = frame
    try:
        try:
            writer = pd.ExcelWriter(path)
        except PermissionError:
            path = path.with_name(f"{path.stem}_{datetime.now():%Y%m%d_%H%M%S}{path.suffix}")
            print(f"[WORKBOOK] Target file is open or locked; writing {path.name} instead.")
            writer = pd.ExcelWriter(path)
        with writer:
            for name, frame in safe.items():
                frame.to_excel(writer, sheet_name=name, index=False)
        return path
    except (ImportError, ModuleNotFoundError):
        folder = path.with_suffix("")
        folder.mkdir(parents=True, exist_ok=True)
        for name, frame in safe.items():
            frame.to_csv(folder / f"{name}.csv", index=False)
        print(f"[WORKBOOK] openpyxl is not installed; sheets were written as CSV files in {folder}.")
        return folder


def build_benchmark_workbook(run_dirs: Sequence, workbook_path, subdir: Optional[str] = None) -> Optional[Path]:
    """Combine saved per-run benchmark files into one workbook (no recomputation)."""
    summaries: List[pd.DataFrame] = []
    videos: List[pd.DataFrame] = []
    references: List[pd.DataFrame] = []
    environments: List[dict] = []
    for run_dir in run_dirs:
        bench_dir = _benchmark_dir(run_dir, subdir)
        rows_path = bench_dir / "cpu_inference_summary_rows.csv"
        if not rows_path.exists():
            continue
        summaries.append(pd.read_csv(rows_path))
        videos.extend(pd.read_csv(path) for path in sorted(bench_dir.glob("cpu_inference_per_video_*.csv")))
        if (bench_dir / "cpu_reference_cache.csv").exists():
            references.append(pd.read_csv(bench_dir / "cpu_reference_cache.csv"))
        summary_path = bench_dir / "cpu_inference_summary.json"
        if summary_path.exists():
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            environments.append(
                {
                    "task": payload.get("task"),
                    "seed": payload.get("seed"),
                    "run_dir": payload.get("run_dir"),
                    "checkpoint_epoch": payload.get("checkpoint_epoch"),
                    **{key: str(value) for key, value in (payload.get("environment") or {}).items()},
                    **{f"protocol_{key}": str(value) for key, value in (payload.get("input_protocol") or {}).items()},
                    **{f"memory_{key}": value for key, value in (payload.get("memory") or {}).items()},
                }
            )
    if not summaries:
        print("[WORKBOOK] No completed benchmark runs found; nothing written.")
        return None

    summary = pd.concat(summaries, ignore_index=True)
    video_table = pd.concat(videos, ignore_index=True) if videos else pd.DataFrame()
    reference_table = pd.concat(references, ignore_index=True) if references else pd.DataFrame()
    setting_columns = [
        column
        for column in ("setting_tag", "torch_threads", "micro_batch_size", "cpu_memory_format", "cpu_settings_source", "memory_mode")
        if column in summary.columns
    ]
    settings = summary[setting_columns].drop_duplicates().sort_values(["torch_threads", "setting_tag"]).reset_index(drop=True)
    numeric = [
        column
        for column in summary.select_dtypes("number").columns
        if column not in {"seed", "torch_threads", "micro_batch_size", "physical_cores"}
    ]
    by_task = summary.groupby(["task", "setting_tag"])[numeric].agg(["mean", "std"])
    by_task.columns = [f"{column}_{stat}" for column, stat in by_task.columns]
    by_task = by_task.reset_index()

    sheets: Dict[str, pd.DataFrame] = {
        "README": _readme_table(sweep=False),
        "settings": settings,
        "environment": pd.DataFrame(environments),
        "summary_by_task": by_task,
        "summary_by_seed": summary.sort_values(["task", "seed", "torch_threads"]).reset_index(drop=True),
    }
    for tag in settings["setting_tag"].drop_duplicates():
        if not video_table.empty and "setting_tag" in video_table.columns:
            sheets[f"videos_{tag}"] = (
                video_table[video_table["setting_tag"] == tag]
                .sort_values(["task", "seed", "split", "recording_id"])
                .reset_index(drop=True)
            )
        if not reference_table.empty and "setting_tag" in reference_table.columns:
            sheets[f"refs_{tag}"] = (
                reference_table[reference_table["setting_tag"] == tag]
                .sort_values(["task", "seed", "reference_id"])
                .reset_index(drop=True)
            )
    path = _write_workbook(sheets, Path(workbook_path))
    print(f"[WORKBOOK] {len(summary)} setting rows from {len(environments)} runs -> {path}")
    return path


def build_length_summary(
    run_dirs: Sequence, output_path, split_name: Optional[str] = None, subdir: Optional[str] = None
) -> Optional[Path]:
    """Compact per-task table from saved per-video files (nothing is recomputed).

    Sheet ``by_length``: one row per task and thread count; recordings ordered
    from shortest to longest and each value is the median across seeds, written
    as comma-separated lists. Sheet ``per_recording``: the same values, one row
    per recording.
    """
    frames: List[pd.DataFrame] = []
    for run_dir in run_dirs:
        bench_dir = _benchmark_dir(run_dir, subdir)
        frames.extend(pd.read_csv(path) for path in sorted(bench_dir.glob("cpu_inference_per_video_*.csv")))
    if not frames:
        print("[LENGTH SUMMARY] No per-video results found; nothing written.")
        return None
    table = pd.concat(frames, ignore_index=True)
    if split_name is not None:
        table = table[table["split"] == split_name]
    length_column = "source_duration_seconds" if "source_duration_seconds" in table.columns else "duration_seconds"
    table["seconds_per_video_minute"] = 60.0 * table["end_to_end_seconds"] / table[length_column]

    aggregations = {
        "seeds": ("seed", "nunique"),
        "duration_seconds": ("duration_seconds", "median"),
        "num_clips": ("num_clips", "median"),
        "decode_seconds": ("decode_seconds_excluded", "median"),
        "model_seconds": ("inference_seconds", "median"),
        "end_to_end_seconds": ("end_to_end_seconds", "median"),
        "seconds_per_video_minute": ("seconds_per_video_minute", "median"),
        "total_gflops": ("total_gflops", "median"),
    }
    for column in ("peak_rss_mib", "decoded_grid_mib", "peak_rss_increase_mib"):
        if column in table.columns:
            aggregations[column] = (column, "median")
    per_recording = (
        table.groupby(["task", "split", "torch_threads", "recording_id"], as_index=False)
        .agg(**aggregations)
        .sort_values(["task", "torch_threads", "duration_seconds"])
        .reset_index(drop=True)
    )

    def joined(values, digits):
        return ", ".join(f"{float(v):.{digits}f}" for v in values)

    compact_rows: List[dict] = []
    for (task, threads), group in per_recording.groupby(["task", "torch_threads"], sort=True):
        row = {
            "Task": task,
            "Threads": int(threads),
            "Recordings": ", ".join(str(v) for v in group["recording_id"]),
            "Video length (s)": joined(group["duration_seconds"], 0),
            "Clips": joined(group["num_clips"], 0),
            "End-to-end time (s)": joined(group["end_to_end_seconds"], 2),
            "Decode time (s)": joined(group["decode_seconds"], 2),
            "Model time (s)": joined(group["model_seconds"], 2),
            "Time per minute of video (s)": joined(group["seconds_per_video_minute"], 2),
            "GFLOPs (1 multiply-accumulate = 1 operation)": joined(group["total_gflops"] / 2.0, 1),
        }
        if "peak_rss_mib" in group.columns:
            row["Peak process memory (MiB)"] = joined(group["peak_rss_mib"], 0)
        if "decoded_grid_mib" in group.columns:
            row["Decoded frames (MiB)"] = joined(group["decoded_grid_mib"], 0)
        row["Seeds"] = int(group["seeds"].min())
        compact_rows.append(row)
    compact = pd.DataFrame(compact_rows)

    path = _write_workbook({"by_length": compact, "per_recording": per_recording}, Path(output_path))
    print(f"[LENGTH SUMMARY] Saved: {path}")
    print(compact.to_string(index=False))
    return path


# -----------------------------------------------------------------------------
# Supplementary Section S5: Table S5, evidence tables and a filled-in text draft
# -----------------------------------------------------------------------------

_TASK_LABELS = {
    "PegTransfer": "Peg Transfer",
    "BalloonResection": "Balloon Resection",
    "SutureAndKnot": "Suture & Knot",
    "CircleCutting": "Circle Cutting",
}


def _task_label(task) -> str:
    return _TASK_LABELS.get(str(task), str(task))


def _threads_label(threads: int) -> str:
    return f"{int(threads)} thread" + ("" if int(threads) == 1 else "s")


def _range_text(values, digits: int) -> str:
    values = pd.Series(values, dtype="float64").dropna()
    if values.empty:
        return "n/a"
    return f"{values.median():.{digits}f} ({values.min():.{digits}f}–{values.max():.{digits}f})"


def _load_s5_inputs(run_dirs: Sequence, subdir: Optional[str], split_name: Optional[str]):
    videos: List[pd.DataFrame] = []
    references: List[pd.DataFrame] = []
    summaries: List[dict] = []
    for run_dir in run_dirs:
        bench_dir = _benchmark_dir(run_dir, subdir)
        videos.extend(pd.read_csv(path) for path in sorted(bench_dir.glob("cpu_inference_per_video_*.csv")))
        if (bench_dir / "cpu_reference_cache.csv").exists():
            references.append(pd.read_csv(bench_dir / "cpu_reference_cache.csv"))
        if (bench_dir / "cpu_inference_summary.json").exists():
            summaries.append(json.loads((bench_dir / "cpu_inference_summary.json").read_text(encoding="utf-8")))
    if not videos:
        return None, None, None
    video_table = pd.concat(videos, ignore_index=True)
    if split_name is not None:
        video_table = video_table[video_table["split"] == split_name]
    if "source_duration_seconds" not in video_table.columns:
        video_table["source_duration_seconds"] = video_table["duration_seconds"]
    if "end_to_end_percent_of_duration" not in video_table.columns:
        video_table["end_to_end_percent_of_duration"] = (
            100.0 * video_table["end_to_end_seconds"] / video_table["source_duration_seconds"]
        )
    reference_table = pd.concat(references, ignore_index=True) if references else pd.DataFrame()
    return video_table, reference_table, summaries


def _per_recording_medians(video_table: pd.DataFrame) -> pd.DataFrame:
    """One row per task, recording and thread count; numeric values are medians across seeds."""
    keys = ["task", "recording_id", "torch_threads"]
    numeric = [
        c for c in video_table.select_dtypes("number").columns
        if c not in {"seed", "torch_threads"}
    ]
    table = video_table.groupby(keys)[numeric].median().reset_index()
    seeds = video_table.groupby(keys)["seed"].nunique().rename("seeds").reset_index()
    table = table.merge(seeds, on=keys)
    for column in ("source_codec", "decode_backend"):
        if column in video_table.columns:
            first = video_table.groupby(keys)[column].first().reset_index()
            table = table.merge(first, on=keys)
    return table.sort_values(["torch_threads", "task", "source_duration_seconds"]).reset_index(drop=True)


def _table_s5(per_recording: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Formatted Table S5, its numeric twin, and the longest recording."""
    longest_row = per_recording.sort_values("source_duration_seconds").iloc[-1]
    longest = {
        "task": str(longest_row["task"]),
        "recording_id": str(longest_row["recording_id"]),
        "duration_seconds": float(longest_row["source_duration_seconds"]),
    }
    formatted: List[dict] = []
    numeric: List[dict] = []
    for threads, group in per_recording.groupby("torch_threads", sort=True):
        memory_gib = group["peak_rss_mib"] / 1024.0 if "peak_rss_mib" in group else pd.Series(dtype="float64")
        formatted.append(
            {
                "Configuration": _threads_label(threads),
                "Recordings, n": int(len(group)),
                "Duration, median (range) (s)": _range_text(group["source_duration_seconds"], 0),
                "Elapsed time, median (range) (s)": _range_text(group["end_to_end_seconds"], 2),
                "Elapsed time, median (range) (% of duration)": _range_text(group["end_to_end_percent_of_duration"], 1),
                "Peak memory, maximum (GiB)": f"{memory_gib.max():.2f}" if not memory_gib.empty else "n/a",
            }
        )
        numeric.append(
            {
                "configuration": _threads_label(threads),
                "torch_threads": int(threads),
                "recordings": int(len(group)),
                "duration_median_s": float(group["source_duration_seconds"].median()),
                "duration_min_s": float(group["source_duration_seconds"].min()),
                "duration_max_s": float(group["source_duration_seconds"].max()),
                "elapsed_median_s": float(group["end_to_end_seconds"].median()),
                "elapsed_min_s": float(group["end_to_end_seconds"].min()),
                "elapsed_max_s": float(group["end_to_end_seconds"].max()),
                "percent_median": float(group["end_to_end_percent_of_duration"].median()),
                "percent_min": float(group["end_to_end_percent_of_duration"].min()),
                "percent_max": float(group["end_to_end_percent_of_duration"].max()),
                "peak_memory_max_gib": float(memory_gib.max()) if not memory_gib.empty else float("nan"),
                "peak_memory_median_gib": float(memory_gib.median()) if not memory_gib.empty else float("nan"),
            }
        )
    long_rows = per_recording[
        (per_recording["task"] == longest["task"]) & (per_recording["recording_id"] == longest["recording_id"])
    ]
    for _, row in long_rows.sort_values("torch_threads").iterrows():
        label = (
            f"Longest recording ({_task_label(longest['task'])}, {longest['duration_seconds']:.0f} s), "
            f"{_threads_label(row['torch_threads'])}"
        )
        memory = float(row["peak_rss_mib"]) / 1024.0 if "peak_rss_mib" in row else float("nan")
        formatted.append(
            {
                "Configuration": label,
                "Recordings, n": 1,
                "Duration, median (range) (s)": f"{row['source_duration_seconds']:.0f}",
                "Elapsed time, median (range) (s)": (
                    f"{row['end_to_end_seconds']:.2f} ({row.get('end_to_end_seconds_min', float('nan')):.2f}–"
                    f"{row.get('end_to_end_seconds_max', float('nan')):.2f} across trials)"
                ),
                "Elapsed time, median (range) (% of duration)": f"{row['end_to_end_percent_of_duration']:.1f}",
                "Peak memory, maximum (GiB)": f"{memory:.2f}",
            }
        )
        numeric.append(
            {
                "configuration": label,
                "torch_threads": int(row["torch_threads"]),
                "recordings": 1,
                "duration_median_s": float(row["source_duration_seconds"]),
                "elapsed_median_s": float(row["end_to_end_seconds"]),
                "elapsed_min_s": float(row.get("end_to_end_seconds_min", float("nan"))),
                "elapsed_max_s": float(row.get("end_to_end_seconds_max", float("nan"))),
                "percent_median": float(row["end_to_end_percent_of_duration"]),
                "peak_memory_max_gib": memory,
            }
        )
    return pd.DataFrame(formatted), pd.DataFrame(numeric), longest


def _thread_scaling(per_recording: pd.DataFrame) -> pd.DataFrame:
    """Totals over all benchmarked recordings per thread count: the evidence for
    where end-to-end time goes as threads are added."""
    rows: List[dict] = []
    for threads, group in per_recording.groupby("torch_threads", sort=True):
        rows.append(
            {
                "torch_threads": int(threads),
                "recordings": int(len(group)),
                "decode_s_total": float(group["decode_seconds_excluded"].sum()),
                "clip_assembly_s_total": float(group["tensorize_seconds_excluded"].sum()),
                "model_s_total": float(group["inference_seconds"].sum()),
                "end_to_end_s_total": float(group["end_to_end_seconds"].sum()),
                "decode_share_percent": float(
                    100.0 * group["decode_seconds_excluded"].sum() / group["end_to_end_seconds"].sum()
                ),
                "model_share_percent": float(
                    100.0 * group["inference_seconds"].sum() / group["end_to_end_seconds"].sum()
                ),
                "model_ms_per_clip": float(1000.0 * group["inference_seconds"].sum() / group["num_clips"].sum()),
            }
        )
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    base = table.iloc[0]
    table["model_speedup_vs_fewest_threads"] = base["model_s_total"] / table["model_s_total"]
    table["end_to_end_speedup_vs_fewest_threads"] = base["end_to_end_s_total"] / table["end_to_end_s_total"]
    table["model_change_vs_previous_percent"] = 100.0 * table["model_s_total"].pct_change()
    table["end_to_end_change_vs_previous_percent"] = 100.0 * table["end_to_end_s_total"].pct_change()
    table["decode_change_vs_previous_percent"] = 100.0 * table["decode_s_total"].pct_change()
    return table


def _reference_costs(reference_table: pd.DataFrame) -> pd.DataFrame:
    if reference_table.empty:
        return reference_table
    grouped = reference_table.groupby(["task", "seed", "torch_threads"]).agg(
        references=("reference_id", "nunique"),
        clips=("num_clips", "sum"),
        decode_s=("decode_seconds_excluded", "sum"),
        model_s=("backbone_seconds", "sum"),
        end_to_end_s=("end_to_end_seconds", "sum"),
        peak_memory_mib=("peak_rss_mib", "max"),
    )
    return grouped.groupby(["task", "torch_threads"]).median().reset_index()


def _sentence_case(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def _key_value(mapping: dict) -> pd.DataFrame:
    return pd.DataFrame([{"item": str(k), "value": str(v)} for k, v in mapping.items()])


def _s5_markdown(
    environment: dict,
    protocol: dict,
    summary: dict,
    per_recording: pd.DataFrame,
    table_formatted: pd.DataFrame,
    scaling: pd.DataFrame,
    reference_costs: pd.DataFrame,
    longest: dict,
) -> str:
    def ghz(value):
        try:
            return f"{float(value) / 1000.0:.2f} GHz"
        except (TypeError, ValueError):
            return "[clock]"

    tasks = ", ".join(_task_label(t) for t in sorted(per_recording["task"].unique()))
    one_thread = per_recording[per_recording["torch_threads"] == per_recording["torch_threads"].min()]
    resolutions = sorted(
        {f"{int(w)} × {int(h)}" for w, h in zip(one_thread.get("source_width", []), one_thread.get("source_height", []))}
    )
    rates = sorted({f"{float(v):g}" for v in one_thread.get("source_fps", [])})
    codecs = sorted({str(v) for v in one_thread.get("source_codec", []) if str(v) not in {"", "nan"}})
    seeds = sorted({int(s) for s in summary.get("seeds", [])}) or ["[seed]"]
    threads = sorted(int(t) for t in per_recording["torch_threads"].unique())
    profiles = summary.get("execution_profiles", {})
    profile_text = "; ".join(
        f"{t} thread{'s' if int(t) != 1 else ''}: micro-batch {p.get('micro_batch_size')}, {p.get('cpu_memory_format')}"
        for t, p in sorted(profiles.items(), key=lambda item: int(item[0]))
    )

    lines = [
        "## S5. CPU inference benchmark",
        "",
        (
            f"**Hardware.** {environment.get('cpu_name')} ({environment.get('physical_cores')} physical cores, "
            f"{environment.get('logical_cpus')} logical processors; nominal clock {ghz(environment.get('cpu_nominal_mhz'))}, "
            f"maximum reported {ghz(environment.get('cpu_max_mhz'))}), "
            f"{float(environment.get('ram_total_gib') or float('nan')):.0f} GiB RAM, {environment.get('os')}. "
            f"No GPU was used (CUDA available to PyTorch: {environment.get('cuda_available')})."
        ),
        "",
        (
            f"**Software.** Python {environment.get('python_version')}, PyTorch {environment.get('torch_version')} "
            f"({environment.get('torch_parallel_backend')}), NumPy {environment.get('numpy_version')}, and "
            f"OpenCV {environment.get('opencv_version')} for video decoding "
            f"({', '.join(sorted(set(str(v) for v in one_thread.get('decode_backend', [])))) or 'backend'} backend; "
            f"{environment.get('opencv_video_io')}). PyTorch intra-op threads were set with torch.set_num_threads "
            f"for each setting ({', '.join(str(t) for t in threads)}); OpenCV threading was set to "
            f"{protocol.get('opencv_threads_setting')}. Thread-related environment variables: "
            f"OMP_NUM_THREADS='{environment.get('env_OMP_NUM_THREADS', '')}', "
            f"MKL_NUM_THREADS='{environment.get('env_MKL_NUM_THREADS', '')}'. "
            f"Computation used {environment.get('precision')}."
        ),
        "",
        (
            f"**Recordings.** For each task ({tasks}), one trained Mean Fusion + Consistency model "
            f"(seed {', '.join(str(s) for s in seeds)}) scored three official training recordings: the shortest, "
            f"median-length, and longest by 2.5-Hz grid length ({len(one_thread)} recordings; duration "
            f"{_range_text(one_thread['source_duration_seconds'], 0)} s, median (range)). Source videos were "
            f"{', '.join(resolutions) or '[resolution]'} pixels at {', '.join(rates) or '[fps]'} fps"
            f"{' (' + ', '.join(codecs) + ')' if codecs else ''}. The longest recording, used as the "
            f"10-min example, was {longest['recording_id']} ({_task_label(longest['task'])}, "
            f"{longest['duration_seconds']:.0f} s)."
        ),
        "",
        (
            f"**Protocol.** Each timed trial scored a recording end to end from its source file: "
            f"{protocol.get('timed_unit')}. Reference features were computed once per model with the same "
            f"trial protocol and are reported separately. Warm-up: {protocol.get('warm_up')}. File access: "
            f"{protocol.get('file_io')}. Each recording was timed in "
            f"{protocol.get('timed_trials_per_recording_and_setting')} trials per thread setting, each setting "
            f"with its fastest micro-batch size and memory layout from a preliminary sweep ({profile_text}). "
            f"Elapsed time was measured with {protocol.get('clock')}; aggregation: {protocol.get('aggregation')}."
        ),
        "",
        f"**Memory.** Peak memory was the {protocol.get('memory')}. It includes the Python process, libraries, "
        "model, cached reference features, and decoded frames.",
        "",
    ]

    if len(scaling) >= 2:
        sentences = []
        for _, row in scaling.iterrows():
            sentences.append(
                f"with {_threads_label(row['torch_threads'])}, decoding took {row['decode_share_percent']:.0f}% "
                f"and the model {row['model_share_percent']:.0f}% of total end-to-end time"
            )
        changes = []
        for previous, current in zip(scaling.iloc[:-1].itertuples(), scaling.iloc[1:].itertuples()):
            changes.append(
                f"from {previous.torch_threads} to {current.torch_threads} threads, end-to-end time changed by "
                f"{current.end_to_end_change_vs_previous_percent:+.1f}%, model time by "
                f"{current.model_change_vs_previous_percent:+.1f}%, and decoding time by "
                f"{current.decode_change_vs_previous_percent:+.1f}%"
            )
        lines += [
            "**Thread scaling.** Totals over all benchmarked recordings (Table S5b): "
            + "; ".join(sentences) + ". " + _sentence_case("; ".join(changes)) + ". "
            "[Author: state the interpretation these numbers support.]",
            "",
        ]

    if not reference_costs.empty:
        parts = [
            f"{_range_text(group['end_to_end_s'], 2)} s with {_threads_label(threads_value)}"
            for threads_value, group in reference_costs.groupby("torch_threads", sort=True)
        ]
        lines += [
            (
                "**Reference encoding.** Encoding the three references once per model, including decoding, took "
                + ", ".join(parts)
                + " (median (range) across tasks). This one-off cost is not included in Table S5."
            ),
            "",
        ]

    lines += [
        "Results apply to the single workstation tested. They describe scoring of complete recordings after a "
        "session, not real-time (streaming) performance, and may differ on other hardware.",
        "",
        (
            "**Table S5.** CPU inference on a single workstation. Times are wall-clock end-to-end scoring from the "
            f"source video file, including decoding; each recording's value is the median of "
            f"{protocol.get('timed_trials_per_recording_and_setting')} trials, and rows give the median (range) "
            "across recordings. Peak memory is the maximum across recordings."
        ),
        "",
    ]
    header = list(table_formatted.columns)
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join("---" for _ in header) + " |")
    for _, row in table_formatted.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in header) + " |")
    lines.append("")
    return "\n".join(lines)


def build_s5_report(
    run_dirs: Sequence,
    output_path,
    split_name: Optional[str] = "train",
    subdir: Optional[str] = None,
    markdown_path=None,
) -> Optional[Path]:
    """Build everything Supplementary Section S5 needs from saved results only.

    Writes a workbook (Table S5, its numeric values, per-recording rows, thread
    scaling, reference encoding, environment, protocol) and a Markdown draft of
    the S5 text with every value filled in.
    """
    video_table, reference_table, summaries = _load_s5_inputs(run_dirs, subdir, split_name)
    if video_table is None or video_table.empty:
        print("[S5] No per-video results found; nothing written.")
        return None

    per_recording = _per_recording_medians(video_table)
    table_formatted, table_numeric, longest = _table_s5(per_recording)
    scaling = _thread_scaling(per_recording)
    reference_costs = _reference_costs(reference_table)

    environment = dict((summaries[0].get("environment") or {})) if summaries else {}
    protocol = dict((summaries[0].get("protocol") or {})) if summaries else {}
    cpu_names = {str((s.get("environment") or {}).get("cpu_name")) for s in summaries}
    if len(cpu_names) > 1:
        print(f"[S5 WARNING] Runs come from different CPUs: {sorted(cpu_names)}")
    summary = {
        "seeds": sorted({int(s.get("seed")) for s in summaries if s.get("seed") is not None}),
        "execution_profiles": (summaries[0].get("execution_profiles") or {}) if summaries else {},
    }

    recording_columns = [
        c for c in (
            "task", "recording_id", "torch_threads", "seeds", "source_duration_seconds", "source_width",
            "source_height", "source_fps", "source_codec", "source_file_mib", "grid_frames", "num_clips",
            "first_decode_seconds_untimed", "decode_seconds_excluded", "tensorize_seconds_excluded",
            "inference_seconds", "end_to_end_seconds", "end_to_end_seconds_min", "end_to_end_seconds_max",
            "end_to_end_percent_of_duration", "end_to_end_seconds_per_video_minute", "timed_trials",
            "peak_rss_mib", "decoded_grid_mib", "total_gflops",
        ) if c in per_recording.columns
    ]
    per_recording_out = per_recording[recording_columns].copy()
    if "total_gflops" in per_recording_out.columns:
        per_recording_out["gflops_one_mac_one_op"] = per_recording_out["total_gflops"] / 2.0

    sheets: Dict[str, pd.DataFrame] = {
        "Table_S5": table_formatted,
        "Table_S5_numeric": table_numeric,
        "Table_S5b_thread_scaling": scaling,
        "per_recording": per_recording_out,
        "reference_encoding": reference_costs,
        "environment": _key_value({k: v for k, v in environment.items() if k != "torch_parallel_info"}),
        "torch_parallel_info": pd.DataFrame(
            {"line": str(environment.get("torch_parallel_info", "")).splitlines()}
        ),
        "protocol": _key_value(protocol),
    }
    path = _write_workbook(sheets, Path(output_path))
    markdown = _s5_markdown(
        environment, protocol, summary, per_recording, table_formatted, scaling, reference_costs, longest
    )
    markdown_path = Path(markdown_path) if markdown_path else Path(output_path).with_suffix(".md")
    markdown_path.write_text(markdown, encoding="utf-8")
    print(f"[S5] Saved: {path}\n[S5] Saved: {markdown_path}")
    print(table_formatted.to_string(index=False))
    return path
