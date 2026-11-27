"""Single training loop shared by every LASANA experiment.

``train(config)`` runs one task and seed. ``config["experiment"]`` names the
experiment (``full_video``, ``fixed_count``, or ``duration_residual``); the
experiment object supplies everything that differs between them (frame cache,
regression target, datasets, output naming, and extra outputs). Everything
else is common:

* X3D-XS backbone with stages 1-3 frozen and the classifier, head activation
  and head dropout removed (``models.X3DXSStage4MultiRefRegressor``).
* Top-scoring training references, excluded from target training, re-encoded
  with training augmentation at the start of every epoch and without
  augmentation for validation and final evaluation.
* Huber loss, Adam with separate backbone and head learning rates, gradient
  clipping, one recording per optimizer step.
* Validation every ``eval_every`` epochs. The selection metric is validation
  CCC, exponentially smoothed with ``ccc_smoothing_factor`` (0 disables
  smoothing). A checkpoint is saved only on strict improvement; training stops
  after ``patience`` checks without improvement. Training-split metrics are not
  used for selection and the training split is not re-evaluated.
* Atomic best/last checkpoints, epoch rollback with loader-worker fallback, and
  a hang watchdog that restarts a stalled attempt from the last checkpoint.
"""

from __future__ import annotations

import copy
import faulthandler
import gc
import json
import os
import pickle
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from lasana_osat.core import (
    TASK_DEFAULT_LR,
    LasanaRecord,
    _atomic_torch_save,
    _history_indicates_early_stop,
    _is_recoverable_loader_error,
    _load_history,
    _load_training_checkpoint,
    _make_loader,
    _shutdown_loader,
    _worker_fallback_sequence,
    _write_crash_report,
    canonical_lasana_task,
    count_parameters,
    discover_lasana_records,
    set_reproducible_seed,
)
from lasana_osat.errors import load_lasana_error_labels
from lasana_osat.models import X3DXSStage4MultiRefRegressor
from lasana_osat.references import choose_train_reference_bank
from lasana_osat.runtime import (
    _forward_watchdog_child_output,
    _set_watchdog_heartbeat,
    _watchdog_touch,
)
from lasana_osat.training import (
    _capture_rng_state,
    _make_grad_scaler,
    _restore_model_optimizer,
)

CODE_VERSION = "2026-11-26-lasana-unified-trainer-v1"

# Representative LASANA error pooling per task (used only when error labels
# are loaded; every paper configuration is regression-only).
LASANA_BASELINE_ERROR_POOLING = {
    "PegTransfer": "max",
    "CircleCutting": "mean",
    "BalloonResection": "mean",
    "SutureAndKnot": "max",
}

# Settings that must match a checkpoint before it is resumed. Experiments add
# their own sampling and target keys.
BASE_CRITICAL_CONFIG_KEYS: Tuple[str, ...] = (
    "frame_grid_fps", "frame_cache_size", "crop_size", "frame_jpeg_quality",
    "train_clips_per_video", "train_sample_ratio", "max_train_clips",
    "eval_clips_per_video", "eval_sample_ratio", "max_eval_clips",
    "augmentation_random_crop", "augmentation_probability",
    "augmentation_flip_probability", "augmentation_rotation_degrees",
    "augmentation_translate_pixels", "augmentation_scale_min",
    "augmentation_scale_max", "augmentation_brightness_min",
    "augmentation_brightness_max", "augmentation_contrast_min",
    "augmentation_contrast_max", "augmentation_saturation_min",
    "augmentation_saturation_max", "num_references", "reference_selection",
    "exclude_references_from_targets", "attention_dim", "attention_heads",
    "projection_dropout", "attention_dropout", "use_positional_encoding",
    "pooling_mode", "pooling_attention_hidden_dim", "pooling_attention_dropout",
    "regression_hidden_dim", "regression_dropout", "reference_aggregation",
    "reference_gate_hidden_dim", "reference_gate_dropout", "use_absolute_branch",
    "duration", "duration_control", "use_duration_control",
    "duration_embedding_dim", "duration_mean_train", "duration_std_train",
    "prediction_mode", "absolute_pooling_mode",
    "absolute_pooling_attention_hidden_dim", "absolute_pooling_attention_dropout",
    "absolute_hidden_dim", "absolute_dropout", "fusion_mode",
    "fusion_gate_hidden_dim", "fusion_gate_dropout", "absolute_aux_loss_weight",
    "exemplar_aux_loss_weight", "enable_error_prediction", "objective_mode",
    "error_name", "error_pooling_mode", "error_prediction_mode",
    "error_hidden_dim", "error_dropout", "error_use_reference_label",
    "error_reference_aggregation", "error_reference_gate_hidden_dim",
    "error_reference_gate_dropout", "error_fusion_mode",
    "error_fusion_gate_hidden_dim", "error_fusion_gate_dropout",
    "error_loss_weight", "error_pos_weight", "absolute_error_aux_loss_weight",
    "exemplar_error_aux_loss_weight", "error_consistency_loss_weight",
    "error_threshold", "selection_metric", "ccc_smoothing_factor",
)


def get_experiment(name: str):
    """Return the experiment object registered under ``name``."""
    from lasana_osat.experiments import EXPERIMENTS

    key = str(name).strip().lower()
    if key not in EXPERIMENTS:
        raise ValueError(
            f"Unknown experiment {name!r}; choose one of {sorted(EXPERIMENTS)}."
        )
    return EXPERIMENTS[key]


# -----------------------------------------------------------------------------
# Checkpoints and evaluation
# -----------------------------------------------------------------------------


def _checkpoint_payload(
    *,
    experiment,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    score_mean: float,
    score_std: float,
    parameters: Dict[str, int],
    config: dict,
    reference_records: Sequence[LasanaRecord],
    best_epoch: int,
    tracked_ccc: Optional[float],
    best_smoothed_ccc: float,
    checks_without_improvement: int,
    raw_val_metrics: Optional[Dict[str, float]],
    training_complete: bool,
    stop_reason: Optional[str],
) -> dict:
    payload = {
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
        "reference_ids": [str(r.recording_id) for r in reference_records],
        "reference_scores": [float(r.score) for r in reference_records],
        "rng_state": _capture_rng_state(),
        "code_version": CODE_VERSION,
        "experiment": experiment.name,
    }
    payload.update(experiment.checkpoint_extras(config, score_mean, score_std))
    return payload


def _reuse_checkpoint_config(config: dict, checkpoint: dict, experiment) -> dict:
    if not bool(config.get("reuse_data_config_from_checkpoint", True)):
        return config
    saved = checkpoint.get("config") or {}
    changed: List[str] = []
    for key in BASE_CRITICAL_CONFIG_KEYS + tuple(experiment.critical_config_keys):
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
    experiment,
    split_name: str,
    dataset: Dataset,
    model: nn.Module,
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
            return experiment.run_loader(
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


def smoothed_selection_value(
    tracked: Optional[float], current: float, smoothing: float
) -> float:
    """Section 2.7: the first finite validation value initializes the tracked
    value; later checks use ``smoothing * tracked + (1 - smoothing) * current``.
    ``smoothing=0`` selects on the raw value."""
    if tracked is None:
        return current
    return smoothing * tracked + (1.0 - smoothing) * current


def _restore_selection_state(checkpoint: dict) -> Tuple[Optional[float], float]:
    tracked = checkpoint.get("tracked_val_ccc")
    if tracked is not None:
        tracked = float(tracked)
    best = float(checkpoint.get("best_smoothed_ccc", tracked or -float("inf")))
    return tracked, best


# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------


def _configure_objective(config: dict, experiment, task: str, root: str,
                         records: Sequence[LasanaRecord],
                         train_records_all: Sequence[LasanaRecord]) -> None:
    """Resolve the regression/error objective and the selection metric."""
    if not experiment.uses_error_labels:
        config["objective_mode"] = "regression_only"
        config["enable_error_prediction"] = False
        config["selection_metric"] = "ccc"
        config["error_pooling_mode"] = "mean"
        config["error_name"] = "disabled"
        return

    error_labels, error_name = load_lasana_error_labels(
        root, task, annotation_dir=config.get("annotation_dir")
    )
    missing = [r.recording_id for r in records if r.recording_id not in error_labels]
    if missing:
        raise KeyError(
            f"Missing error labels for {len(missing)} discovered recordings. "
            f"First: {missing[:10]}"
        )
    config["error_labels_by_id"] = error_labels
    config["error_name"] = error_name
    pooling = str(config.get("error_pooling_mode", "baseline")).strip().lower()
    if pooling in {"baseline", "paper", "auto"}:
        pooling = LASANA_BASELINE_ERROR_POOLING[task]
    if pooling not in {"mean", "max"}:
        raise ValueError("error_pooling_mode must be 'baseline', 'mean', or 'max'.")
    config["error_pooling_mode"] = pooling

    objective_mode = str(config.get("objective_mode", "regression_only")).strip().lower()
    if objective_mode not in {"joint", "regression_only", "error_only"}:
        raise ValueError(
            "objective_mode must be 'joint', 'regression_only', or 'error_only'."
        )
    config["objective_mode"] = objective_mode
    if objective_mode != "regression_only":
        config["enable_error_prediction"] = True
    elif "enable_error_prediction" not in config:
        config["enable_error_prediction"] = False

    values = np.asarray(
        [error_labels[r.recording_id] for r in train_records_all], dtype=np.float64
    )
    requested = config.get("error_pos_weight", 1.0)
    if isinstance(requested, str):
        if requested.strip().lower() != "auto":
            raise ValueError("error_pos_weight must be numeric or 'auto'.")
        positives = int(np.sum(values == 1.0))
        negatives = int(np.sum(values == 0.0))
        if positives == 0:
            raise RuntimeError("Training split contains no positive error examples.")
        config["error_pos_weight"] = float(negatives / positives)
    else:
        config["error_pos_weight"] = float(requested)

    selection_metric = str(
        config.get(
            "selection_metric",
            "error_accuracy" if objective_mode == "error_only" else "ccc",
        )
    ).strip().lower()
    aliases = {
        "accuracy": "error_accuracy",
        "balanced_accuracy": "error_balanced_accuracy",
        "bacc": "error_balanced_accuracy",
    }
    selection_metric = aliases.get(selection_metric, selection_metric)
    if selection_metric not in {"ccc", "error_accuracy", "error_balanced_accuracy"}:
        raise ValueError(
            "selection_metric must be 'ccc', 'error_accuracy', or "
            "'error_balanced_accuracy'."
        )
    if selection_metric.startswith("error_") and not bool(
        config.get("enable_error_prediction", True)
    ):
        raise ValueError(
            "An error-based selection_metric requires enable_error_prediction=True."
        )
    config["selection_metric"] = selection_metric


def _train_impl(config: dict) -> str:
    config = copy.deepcopy(config)
    experiment = get_experiment(config.get("experiment", "full_video"))
    config["experiment"] = experiment.name
    experiment.configure(config)
    _watchdog_touch(force=True)

    root = str(config["lasana_root"])
    task = canonical_lasana_task(config["task_name"])
    camera = str(config.get("camera", "left")).lower()
    seed = int(config.get("seed", 2))
    set_reproducible_seed(seed, deterministic=bool(config.get("deterministic", False)))
    cv2.setNumThreads(0)

    device = torch.device(
        config.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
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

    _configure_objective(config, experiment, task, root, records, train_records_all)
    selection_metric = str(config["selection_metric"])
    objective_mode = str(config["objective_mode"])

    experiment.before_output(config, train_records_all, val_records, test_records)
    method_name = experiment.method_name(config, task, seed)
    config["resolved_method_name"] = method_name
    output_root = Path(config.get("output_root") or experiment.default_output_root(root))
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
        if bool(config.get("resume_from_last_checkpoint", True)) and last_checkpoint_path.exists():
            metadata_path = last_checkpoint_path
        elif checkpoint_path.exists():
            metadata_path = checkpoint_path
        if metadata_path is not None:
            metadata_checkpoint = _load_training_checkpoint(metadata_path, torch.device("cpu"))
            config = _reuse_checkpoint_config(config, metadata_checkpoint, experiment)
            experiment.after_checkpoint_config(config)

    saved_reference_ids = None
    if metadata_checkpoint is not None:
        saved_reference_ids = metadata_checkpoint.get("reference_ids")
    reference_records = choose_train_reference_bank(
        train_records_all,
        num_references=max(1, int(config.get("num_references", 3))),
        strategy=str(config.get("reference_selection", "top")),
        explicit_ids=saved_reference_ids,
    )
    reference_ids = {str(r.recording_id) for r in reference_records}
    if bool(config.get("exclude_references_from_targets", True)):
        train_records = [r for r in train_records_all if str(r.recording_id) not in reference_ids]
    else:
        train_records = list(train_records_all)
    if not train_records:
        raise RuntimeError("Reference selection left no target training records.")

    print(f"\n--- LASANA {task} ({camera} camera) | experiment={experiment.name} ---")
    print(
        f"Records: {len(records)} | target-train={len(train_records)} | "
        f"references={len(reference_records)} | val={len(val_records)} | "
        f"test={len(test_records)}"
    )
    print("=" * 100)
    print(method_name)
    print("=" * 100)
    print(
        "Architecture: X3D-XS | frozen stem/stages 1-3; trainable Stage 4 + X3D head "
        "(classifier, activation and dropout removed) -> 2048-D clip features "
        f"-> 2048->{int(config.get('attention_dim', 128))} projection | "
        f"prediction={config.get('prediction_mode')} | "
        f"{int(config.get('attention_heads', 4))}-head cross-attention | "
        f"{config.get('pooling_mode', 'attentive')} pooling | "
        f"{config.get('reference_aggregation', 'gated')} reference aggregation"
    )
    print(
        f"Augmentation: {str(config.get('augmentation_backend', 'gpu')).upper()} backend | "
        f"training probability={float(config.get('augmentation_probability', 0.9)):.2f}"
    )
    print(f"Objective: {objective_mode} | selection={selection_metric} | device={device}")

    _watchdog_touch(force=True)
    frame_dirs = experiment.prepare_frames(
        records=records,
        train_records_all=train_records_all,
        val_records=val_records,
        test_records=test_records,
        config=config,
    )
    _watchdog_touch(force=True)
    for line in experiment.describe_sampling(config):
        print(line)

    # Duration statistics from official TRAIN recordings only.
    train_duration_values = experiment.duration_seconds(train_records_all, frame_dirs, config)
    config["duration_mean_train"] = float(np.mean(train_duration_values))
    config["duration_std_train"] = max(float(np.std(train_duration_values, ddof=0)), 1e-8)

    score_mean, score_std = experiment.targets(train_records_all, frame_dirs, config)
    print(
        f"Target normalization (TRAIN only, {experiment.target_name}): "
        f"mean={score_mean:.6f}, std={score_std:.6f}"
    )

    datasets = experiment.build_datasets(
        train_records=train_records,
        val_records=val_records,
        test_records=test_records,
        reference_records=reference_records,
        frame_dirs=frame_dirs,
        score_mean=score_mean,
        score_std=score_std,
        config=config,
    )

    model = X3DXSStage4MultiRefRegressor(config).to(device)
    parameters = count_parameters(model)
    print(
        f"Model parameters: total={parameters['total']:,} | "
        f"trainable={parameters['trainable']:,}"
    )

    task_lr = TASK_DEFAULT_LR[task]
    backbone_lr = float(config.get("backbone_learning_rate", task_lr))
    attention_lr = float(config.get("attention_learning_rate", 1e-4))
    trainable_backbone_parameters = [
        p for p in model.backbone.parameters() if p.requires_grad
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
    loss_fn = nn.HuberLoss(delta=float(config.get("huber_delta", 0.5)), reduction="mean")
    scaler = _make_grad_scaler(
        device=device,
        amp_enabled=bool(config.get("amp", True)),
        amp_dtype=str(config.get("amp_dtype", "bfloat16")),
    )

    max_epochs = int(config.get("max_epochs", 200))
    eval_every = max(1, int(config.get("eval_every", 2)))
    patience = int(config.get("patience", 15))
    if selection_metric == "ccc":
        smoothing = float(config.get("ccc_smoothing_factor", experiment.default_ccc_smoothing))
        min_delta = float(config.get("selection_min_delta", 0.0))
    else:
        smoothing = float(config.get("error_selection_smoothing", 0.0))
        min_delta = float(config.get("error_selection_min_delta", 0.0))
    if not 0.0 <= smoothing < 1.0:
        raise ValueError("ccc_smoothing_factor must be in [0, 1).")
    config["ccc_smoothing_factor"] = smoothing
    print(
        f"Selection: validation {selection_metric}, smoothing={smoothing:g} "
        f"({'unsmoothed' if smoothing == 0.0 else 'exponential'}), "
        f"every {eval_every} epochs, patience={patience}, max_epochs={max_epochs}"
    )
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
            raise FileNotFoundError(f"run_mode='evaluate' requires: {checkpoint_path}")
        checkpoint = _load_training_checkpoint(checkpoint_path, device)
        _restore_model_optimizer(checkpoint, model, optimizer, False, False)
        best_epoch = int(checkpoint.get("epoch", 0))
        tracked_ccc, best_smoothed_ccc = _restore_selection_state(checkpoint)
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
        tracked_ccc, best_smoothed_ccc = _restore_selection_state(checkpoint)
        checks_without_improvement = int(checkpoint.get("checks_without_improvement", 0))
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
        ) and _history_indicates_early_stop(history_df, checkpoint_best_epoch, patience)
        if inferred_complete:
            _restore_model_optimizer(checkpoint, model, optimizer, False, False)
            best_epoch = checkpoint_best_epoch
            tracked_ccc, best_smoothed_ccc = _restore_selection_state(checkpoint)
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
            tracked_ccc, best_smoothed_ccc = _restore_selection_state(checkpoint)
            checks_without_improvement = 0
            if not history_df.empty and "epoch" in history_df.columns:
                history_df = history_df[history_df["epoch"] <= best_epoch]
                history = history_df.to_dict(orient="records")
            print(
                f"[START FROM BEST] Loaded epoch {best_epoch}; "
                f"continuing at epoch {start_epoch}."
            )

    def payload(epoch: int, raw_val_metrics, complete: bool, reason) -> dict:
        return _checkpoint_payload(
            experiment=experiment,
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
            checks_without_improvement=checks_without_improvement,
            raw_val_metrics=raw_val_metrics,
            training_complete=complete,
            stop_reason=reason,
        )

    if not training_complete:
        if not last_checkpoint_path.exists() or run_mode == "restart":
            _atomic_torch_save(payload(start_epoch - 1, None, False, None), last_checkpoint_path)

        train_worker_sequence = _worker_fallback_sequence(config, train=True)
        eval_worker_sequence = _worker_fallback_sequence(config, train=False)
        active_train_worker_index = 0
        active_eval_worker_index = 0
        max_epoch_retries = max(0, int(config.get("max_epoch_loader_retries", 3)))

        train_loader: Optional[DataLoader] = _make_loader(
            datasets["train"], True, config,
            worker_override=train_worker_sequence[active_train_worker_index],
        )
        val_loader: Optional[DataLoader] = _make_loader(
            datasets["val"], False, config,
            worker_override=eval_worker_sequence[active_eval_worker_index],
        )
        training_start = time.perf_counter()

        try:
            for epoch in range(start_epoch, max_epochs + 1):
                _watchdog_touch(force=True)
                experiment.on_train_epoch(datasets, epoch)
                attempt = 0
                while True:
                    epoch_start = time.perf_counter()
                    try:
                        if train_loader is None or val_loader is None:
                            raise RuntimeError("Training/validation loader is unavailable.")

                        # Training references: current backbone, training
                        # augmentation, deterministic starts; refreshed each epoch.
                        train_reference_bank = experiment.build_reference_bank(
                            model, datasets["reference_train"], device, config,
                            description=f"Epoch {epoch} train references",
                        )
                        train_loss, train_metrics, _ = experiment.run_loader(
                            model, train_loader, train_reference_bank, device, config,
                            score_mean, score_std,
                            optimizer=optimizer, loss_fn=loss_fn, scaler=scaler,
                        )
                        del train_reference_bank
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                        val_loss = float("nan")
                        val_metrics = {
                            "mae": float("nan"), "spearman": float("nan"),
                            "pearson": float("nan"), "ccc": float("nan"),
                            "error_accuracy": float("nan"),
                            "error_balanced_accuracy": float("nan"),
                            "error_sensitivity": float("nan"),
                            "error_specificity": float("nan"),
                        }
                        improved = False

                        if epoch % eval_every == 0 or epoch == max_epochs:
                            experiment.on_validation(datasets, epoch, eval_every)
                            eval_reference_bank = experiment.build_reference_bank(
                                model, datasets["reference_eval"], device, config,
                                description=f"Epoch {epoch} eval references",
                            )
                            val_loss, val_metrics, _ = experiment.run_loader(
                                model, val_loader, eval_reference_bank, device, config,
                                score_mean, score_std,
                                optimizer=None, loss_fn=loss_fn,
                            )
                            del eval_reference_bank
                            current = float(val_metrics[selection_metric])
                            if np.isfinite(current):
                                tracked_ccc = smoothed_selection_value(
                                    tracked_ccc, current, smoothing
                                )
                                if tracked_ccc > best_smoothed_ccc + min_delta:
                                    best_smoothed_ccc = tracked_ccc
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
                        if not _is_recoverable_loader_error(exc) or attempt >= max_epoch_retries:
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

                        rollback = _load_training_checkpoint(last_checkpoint_path, device)
                        _restore_model_optimizer(
                            rollback, model, optimizer, load_optimizer=True,
                            restore_rng=bool(config.get("restore_rng_on_retry", True)),
                        )
                        best_epoch = int(rollback.get("best_epoch", 0))
                        tracked_ccc, best_smoothed_ccc = _restore_selection_state(rollback)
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
                            f"[EPOCH RETRY] Restored completed epoch "
                            f"{rollback.get('epoch', 0)}; retrying epoch {epoch} "
                            f"with train_workers={train_workers}, eval_workers={eval_workers}."
                        )
                        train_loader = _make_loader(
                            datasets["train"], True, config, worker_override=train_workers
                        )
                        val_loader = _make_loader(
                            datasets["val"], False, config, worker_override=eval_workers
                        )
                        attempt += 1

                epoch_seconds = time.perf_counter() - epoch_start
                elapsed = time.perf_counter() - training_start
                average_epoch_seconds = elapsed / max(1, epoch - start_epoch + 1)
                remaining = max(0.0, average_epoch_seconds * (max_epochs - epoch))
                row = {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    **{f"train_{k}": v for k, v in train_metrics.items()},
                    "val_loss": val_loss,
                    **{f"val_{k}": v for k, v in val_metrics.items()},
                    "tracked_val_ccc": tracked_ccc,
                    "selection_metric": selection_metric,
                    "tracked_validation_metric": tracked_ccc,
                    "best_epoch": best_epoch,
                    "epoch_seconds": epoch_seconds,
                    "estimated_remaining_hours": remaining / 3600.0,
                    "train_workers": train_worker_sequence[active_train_worker_index],
                    "val_workers": eval_worker_sequence[active_eval_worker_index],
                }
                history.append(row)
                pd.DataFrame(history).to_csv(history_path, index=False)

                epoch_payload = payload(epoch, val_metrics, False, None)
                if improved:
                    _atomic_torch_save(epoch_payload, checkpoint_path)
                if bool(config.get("save_last_checkpoint", True)):
                    _atomic_torch_save(epoch_payload, last_checkpoint_path)
                _watchdog_touch(force=True)

                if epoch == 1 or epoch % print_every == 0 or improved:
                    message = (
                        f"Epoch {epoch:03d} | "
                        f"{experiment.format_metrics('train', train_loss, train_metrics)}"
                    )
                    if np.isfinite(val_loss):
                        message += f" | {experiment.format_metrics('val', val_loss, val_metrics)}"
                        message += (
                            f" | tracked {selection_metric} {tracked_ccc:.3f} | best {best_epoch}"
                        )
                    message += (
                        f" | workers train={train_worker_sequence[active_train_worker_index]}"
                        f"/val={eval_worker_sequence[active_eval_worker_index]}"
                        f" | {epoch_seconds / 60.0:.1f} min | ETA {remaining / 3600.0:.1f} h"
                    )
                    print(message)

                if patience > 0 and checks_without_improvement >= patience:
                    training_complete = True
                    stop_reason = "early_stop"
                    print(
                        f"[EARLY STOP] No validation {selection_metric} improvement "
                        f"for {patience} validation checks."
                    )
                    _atomic_torch_save(
                        payload(epoch, val_metrics, True, stop_reason), last_checkpoint_path
                    )
                    break

            if not training_complete:
                training_complete = True
                stop_reason = "max_epochs"
                _atomic_torch_save(
                    payload(max_epochs, None, True, stop_reason), last_checkpoint_path
                )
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

    final_reference_bank = experiment.build_reference_bank(
        model, datasets["reference_eval"], device, config,
        description="Final reference bank",
    )

    final_tables: List[pd.DataFrame] = []
    final_metrics: Dict[str, dict] = {}
    for split_name, dataset in (("val", datasets["val_final"]), ("test", datasets["test_final"])):
        split_loss, split_metrics, table = _evaluate_dataset_with_retries(
            experiment=experiment,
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
        print(experiment.final_split_message(split_name, split_metrics))

    pd.concat(final_tables, ignore_index=True).to_csv(output_dir / "predictions.csv", index=False)
    experiment.reference_table(final_reference_bank).to_csv(
        output_dir / "reference_bank.csv", index=False
    )

    config_for_output = copy.deepcopy(config)
    config_for_output.pop("error_labels_by_id", None)
    summary = {
        "method_name": method_name,
        "experiment": experiment.name,
        "code_version": CODE_VERSION,
        "experiment_version": experiment.version,
        "task": task,
        "camera": camera,
        "best_epoch": int(best_checkpoint["epoch"]),
        "selection_metric": selection_metric,
        "ccc_smoothing_factor": smoothing,
        "tracked_validation_metric": float(best_checkpoint.get("tracked_val_ccc", float("nan"))),
        "score_mean_train": score_mean,
        "score_std_train": score_std,
        "parameters": parameters,
        "metrics": final_metrics,
        "config": config_for_output,
        "reference_bank": experiment.reference_summary(final_reference_bank, config),
        "architecture": {
            "backbone": "x3d_xs",
            "backbone_head_activation_removed": True,
            "backbone_head_dropout_removed": True,
            "backbone_feature_dim": int(model.backbone.feature_dim),
            "absolute_branch": bool(config.get("use_absolute_branch", True)),
            "prediction_mode": config.get("prediction_mode"),
            "fusion_mode": config.get("fusion_mode"),
            "consistency_loss_weight": float(config.get("consistency_loss_weight", 0.0)),
            "absolute_aux_loss_weight": float(config.get("absolute_aux_loss_weight", 0.0)),
            "exemplar_aux_loss_weight": float(config.get("exemplar_aux_loss_weight", 0.0)),
            "objective_mode": objective_mode,
            "error_name": config.get("error_name"),
        },
        "sampling": experiment.sampling_summary(config),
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
    summary.update(experiment.summary_extras(config, score_mean, score_std))
    (output_dir / "config_and_metrics.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    del final_reference_bank
    model = None  # release GPU memory before returning
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _watchdog_touch(force=True)
    return str(output_dir)


# -----------------------------------------------------------------------------
# Hang watchdog
# -----------------------------------------------------------------------------


def _watchdog_child_main(config_path: str, result_path: str, heartbeat_path: str) -> int:
    """Run one training attempt in a fresh child process."""
    _set_watchdog_heartbeat(heartbeat_path)
    _watchdog_touch(force=True)
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    try:
        with open(config_path, "rb") as handle:
            config = pickle.load(handle)
        result = _train_impl(config)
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


def train(config: dict) -> str:
    """Train one task/seed, restarting from the last completed epoch on a stall.

    Returns the output directory.
    """
    config = copy.deepcopy(config)
    if not bool(config.get("hang_watchdog", True)):
        return _train_impl(config)

    stall_seconds = max(60.0, float(config.get("hang_watchdog_timeout_seconds", 600.0)))
    poll_seconds = min(
        stall_seconds / 4.0,
        max(1.0, float(config.get("hang_watchdog_poll_seconds", 15.0))),
    )
    max_restarts = max(0, int(config.get("hang_watchdog_max_restarts", 3)))
    terminate_grace = max(1.0, float(config.get("hang_watchdog_terminate_grace_seconds", 10.0)))

    # The supervisor needs an epoch checkpoint to restart from.
    config["save_last_checkpoint"] = True

    with tempfile.TemporaryDirectory(prefix="lasana_watchdog_") as temp_dir:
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
                sys.executable, "-u", "-m", __name__, "--watchdog-child",
                str(config_path), str(result_path), str(heartbeat_path),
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
                for part in (str(Path(__file__).resolve().parents[1]), os.environ.get("PYTHONPATH", ""))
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
                name=f"lasana-watchdog-output-{attempt + 1}",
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
                        f"[HANG WATCHDOG] No forward progress for {idle_seconds:.0f}s. "
                        "Capturing the frozen stack and terminating this attempt.",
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


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--watchdog-child":
        raise SystemExit(_watchdog_child_main(sys.argv[2], sys.argv[3], sys.argv[4]))
    raise SystemExit("Use lasana_osat.trainer.train(config) or scripts/run_experiment.py.")
