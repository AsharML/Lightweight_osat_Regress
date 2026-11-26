"""Per-recording training and inference steps shared by the LASANA trainers."""

from __future__ import annotations

from lasana_osat.models import _total_regression_loss
from lasana_osat.runtime import _watchdog_touch
from lasana_osat.training import _extract_branch_details
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
import torch.nn.functional as F
import pandas as pd
import numpy as np
import torch.nn as nn
from lasana_osat.core import (
    LasanaX3DVideoDataset,
    _amp_context,
    compute_metrics,
    freeze_batchnorm_stats,
    prepare_clips,
)
from lasana_osat.errors import compute_error_metrics


def _backbone_features_no_grad(
    model: nn.Module,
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


def train_one_video(
    model: nn.Module,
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
    model: nn.Module,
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
