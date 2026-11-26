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
import torch.nn as nn
from lasana_osat.core import _amp_context, prepare_clips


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
