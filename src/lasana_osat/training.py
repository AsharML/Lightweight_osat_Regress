"""Shared training code used by the LASANA trainers."""

from __future__ import annotations

from typing import Dict
from typing import Optional
import math
import numpy as np
import random
import torch
from lasana_osat.core import _restore_rng_state
from lasana_osat.models import X3DStage4MultiRefRegressor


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


def _capture_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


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
