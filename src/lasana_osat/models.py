"""Shared models code used by the LASANA trainers."""

from __future__ import annotations

from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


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
