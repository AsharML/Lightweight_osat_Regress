"""Shared models code used by the LASANA trainers."""

from __future__ import annotations

from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple
import math
import torch
import torch.nn as nn

from lasana_osat.core import TrainableX3DXS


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
    """Scoring head shared by every formulation (Section 2.5).

    * Direct branch: target tokens -> attentive temporal pooling -> score.
    * Exemplar branch: target tokens cross-attend to each reference, a relative
      head predicts target-minus-reference, the reference score is added, and
      a learned gate weights the reference-anchored predictions.
    * ``prediction_mode`` selects ``absolute_only`` (Direct Regression),
      ``exemplar_only`` (Exemplar-Relative Regression) or ``fused`` (Mean
      Fusion: the arithmetic mean of the two branches).
    """

    PREDICTION_MODES = ("fused", "absolute_only", "exemplar_only")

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

        regression_hidden = int(config.get("regression_hidden_dim", 128))
        regression_dropout = float(config.get("regression_dropout", 0.20))
        self.relative_score_head = self._make_score_head(
            self.attention_dim, regression_hidden, regression_dropout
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

        # Direct (absolute) branch.
        self.use_absolute_branch = bool(config.get("use_absolute_branch", True))
        prediction_mode = str(config.get("prediction_mode", "fused")).lower()
        if prediction_mode not in self.PREDICTION_MODES:
            raise ValueError(
                "prediction_mode must be 'fused', 'absolute_only', or 'exemplar_only'."
            )
        if prediction_mode in {"fused", "absolute_only"} and not self.use_absolute_branch:
            raise ValueError("prediction_mode requires use_absolute_branch=True.")
        self.prediction_mode = prediction_mode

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
                self.attention_dim,
                int(config.get("absolute_hidden_dim", regression_hidden)),
                float(config.get("absolute_dropout", regression_dropout)),
            )
        else:
            self.absolute_pool = None
            self.absolute_score_head = None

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

    @staticmethod
    def _mean_pool(tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        weights = torch.full(
            (tokens.shape[0], tokens.shape[1]),
            1.0 / max(1, tokens.shape[1]),
            device=tokens.device,
            dtype=tokens.dtype,
        )
        return tokens.mean(dim=1), weights

    def _pool(self, relation_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.pooling_mode == "mean":
            return self._mean_pool(relation_tokens)
        return self.attentive_pool(relation_tokens)

    def _absolute_pool_tokens(
        self, target_tokens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.use_absolute_branch or self.absolute_pool is None:
            raise RuntimeError("Absolute branch is disabled.")
        if self.absolute_pooling_mode == "mean":
            return self._mean_pool(target_tokens)
        return self.absolute_pool(target_tokens)

    def forward(
        self,
        target_features: torch.Tensor,
        reference_features: Sequence[torch.Tensor],
        reference_scores_norm: torch.Tensor,
        return_details: bool = False,
    ):
        if len(reference_features) == 0:
            raise ValueError("The reference feature bank is empty.")
        if reference_scores_norm.numel() != len(reference_features):
            raise ValueError(
                "reference_scores_norm and reference_features have different lengths."
            )

        target_tokens = self.encode(target_features)

        # Direct branch: score from the target video alone.
        absolute_prediction: Optional[torch.Tensor] = None
        absolute_pooled: Optional[torch.Tensor] = None
        absolute_pool_weights: Optional[torch.Tensor] = None
        if self.use_absolute_branch:
            absolute_pooled, absolute_pool_weights = self._absolute_pool_tokens(
                target_tokens
            )
            absolute_prediction = self.absolute_score_head(absolute_pooled).reshape(1)

        # Exemplar branch: target queries attend to each reference.
        per_reference_predictions: List[torch.Tensor] = []
        pooled_relations: List[torch.Tensor] = []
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
            delta = self.relative_score_head(pooled).reshape(-1)
            prediction = delta + reference_scores_norm[index].reshape(1)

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

        if self.prediction_mode == "exemplar_only":
            final_prediction = exemplar_prediction
            fusion_weight_absolute = torch.zeros_like(final_prediction)
        elif self.prediction_mode == "absolute_only":
            if absolute_prediction is None:
                raise RuntimeError("absolute_only requested but absolute branch is disabled.")
            final_prediction = absolute_prediction.reshape(1)
            fusion_weight_absolute = torch.ones_like(final_prediction)
        else:
            if absolute_prediction is None:
                raise RuntimeError("fused prediction requested but absolute branch is disabled.")
            fusion_weight_absolute = torch.full_like(exemplar_prediction, 0.5)
            final_prediction = (
                fusion_weight_absolute * absolute_prediction.reshape(1)
                + (1.0 - fusion_weight_absolute) * exemplar_prediction.reshape(1)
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
        }


def _total_regression_loss(
    details: dict,
    target: torch.Tensor,
    loss_fn: nn.Module,
    config: dict,
) -> torch.Tensor:
    """Huber score loss plus, for Mean Fusion, the consistency penalty."""
    absolute_weight = float(config.get("absolute_aux_loss_weight", 0.0))
    exemplar_weight = float(config.get("exemplar_aux_loss_weight", 0.0))
    consistency_weight = float(config.get("consistency_loss_weight", 0.05))
    absolute_prediction = details.get("absolute_prediction")
    exemplar_prediction = details.get("exemplar_prediction")

    total = details["prediction"].sum() * 0.0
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
    return total + 1.0 * regression_total


class X3DXSStage4MultiRefRegressor(nn.Module):
    """X3D-XS backbone (classifier, head activation and head dropout removed)
    with the shared cross-attention scoring head. Used by every experiment."""

    def __init__(self, config: dict):
        super().__init__()
        self.backbone = TrainableX3DXS(
            pretrained=bool(config.get("x3d_pretrained", True)),
            hub_repo=str(
                config.get("x3d_hub_repo", "facebookresearch/pytorchvideo")
            ),
            force_reload=bool(config.get("x3d_force_reload", False)),
        )
        self.finetune_summary = self.backbone.configure_stage4_finetuning()
        self.head = MultiReferenceCrossAttentionHead(
            input_dim=self.backbone.feature_dim,
            config=config,
        )
