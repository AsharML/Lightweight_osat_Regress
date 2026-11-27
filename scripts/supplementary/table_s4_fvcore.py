"""
Supplementary Table S4: operation counts of released skill-assessment models,
each built from its own repository code and counted with fvcore.

Counting rules (no double counting)
-----------------------------------
1. fvcore counts ONE multiply-accumulate (MAC) as ONE operation. Nothing in
   this script multiplies by 2, and no other counter is mixed in. This is the
   convention of the X3D model card and Table S3.
2. fvcore cannot count some operators. They are reported per model
   ("fvcore_unsupported") and, where they carry real arithmetic, added once
   analytically, never both ways:
     * aten::scaled_dot_product_attention -> counting rule registered below
       (Q.K^T + A.V), so fvcore itself counts it;
     * aten::_convolution_mode (Conv1d with padding='same', Contra-Sformer's
       TCN) -> fvcore's own convolution rule, registered for this operator;
     * aten::lstm -> fvcore skips it; LSTM MACs are added from forward hooks.
   Element-wise operators (activations, softmax, additions) are not counted by
   fvcore for any model, so the rule is the same for every row.
3. Every distinct piece of work is counted once and then multiplied by how
   often a 180-s recording needs it:
     * target encoding  = backbone operations on the recording's own clips;
     * recurring head   = everything after the backbone that runs per recording;
     * reference / exemplar encoding = backbone work on reference videos,
       reported in its own column because it can be cached;
     * "as released" = what the repository's inference code actually executes
       per recording (for CoRe and R-MSA it re-encodes the target with every
       exemplar). It is a separate column and is never added to the others.
   Per-clip backbone counts are measured once with fvcore and multiplied by the
   clip count (fvcore counts are linear in batch size; a two-clip check is run).
4. Weights are irrelevant to operation counts, so models are built with random
   weights; no checkpoint is downloaded (except your own run's config).

Smallest released variant per model
-----------------------------------
LASANA: X3D-M (only variant). CoRe and R-MSA: I3D (only backbone). ViSA:
R(2+1)D-18 truncated after layer 3 (the README configuration). Contra-Sformer:
ResNet-18 (only extractor). SurgMotion: ViT-L (smaller of ViT-L / ViT-G).

Usage
-----
    python scripts/supplementary/table_s4_fvcore.py --checkpoint <run>/best_model.pth
    python scripts/supplementary/table_s4_fvcore.py --smoke   # tiny SurgMotion input, quick pipeline test

Without --checkpoint the present-study row is skipped. Repositories are
cloned into --repos-dir (default: ./external_repos, outside version control).

Requirements: torch, torchvision, fvcore, pytorchvideo (pip install --no-deps
pytorchvideo==0.1.5), vit-pytorch, einops, timm, pyyaml, pandas, openpyxl, git.
The present-study row needs this package and internet access once for
torch.hub to fetch the X3D code (no weights).
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import math
import subprocess
import sys
import types
from collections import Counter
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import torch
import torch.nn as nn
from fvcore.nn import FlopCountAnalysis
from fvcore.nn.jit_handles import get_shape

torch.set_grad_enabled(False)

# -----------------------------------------------------------------------------
# Settings
# -----------------------------------------------------------------------------

REPOS_DIR = Path("external_repos")  # set by --repos-dir
OUTPUT_PATH = Path("Table_S4_fvcore.xlsx")
RECORDING_SECONDS = 180.0

# The present study's trained run (set by --checkpoint): its config defines the
# exact model. Optional: reference_bank_cpu.pt written by the CPU benchmark
# (real reference clip counts); otherwise references are assumed 180 s long.
PRESENT_CHECKPOINT: Optional[Path] = None
PRESENT_REFERENCE_BANK: Optional[Path] = None

# Assumptions for settings the repositories do not fix for a 180-s recording.
CONTRA_SFORMER_FPS = (30.0, 5.0)   # features precomputed in the repo; JIGSAWS is 30 fps
CONTRA_SFORMER_RESOLUTION = 224    # ResNet-18 input size (features precomputed)
RMSA_BENCHMARK = "JIG"             # "JIG" (num_frames 140, 10 exemplars) or "Hei" (num_frames 70, 5 exemplars)
VISA_DATASET = "JIGSAWS"           # "JIGSAWS" (32 time steps) or "HeiChole" (64 time steps)
SURGMOTION_FPS = 1.0               # repo frame-extraction default (data_process/*_prepare.py)

REPOS = {
    "lasana": ("https://github.com/IsabelFunke/lasana.git", "268af55808cfbbf1b9170ef2ab78f7183ba1b771"),
    "CoRe": ("https://github.com/yuxumin/CoRe.git", "f7881a9ff6d8be3cd6549fd58f1456d671537e76"),
    "R-MSA": ("https://github.com/DeDe5333/R-MSA.git", "7fa2505858dc8e1d5a4a7fe6f91b5da37fd5e4a3"),
    "Contra-Sformer": ("https://github.com/anastadimi/Contra-Sformer.git", "9752ae8c3337efde5c119463ddd195a06c2ab8bf"),
    "ViSA": (
        "https://github.com/shinkyo0513/Surgical-Skill-Assessment-via-Video-Semantic-Aggregation.git",
        "32ceee5d906def9cb34dd358c13e3f63ad8ede02",
    ),
    "SurgMotion": ("https://github.com/CAIR-HKISI/SurgMotion.git", "7f9ad68a2456ae94d6f53ee73bf95ea3b39926bf"),
}

G = 1e9


# -----------------------------------------------------------------------------
# Repositories
# -----------------------------------------------------------------------------


def ensure_repo(name: str) -> Path:
    url, commit = REPOS[name]
    path = REPOS_DIR / name
    if not path.exists():
        REPOS_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", url, str(path)], check=True)
    head = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    if head != commit:
        try:
            subprocess.run(["git", "-C", str(path), "fetch", "--quiet", "origin", commit], check=False)
            subprocess.run(["git", "-C", str(path), "checkout", "--quiet", commit], check=True)
        except Exception:
            print(f"[REPO WARNING] {name}: could not check out {commit}; using {head}.")
    return path


@contextlib.contextmanager
def on_path(*paths: Path):
    """Put repo folders first on sys.path and forget their modules afterwards,
    so same-named modules (models, utils, tools) of different repos never mix."""
    before = set(sys.modules)
    for p in reversed(paths):
        sys.path.insert(0, str(p))
    try:
        yield
    finally:
        for p in paths:
            with contextlib.suppress(ValueError):
                sys.path.remove(str(p))
        for name in set(sys.modules) - before:
            if name.split(".")[0] in {"models", "utils", "tools", "model_def", "src", "evals", "lasana", "slowfast"}:
                sys.modules.pop(name, None)


# -----------------------------------------------------------------------------
# Counting
# -----------------------------------------------------------------------------


def _sdpa_handle(inputs, outputs) -> Counter:
    """aten::scaled_dot_product_attention: Q.K^T and A.V, one MAC = one op."""
    q, k, v = (get_shape(inputs[i]) for i in range(3))
    batch = math.prod(q[:-2])
    lq, e = q[-2], q[-1]
    lk, ev = k[-2], v[-1]
    return Counter({"scaled_dot_product_attention": batch * lq * lk * (e + ev)})


def _convolution_mode_handle(inputs, outputs) -> Counter:
    """aten::_convolution_mode (convolutions with padding='same'/'valid'),
    counted exactly like fvcore's own aten::_convolution rule."""
    from fvcore.nn.jit_handles import conv_flop_count

    x_shape = get_shape(inputs[0])
    w_shape = get_shape(inputs[1])
    out_shape = get_shape(outputs[0])
    return Counter({"conv": conv_flop_count(x_shape, w_shape, out_shape, transposed=False)})


def _lstm_macs(module: nn.LSTM, inputs) -> int:
    x = inputs[0]
    if hasattr(x, "data") and isinstance(x, nn.utils.rnn.PackedSequence):
        steps_times_batch = int(x.data.shape[0])
    else:
        if x.dim() == 2:
            steps_times_batch = int(x.shape[0])
        else:
            steps_times_batch = int(x.shape[0] * x.shape[1])
    directions = 2 if module.bidirectional else 1
    hidden = module.hidden_size
    total = 0
    for layer in range(module.num_layers):
        in_size = module.input_size if layer == 0 else hidden * directions
        total += directions * steps_times_batch * 4 * hidden * (in_size + hidden)
    return total


@dataclass
class Count:
    total: float
    by_operator: Dict[str, float]
    by_module: Dict[str, float]
    unsupported: Dict[str, int]
    analytic_added: Dict[str, float]


def fvcore_count(module: nn.Module, inputs: Tuple, by_module_depth: int = 1) -> Count:
    """fvcore count of one forward pass, plus LSTM MACs that fvcore skips."""
    module.eval()
    analysis = FlopCountAnalysis(module, inputs)
    analysis.set_op_handle("aten::scaled_dot_product_attention", _sdpa_handle)
    analysis.set_op_handle("aten::_convolution_mode", _convolution_mode_handle)
    analysis.unsupported_ops_warnings(False)
    analysis.uncalled_modules_warnings(False)
    total = float(analysis.total())
    by_operator = {k: float(v) for k, v in analysis.by_operator().items()}
    by_module = {
        k: float(v) for k, v in analysis.by_module().items()
        if k and k.count(".") < by_module_depth
    }
    unsupported = dict(analysis.unsupported_ops())

    added: Dict[str, float] = {}
    if any("lstm" in op for op in unsupported):
        lstm_total = 0
        handles = []

        def hook(mod, inp, out):
            nonlocal lstm_total
            lstm_total += _lstm_macs(mod, inp)

        for sub in module.modules():
            if isinstance(sub, nn.LSTM):
                handles.append(sub.register_forward_hook(hook))
        module(*inputs)
        for h in handles:
            h.remove()
        added["lstm (analytic, hooks)"] = float(lstm_total)
        total += lstm_total
    return Count(total, by_operator, by_module, unsupported, added)


def used_parameters(module: nn.Module, run: Callable[[], object]) -> int:
    """Parameters of the modules that actually run during `run()` (unused
    layers such as a removed classifier are not counted)."""
    called = set()
    handles = [m.register_forward_pre_hook(lambda mod, inp: called.add(id(mod))) for m in module.modules()]
    run()
    for h in handles:
        h.remove()
    seen = set()
    total = 0
    for m in module.modules():
        if id(m) in called:
            for p in m.parameters(recurse=False):
                if id(p) not in seen:
                    seen.add(id(p))
                    total += p.numel()
    return total


def linearity_ok(module: nn.Module, one: Tuple, two: Tuple) -> bool:
    a = fvcore_count(module, one).total
    b = fvcore_count(module, two).total
    return abs(b - 2 * a) <= 1e-6 * max(1.0, b)


class _ZeroBackbone(nn.Module):
    """Stand-in that returns zero features without arithmetic, so a full
    forward pass counts only the modules after the backbone."""

    def __init__(self, feature_dim: int):
        super().__init__()
        self.feature_dim = feature_dim

    def forward(self, x):
        return x.new_zeros((x.shape[0], self.feature_dim))


# -----------------------------------------------------------------------------
# Result row
# -----------------------------------------------------------------------------


@dataclass
class Row:
    model: str
    variant: str
    repository: str
    commit: str
    inference_input: str
    clips_per_180s: str
    parameters_at_inference_M: float
    backbone_gflops_per_unit: float
    target_encoding_gflops: float
    recurring_head_gflops: float
    recurring_total_gflops: float
    reference_encoding_gflops: float
    as_released_gflops: float
    fvcore_unsupported: str
    analytic_additions: str
    assumptions: str
    details: Dict[str, object] = field(default_factory=dict)


def _fmt_unsupported(*counts: Count) -> str:
    merged: Counter = Counter()
    for c in counts:
        merged.update(c.unsupported)
    return ", ".join(f"{k}×{v}" for k, v in sorted(merged.items())) or "none"


def _fmt_added(*counts: Count) -> str:
    merged: Counter = Counter()
    for c in counts:
        merged.update(c.analytic_added)
    return ", ".join(f"{k}: {v / G:.4f} G" for k, v in merged.items()) or "none"


# -----------------------------------------------------------------------------
# Present study (your checkpoint)
# -----------------------------------------------------------------------------


def present_study() -> Row:
    from lasana_osat.models import X3DXSStage4MultiRefRegressor

    checkpoint = torch.load(PRESENT_CHECKPOINT, map_location="cpu", weights_only=False)
    config = dict(checkpoint["config"])
    config["x3d_pretrained"] = False  # weights do not change operation counts
    model = X3DXSStage4MultiRefRegressor(config).eval()

    grid_fps = float(config.get("frame_grid_fps", 2.5))
    crop = int(config.get("crop_size", 182))
    frames_per_clip = 4
    ratio = float(config.get("eval_sample_ratio", 1.0) or 1.0)
    grid_frames = len(torch.arange(0.0, RECORDING_SECONDS, 1.0 / grid_fps))
    clips = int(math.ceil(ratio * grid_frames / frames_per_clip))

    one = torch.zeros(1, 3, frames_per_clip, crop, crop)
    two = torch.zeros(2, 3, frames_per_clip, crop, crop)
    backbone = fvcore_count(model.backbone, (one,))
    linear = linearity_ok(model.backbone, (one,), (two,))
    feature_dim = int(model.backbone(one).shape[-1])

    if PRESENT_REFERENCE_BANK and Path(PRESENT_REFERENCE_BANK).exists():
        bank = torch.load(PRESENT_REFERENCE_BANK, map_location="cpu", weights_only=False)
        ref_clips = [int(c) for c in bank["clip_counts"]]
        ref_note = "reference clip counts from the saved reference bank"
    else:
        n_refs = len(checkpoint.get("reference_ids") or [0, 0, 0])
        ref_clips = [clips] * n_refs
        ref_note = "references assumed 180 s long (set PRESENT_REFERENCE_BANK for real lengths)"

    head = model.head

    class HeadCall(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = head

        def forward(self, target, scores, *refs):
            return self.head(target, list(refs), scores, return_details=False)

    n_refs = len(ref_clips)
    inputs = (
        torch.zeros(clips, feature_dim),
        torch.zeros(n_refs),
        *[torch.zeros(c, feature_dim) for c in ref_clips],
    )
    head_count = fvcore_count(HeadCall(), inputs)
    params = used_parameters(model, lambda: (model.backbone(one), HeadCall()(*inputs)))

    target = clips * backbone.total
    refs = sum(ref_clips) * backbone.total
    return Row(
        model="Present study (Mean Fusion + Consistency)",
        variant="X3D-XS, Stage 4 fine-tuned; both heads",
        repository="this study",
        commit=str(config.get("code_version", "checkpoint config")),
        inference_input=f"{frames_per_clip} frames at {grid_fps:g} Hz, {crop}×{crop}",
        clips_per_180s=f"{clips} (⌈{ratio:g}×{grid_frames}/4⌉)",
        parameters_at_inference_M=params / 1e6,
        backbone_gflops_per_unit=backbone.total / G,
        target_encoding_gflops=target / G,
        recurring_head_gflops=head_count.total / G,
        recurring_total_gflops=(target + head_count.total) / G,
        reference_encoding_gflops=refs / G,
        as_released_gflops=(target + head_count.total) / G,
        fvcore_unsupported=_fmt_unsupported(backbone, head_count),
        analytic_additions=_fmt_added(backbone, head_count),
        assumptions=f"Reference features cached (computed once per model); {ref_note}.",
        details={"linearity_check": linear, "reference_clips": ref_clips, "backbone_by_operator": backbone.by_operator},
    )


# -----------------------------------------------------------------------------
# LASANA baseline (X3D-M through SlowFast's PTVX3D, replicated exactly)
# -----------------------------------------------------------------------------


def _install_slowfast_stub():
    """LASANA's backbone.py imports SlowFast. Only PTVX3D and a checkpoint
    loader are used; PTVX3D is rebuilt here with the arguments copied from
    SlowFast's slowfast/models/ptv_model_builder.py (create_x3d call)."""
    from pytorchvideo.models.x3d import Swish, create_x3d, create_x3d_bottleneck_block

    class PTVX3D(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.model = create_x3d(
                input_channel=cfg.DATA.INPUT_CHANNEL_NUM[0],
                input_clip_length=cfg.DATA.NUM_FRAMES,
                input_crop_size=cfg.DATA.TRAIN_CROP_SIZE,
                model_num_class=400,
                dropout_rate=cfg.MODEL.DROPOUT_RATE,
                width_factor=cfg.X3D.WIDTH_FACTOR,
                depth_factor=cfg.X3D.DEPTH_FACTOR,
                norm=nn.BatchNorm3d,
                norm_eps=1e-5,
                norm_momentum=0.1,
                activation=partial(nn.ReLU, inplace=True),
                stem_dim_in=cfg.X3D.DIM_C1,
                stem_conv_kernel_size=(5, 3, 3),          # _TEMPORAL_KERNEL_BASIS["x3d"]
                stem_conv_stride=(1, 2, 2),
                stage_conv_kernel_size=((3, 3, 3),) * 4,
                stage_spatial_stride=(2, 2, 2, 2),
                stage_temporal_stride=(1, 1, 1, 1),
                bottleneck=create_x3d_bottleneck_block,
                bottleneck_factor=cfg.X3D.BOTTLENECK_FACTOR,
                se_ratio=0.0625,
                inner_act=Swish,
                head_dim_out=cfg.X3D.DIM_C5,
                head_pool_act=partial(nn.ReLU, inplace=True),
                head_bn_lin5_on=False,                    # SlowFast default X3D.BN_LIN5
                head_activation=None,
                head_output_with_global_average=False,
            )
            self.post_act = nn.Identity()

    slowfast = types.ModuleType("slowfast")
    slowfast.utils = types.ModuleType("slowfast.utils")
    slowfast.utils.checkpoint = types.ModuleType("slowfast.utils.checkpoint")
    slowfast.utils.checkpoint.load_checkpoint = lambda *a, **k: None
    slowfast.models = types.ModuleType("slowfast.models")
    slowfast.models.ptv_model_builder = types.ModuleType("slowfast.models.ptv_model_builder")
    slowfast.models.ptv_model_builder.PTVX3D = PTVX3D
    for name, mod in {
        "slowfast": slowfast,
        "slowfast.utils": slowfast.utils,
        "slowfast.utils.checkpoint": slowfast.utils.checkpoint,
        "slowfast.models": slowfast.models,
        "slowfast.models.ptv_model_builder": slowfast.models.ptv_model_builder,
    }.items():
        sys.modules[name] = mod


def _class_constants(path: Path, class_name: str) -> Dict[str, object]:
    """Literal class attributes read from source without importing the module."""
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            values = {}
            for item in node.body:
                if isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name):
                    with contextlib.suppress(ValueError):
                        values[item.targets[0].id] = ast.literal_eval(item.value)
            return values
    raise KeyError(f"{class_name} not found in {path}")


def lasana(task: str = "PegTransfer") -> Row:
    repo = ensure_repo("lasana")
    _install_slowfast_stub()
    with on_path(repo.parent):
        package = repo.name
        config_module = importlib.import_module(f"{package}.config")
        model_module = importlib.import_module(f"{package}.model")
        cfg = config_module.get_cfg() if hasattr(config_module, "get_cfg") else config_module._C.clone()
        cfg.merge_from_file(str(repo / "configs" / "X3D_M_grs.yaml"))
        model = model_module.MyModel(cfg, pre_init_backbone=False).eval()
    # utils.py imports SlowFast and torchmetrics, so its MyData constants are read from source.
    my_data = _class_constants(repo / "utils.py", "MyData")
    fps = int(my_data["fps"])
    max_duration = int(my_data["max_duration"][task])

    crop = int(cfg.DATA.TRAIN_CROP_SIZE)
    frames = int(cfg.DATA.NUM_FRAMES)
    step = int(cfg.DATA.SAMPLING_RATE)
    ratio = float(cfg.TEST.SAMPLE_RATIO)
    # data.py: _adjust_frames_per_video and _get_custom_num_segments
    source_frames = int(RECORDING_SECONDS * fps)
    if source_frames > max_duration * fps:
        source_frames //= 2
    frame_count = int(round(source_frames / step))
    clips = max(1, int(math.ceil(ratio * frame_count / frames)))

    one = torch.zeros(1, 3, frames, crop, crop)
    two = torch.zeros(2, 3, frames, crop, crop)
    backbone = fvcore_count(model.backbone, (one,))
    linear = linearity_ok(model.backbone, (one,), (two,))
    feature_dim = int(model.backbone.get_num_features())
    head = fvcore_count(model.head, (torch.zeros(clips, feature_dim),))
    params = used_parameters(model, lambda: model.head(model.backbone(one)))

    target = clips * backbone.total
    return Row(
        model="LASANA video-only baseline",
        variant="X3D-M, 432→2,048 conv removed (backbone.py); MLP head",
        repository=REPOS["lasana"][0],
        commit=REPOS["lasana"][1],
        inference_input=f"{frames} frames every {step}th frame ({fps / step:g} fps), {crop}×{crop}",
        clips_per_180s=f"{clips} (⌈{ratio:g}×{frame_count}/{frames}⌉, TEST.SAMPLE_RATIO)",
        parameters_at_inference_M=params / 1e6,
        backbone_gflops_per_unit=backbone.total / G,
        target_encoding_gflops=target / G,
        recurring_head_gflops=head.total / G,
        recurring_total_gflops=(target + head.total) / G,
        reference_encoding_gflops=0.0,
        as_released_gflops=(target + head.total) / G,
        fvcore_unsupported=_fmt_unsupported(backbone, head),
        analytic_additions=_fmt_added(backbone, head),
        assumptions=(
            f"PTVX3D rebuilt with SlowFast's create_x3d arguments (SlowFast not installed); "
            f"{task} max duration {max_duration} s (no half-rate sampling at 180 s)."
        ),
        details={"linearity_check": linear},
    )


# -----------------------------------------------------------------------------
# CoRe (I3D + regression tree; exemplar pairs)
# -----------------------------------------------------------------------------


def _clip_starts_core() -> List[int]:
    return [0, 10, 20, 30, 40, 50, 60, 70, 80, 86]  # models/Backbone.py, fixed


def core() -> Row:
    repo = ensure_repo("CoRe")
    with on_path(repo):
        backbone_module = importlib.import_module("models.Backbone")
        tree_module = importlib.import_module("models.RegressTree")
        import yaml

        cfg = yaml.safe_load((repo / "configs" / "MTL_CoRe.yaml").read_text())
        base = backbone_module.I3D_backbone(I3D_class=400).eval()
        regressor = tree_module.RegressTree(
            in_channel=2 * base.get_feature_dim() + 1, hidden_channel=256, depth=int(cfg["RT_depth"])
        ).eval()

    voters = int(cfg["voter_number"])
    starts = _clip_starts_core()
    clips = len(starts)
    crop = 224
    one = torch.zeros(1, 3, 16, crop, crop)
    two = torch.zeros(2, 3, 16, crop, crop)
    i3d = fvcore_count(base.backbone, (one,))
    linear = linearity_ok(base.backbone, (one,), (two,))
    tree = fvcore_count(regressor, (torch.zeros(1, 2 * base.get_feature_dim() + 1),))

    # Everything in the pair forward besides I3D is slicing, mean and concat
    # (no counted ops), so pair = 2 videos × 10 clips of I3D + one tree.
    target = clips * i3d.total
    exemplars = voters * clips * i3d.total
    head = voters * tree.total
    as_released = voters * (2 * clips * i3d.total + tree.total)
    params = used_parameters(base.backbone, lambda: base.backbone(one)) + sum(p.numel() for p in regressor.parameters())
    return Row(
        model="CoRe",
        variant="I3D (only backbone); regression tree depth 5",
        repository=REPOS["CoRe"][0],
        commit=REPOS["CoRe"][1],
        inference_input=f"fixed {clips} clips × 16 frames at {crop}×{crop} from a {cfg['frame_length']}-frame video",
        clips_per_180s=f"{clips} (fixed; independent of duration)",
        parameters_at_inference_M=params / 1e6,
        backbone_gflops_per_unit=i3d.total / G,
        target_encoding_gflops=target / G,
        recurring_head_gflops=head / G,
        recurring_total_gflops=(target + head) / G,
        reference_encoding_gflops=exemplars / G,
        as_released_gflops=as_released / G,
        fvcore_unsupported=_fmt_unsupported(i3d, tree),
        analytic_additions=_fmt_added(i3d, tree),
        assumptions=(
            f"{voters} exemplars (voter_number, MTL config); the released test loop re-encodes the target "
            "with every exemplar (as-released column)."
        ),
        details={"linearity_check": linear},
    )


# -----------------------------------------------------------------------------
# R-MSA (I3D + co-attention, rhythm encoding, transformer decoder, trees)
# -----------------------------------------------------------------------------


def rmsa() -> Row:
    repo = ensure_repo("R-MSA")
    with on_path(repo):
        import yaml

        backbone_module = importlib.import_module("models.Backbone")
        tree_module = importlib.import_module("models.RegressTree")
        cfg = yaml.safe_load((repo / "configs" / f"{RMSA_BENCHMARK}.yaml").read_text())
        args = types.SimpleNamespace(benchmark=RMSA_BENCHMARK)
        base = backbone_module.I3D_backbone(args, I3D_class=400, r_max=10).eval()
        regressor = tree_module.RegressTree(
            in_channel=2 * base.get_feature_dim() + 1, hidden_channel=256, depth=int(cfg["RT_depth"])
        ).eval()

    T = int(cfg["num_frames"])
    voters = int(cfg["voter_number"])
    crop = 224
    one = torch.zeros(1, 3, 16, crop, crop)
    two = torch.zeros(2, 3, 16, crop, crop)
    i3d = fvcore_count(base.backbone, (one,))
    linear = linearity_ok(base.backbone, (one,), (two,))

    # Clip count exactly as models/Backbone.py computes it.
    if RMSA_BENCHMARK in ("JIG", "Seven", "MTL"):
        starts = [0, 10, 20, 30, 40, 50, 60, 70, 80, 86] if T >= 86 + 16 else None
        if starts is None:
            max_start = max(0, T - 16)
            step = max(1, max_start // 9)
            starts = list(range(0, max_start + 1, step))[:10]
    else:
        step = max(8, (T - 16) // 40)
        starts = list(range(0, T - 16 + 1, step))[:40]
    clips = len(starts)

    # Head: the repository's own pair forward with a zero-cost backbone stand-in.
    i3d_real = base.backbone
    base.backbone = _ZeroBackbone(1024)

    class Pair(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            self.regressor = regressor

        def forward(self, target, exemplar, label, g1, g2):
            combined, _, _ = self.base(target, exemplar, False, label=[label], theta=float(cfg["score_range"]),
                                       duration_1=g1, duration_2=g2)
            return self.regressor(combined, False)

    video = torch.zeros(1, 3, T, crop, crop)
    pair_inputs = (video, video.clone(), torch.zeros(1, 1), torch.ones(1, dtype=torch.long), torch.ones(1, dtype=torch.long))
    head_pair = fvcore_count(Pair(), pair_inputs)
    params_head = used_parameters(Pair(), lambda: Pair()(*pair_inputs))
    base.backbone = i3d_real
    params = params_head + used_parameters(i3d_real, lambda: i3d_real(one))

    target = clips * i3d.total
    exemplars = voters * clips * i3d.total
    head = voters * head_pair.total
    as_released = voters * (2 * clips * i3d.total + head_pair.total)
    return Row(
        model="R-MSA",
        variant="I3D (only backbone); co-attention, rhythm encoding, 5-layer decoder, trees",
        repository=REPOS["R-MSA"][0],
        commit=REPOS["R-MSA"][1],
        inference_input=f"{clips} clips × 16 frames at {crop}×{crop} from {T} sampled frames ({RMSA_BENCHMARK} config)",
        clips_per_180s=f"{clips} (fixed by num_frames={T}; independent of duration)",
        parameters_at_inference_M=params / 1e6,
        backbone_gflops_per_unit=i3d.total / G,
        target_encoding_gflops=target / G,
        recurring_head_gflops=head / G,
        recurring_total_gflops=(target + head) / G,
        reference_encoding_gflops=exemplars / G,
        as_released_gflops=as_released / G,
        fvcore_unsupported=_fmt_unsupported(i3d, head_pair),
        analytic_additions=_fmt_added(i3d, head_pair),
        assumptions=(
            f"{voters} exemplars ({RMSA_BENCHMARK}.yaml voter_number); the released test loop re-encodes the "
            "target with every exemplar (as-released column)."
        ),
        details={"linearity_check": linear, "head_by_module": head_pair.by_module},
    )


# -----------------------------------------------------------------------------
# Contra-Sformer (ResNet-18 per frame + TCN + attention, one reference)
# -----------------------------------------------------------------------------


def contra_sformer(fps: float) -> Row:
    repo = ensure_repo("Contra-Sformer")
    import torchvision

    with on_path(repo):
        models_module = importlib.import_module("models")
        head_model = models_module.ContraSformer(spatial_ftrs_embed=512, embed_dim=16, temp_window=25, dropout=0).eval()

    resnet = torchvision.models.resnet18(weights=None)
    resnet.fc = nn.Identity()
    resnet.eval()
    res = CONTRA_SFORMER_RESOLUTION
    one = torch.zeros(1, 3, res, res)
    two = torch.zeros(2, 3, res, res)
    frame = fvcore_count(resnet, (one,))
    linear = linearity_ok(resnet, (one,), (two,))

    L = int(round(RECORDING_SECONDS * fps))
    x = torch.zeros(1, 512, L)
    x_ref = torch.zeros(1, 512, L)
    s_ref = torch.zeros(1, 1)
    full = fvcore_count(head_model, (x, x_ref, s_ref))
    reference_tcn = fvcore_count(head_model.SingleStageTCN, (x_ref,))
    recurring_head = full.total - reference_tcn.total
    params = used_parameters(resnet, lambda: resnet(one)) + used_parameters(head_model, lambda: head_model(x, x_ref, s_ref))

    target = L * frame.total
    return Row(
        model=f"Contra-Sformer ({fps:g} fps)",
        variant="ResNet-18 per frame (only extractor); TCN + multi-head attention",
        repository=REPOS["Contra-Sformer"][0],
        commit=REPOS["Contra-Sformer"][1],
        inference_input=f"1 frame at {res}×{res} per time step; {fps:g} fps",
        clips_per_180s=f"{L} frames",
        parameters_at_inference_M=params / 1e6,
        backbone_gflops_per_unit=frame.total / G,
        target_encoding_gflops=target / G,
        recurring_head_gflops=recurring_head / G,
        recurring_total_gflops=(target + recurring_head) / G,
        reference_encoding_gflops=(L * frame.total + reference_tcn.total) / G,
        as_released_gflops=(target + full.total) / G,
        fvcore_unsupported=_fmt_unsupported(frame, full),
        analytic_additions=_fmt_added(frame, full),
        assumptions=(
            "Repository ships precomputed ResNet-18 features: frame rate and input size are not fixed by the code; "
            "reference assumed as long as the target. As-released excludes ResNet-18 on the reference (features "
            "precomputed) but includes its TCN, which the forward pass recomputes."
        ),
        details={"linearity_check": linear},
    )


# -----------------------------------------------------------------------------
# ViSA (R(2+1)D-18 to layer 3 + part grouping + BiLSTM)
# -----------------------------------------------------------------------------


def visa() -> Row:
    repo = ensure_repo("ViSA")
    import torchvision

    original = torchvision.models.video.r2plus1d_18

    def no_weights(*args, **kwargs):
        kwargs.pop("pretrained", None)
        kwargs["weights"] = None
        return original(*args, **kwargs)

    torchvision.models.video.r2plus1d_18 = no_weights
    try:
        with on_path(repo):
            module = importlib.import_module("model_def.PartGroup_SkillNet3D")
            model = module.PartGroup_SkillNet3D(
                num_parts=3, extractor_type="r2p1d", context_type="bilstm", aggregate_type="avgpool",
                avgpool_parts=False, scene_node=True, attention=False, multi_lstms=False,
                prepro=False, no_pastpro=False, simple_pastpro=False,
                final_score_bias=18, final_score_weight=7,
            ).eval()
    finally:
        torchvision.models.video.r2plus1d_18 = original

    steps = 32 if VISA_DATASET == "JIGSAWS" else 64
    frames = steps * 4
    if VISA_DATASET == "JIGSAWS":
        # main_jigsaws_group.py: one sequence of steps×4 frames, B x L x 3 x H x W
        x = torch.zeros(1, frames, 3, 112, 112)
        extractor_input = x.transpose(1, 2).contiguous()
    else:
        # main_heichole_group.py: steps separate 4-frame clips, B x L x 3 x 4 x H x W
        x = torch.zeros(1, steps, 3, 4, 112, 112)
        extractor_input = torch.cat(x.unbind(dim=1), dim=0).contiguous()
    full = fvcore_count(model, (x,))
    extractor = fvcore_count(model.featmap_extractor, (extractor_input,))
    params = used_parameters(model, lambda: model(x))

    return Row(
        model="ViSA",
        variant="R(2+1)D-18 to layer 3 (README configuration); 3 parts + scene node; BiLSTM",
        repository=REPOS["ViSA"][0],
        commit=REPOS["ViSA"][1],
        inference_input=f"fixed {frames} frames ({steps} time steps × 4) at 112×112 ({VISA_DATASET} script)",
        clips_per_180s=f"1 video of {frames} frames (fixed; independent of duration)",
        parameters_at_inference_M=params / 1e6,
        backbone_gflops_per_unit=extractor.total / G,
        target_encoding_gflops=extractor.total / G,
        recurring_head_gflops=(full.total - extractor.total) / G,
        recurring_total_gflops=full.total / G,
        reference_encoding_gflops=0.0,
        as_released_gflops=full.total / G,
        fvcore_unsupported=_fmt_unsupported(full),
        analytic_additions=_fmt_added(full),
        assumptions="No reference videos. BiLSTM MACs added analytically (fvcore cannot count aten::lstm).",
        details={"by_module": full.by_module},
    )


# -----------------------------------------------------------------------------
# SurgMotion (ViT-L video encoder + attentive regressor probe)
# -----------------------------------------------------------------------------


def surgmotion(smoke: bool = False) -> Row:
    repo = ensure_repo("SurgMotion")
    import yaml

    cfg = yaml.safe_load(
        (repo / "configs" / "foundation_model_probing" / "surgmotion" / "Cholec80" / "surgmotion_vitl_64f_cholec80.yaml").read_text()
    )
    data = cfg["experiment"]["data"]
    enc = dict(cfg["model_kwargs"]["encoder"])
    probe = cfg["experiment"]["classifier"]
    frames = int(data["frames_per_clip"])
    resolution = int(data["resolution"])
    if smoke:
        frames, resolution = 8, 64

    with on_path(repo):
        vit = importlib.import_module("src.models.vision_transformer")
        pooler = importlib.import_module("src.models.attentive_pooler")
        name = enc.pop("model_name")
        enc.pop("checkpoint_key", None)
        enc.pop("img_temporal_dim_size", None)
        encoder = vit.__dict__[name](img_size=resolution, num_frames=frames, **enc).eval()
        head = pooler.AttentiveRegressor(
            embed_dim=encoder.embed_dim, num_heads=int(probe["num_heads"]), depth=int(probe["num_probe_blocks"]),
            use_activation_checkpointing=False,
        ).eval()

    clip = torch.zeros(1, 3, frames, resolution, resolution)
    enc_count = fvcore_count(encoder, (clip,))
    tokens_per_clip = (frames // int(enc["tubelet_size"])) * (resolution // int(enc["patch_size"])) ** 2
    clips = int(math.ceil(RECORDING_SECONDS * SURGMOTION_FPS / frames))
    tokens = torch.zeros(1, clips * tokens_per_clip, encoder.embed_dim)
    head_count = fvcore_count(head, (tokens,))
    params = used_parameters(encoder, lambda: encoder(clip)) + sum(p.numel() for p in head.parameters())

    target = clips * enc_count.total
    return Row(
        model="SurgMotion-L" + (" [SMOKE TEST: reduced input]" if smoke else ""),
        variant=f"{name} (smaller released variant; ViT-G is larger)",
        repository=REPOS["SurgMotion"][0],
        commit=REPOS["SurgMotion"][1],
        inference_input=f"{frames}-frame clips at {resolution}×{resolution}, {SURGMOTION_FPS:g} fps",
        clips_per_180s=f"{clips} (⌈{RECORDING_SECONDS:g} s × {SURGMOTION_FPS:g} fps / {frames}⌉)",
        parameters_at_inference_M=params / 1e6,
        backbone_gflops_per_unit=enc_count.total / G,
        target_encoding_gflops=target / G,
        recurring_head_gflops=head_count.total / G,
        recurring_total_gflops=(target + head_count.total) / G,
        reference_encoding_gflops=0.0,
        as_released_gflops=(target + head_count.total) / G,
        fvcore_unsupported=_fmt_unsupported(enc_count, head_count),
        analytic_additions=_fmt_added(enc_count, head_count),
        assumptions=(
            "No skill-assessment configuration in the repository: Cholec80 probing settings (64 frames, "
            "resolution, 4-block attentive probe) and the 1-fps frame-extraction default are used; the "
            "AttentiveRegressor probe runs once over all clip tokens."
        ),
        details={"tokens_per_clip": tokens_per_clip},
    )


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


TABLE_COLUMNS = {
    "model": "Model (released code)",
    "variant": "Smallest released variant",
    "inference_input": "Inference input",
    "clips_per_180s": "Units per 180-s recording",
    "parameters_at_inference_M": "Parameters used at inference (M)",
    "backbone_gflops_per_unit": "Backbone GFLOPs per unit",
    "target_encoding_gflops": "Target encoding, 180 s (GFLOPs)",
    "recurring_head_gflops": "Head, 180 s (GFLOPs)",
    "recurring_total_gflops": "Recurring total, 180 s (GFLOPs)",
    "reference_encoding_gflops": "Reference/exemplar encoding, cacheable (GFLOPs)",
    "as_released_gflops": "As executed by released inference code, 180 s (GFLOPs)",
}


def main(argv: Optional[Sequence[str]] = None) -> None:
    global PRESENT_CHECKPOINT, PRESENT_REFERENCE_BANK, REPOS_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="tiny SurgMotion input for a quick pipeline test")
    parser.add_argument("--skip", nargs="*", default=[], help="builders to skip, e.g. present surgmotion")
    parser.add_argument("--output", default=str(OUTPUT_PATH))
    parser.add_argument("--checkpoint", help="best_model.pth of the present study's run (row skipped if absent)")
    parser.add_argument("--reference-bank", help="optional reference_bank_cpu.pt from the CPU benchmark")
    parser.add_argument("--repos-dir", default=str(REPOS_DIR), help="where the compared repositories are cloned")
    args = parser.parse_args(argv)
    REPOS_DIR = Path(args.repos_dir).resolve()
    PRESENT_REFERENCE_BANK = Path(args.reference_bank) if args.reference_bank else None
    if args.checkpoint:
        PRESENT_CHECKPOINT = Path(args.checkpoint)
    elif "present" not in args.skip:
        print("[SKIP] present study: pass --checkpoint to include it.")
        args.skip.append("present")

    builders: List[Tuple[str, Callable[[], Row]]] = [
        ("present", present_study),
        ("lasana", lasana),
        ("contra", lambda: contra_sformer(CONTRA_SFORMER_FPS[0])),
        ("contra_low_fps", lambda: contra_sformer(CONTRA_SFORMER_FPS[1])),
        ("visa", visa),
        ("core", core),
        ("rmsa", rmsa),
        ("surgmotion", lambda: surgmotion(args.smoke)),
    ]
    rows: List[Row] = []
    for key, build in builders:
        if key in args.skip:
            continue
        print(f"\n=== {key} ===")
        try:
            row = build()
        except Exception as exc:  # keep going; report the failure in the table
            import traceback

            traceback.print_exc()
            print(f"[FAILED] {key}: {exc}")
            continue
        rows.append(row)
        print(
            f"{row.model}: {row.backbone_gflops_per_unit:.3f} G/unit | recurring {row.recurring_total_gflops:.1f} G "
            f"| refs {row.reference_encoding_gflops:.1f} G | as released {row.as_released_gflops:.1f} G | "
            f"params {row.parameters_at_inference_M:.2f} M | unsupported: {row.fvcore_unsupported}"
        )

    full = pd.DataFrame([{k: v for k, v in asdict(r).items() if k != "details"} for r in rows])
    table = full[list(TABLE_COLUMNS)].rename(columns=TABLE_COLUMNS)
    for column in table.columns:
        if table[column].dtype.kind == "f":
            table[column] = table[column].round(3)
    notes = full[["model", "repository", "commit", "fvcore_unsupported", "analytic_additions", "assumptions"]]
    details = pd.DataFrame([{"model": r.model, "details": json.dumps(r.details, default=str)} for r in rows])
    readme = pd.DataFrame(
        [
            ("Counting", "fvcore FlopCountAnalysis, one multiply-accumulate = one operation; no ×2 anywhere."),
            ("Analytic additions", "Only for operators fvcore reports as unsupported (LSTM); attention via a registered SDPA rule."),
            ("Recurring total", "Target encoding + head for one 180-s recording, with reference/exemplar features cached."),
            ("Reference/exemplar encoding", "One-off, cacheable work on reference videos; never added to the recurring total."),
            ("As executed", "What the released inference code computes per recording (CoRe/R-MSA re-encode the target per exemplar)."),
            ("Parameters", "Parameters of modules that actually run at inference (unused classifier layers excluded)."),
            ("Weights", "Random initialization: weights do not change operation counts."),
        ],
        columns=["item", "definition"],
    )
    output = Path(args.output)
    with pd.ExcelWriter(output) as writer:
        table.to_excel(writer, sheet_name="Table_S4", index=False)
        notes.to_excel(writer, sheet_name="notes", index=False)
        full.to_excel(writer, sheet_name="all_columns", index=False)
        details.to_excel(writer, sheet_name="details", index=False)
        readme.to_excel(writer, sheet_name="README", index=False)
    table.to_csv(output.with_suffix(".csv"), index=False)
    print(f"\nSaved: {output}\n")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
