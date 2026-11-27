"""
Supplementary Table S3: computational cost of Mean Fusion + Consistency at the
task-specific clip budgets K (manuscript Table 1), counted with fvcore instead
of the analytical estimate (model-card 0.91 GFLOPs per clip + Eq. S1).

It uses exactly the counting functions of table_s4_fvcore.py (same folder), so
Tables S3 and S4 share one tool and one convention:
  * fvcore, one multiply-accumulate = one operation (no factor of 2 anywhere);
  * the X3D-XS backbone is counted once per clip and multiplied by the clip
    count (a two-clip linearity check is reported);
  * the prediction head is counted with fvcore at the real input sizes;
  * reference encoding is reported separately as a one-off, cacheable cost and
    is never added to the online total.

Rows (one per task, each from that task's own trained checkpoint)
-----------------------------------------------------------------
Standardized, as in the current Table S3: the target and each of the three
references get K clips (L = 3K). Optionally, if the CPU benchmark saved
reference_bank_cpu.pt for a task, a second set of columns uses the real
reference clip counts.

Usage:
    python scripts/supplementary/table_s3_fvcore.py --results-root <folder with the trained runs>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import table_s4_fvcore as s4  # noqa: E402  (shared counting functions)
from lasana_osat.cpu_benchmark import _run_dir_candidates  # noqa: E402
from lasana_osat.models import X3DXSStage4MultiRefRegressor  # noqa: E402

torch.set_grad_enabled(False)

# -----------------------------------------------------------------------------
# Settings
# -----------------------------------------------------------------------------

RESULTS_DIR = Path(".")  # set by --results-root
SEED = 358  # set by --seed
# Optional reference bank written by the CPU benchmark (real reference lengths)
REFERENCE_BANK_SUBPATH = Path("cpu_inference_benchmark_v10") / "reference_bank_cpu.pt"

# Task order and clip budgets K from manuscript Table 1
TASKS: Dict[str, Dict[str, object]] = {
    "BalloonResection": {"label": "Balloon Resection", "K": 128},
    "PegTransfer": {"label": "Peg Transfer", "K": 86},
    "SutureAndKnot": {"label": "Suture & Knot", "K": 145},
    "CircleCutting": {"label": "Circle Cutting", "K": 116},
}
OUTPUT_PATH = Path("Table_S3_fvcore.xlsx")

G = 1e9


# -----------------------------------------------------------------------------
# Model and head wrapper
# -----------------------------------------------------------------------------


def load_model(checkpoint_path: Path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = dict(checkpoint["config"])
    config["x3d_pretrained"] = False  # weights do not change operation counts
    model = X3DXSStage4MultiRefRegressor(config).eval()
    return model, config, checkpoint


class HeadCall(nn.Module):
    """Positional-argument wrapper around model.head, as used for Table S4."""

    def __init__(self, head: nn.Module):
        super().__init__()
        self.head = head

    def forward(self, target, scores, *refs):
        return self.head(target, list(refs), scores, return_details=False)


def head_inputs(target_clips: int, reference_clips: Sequence[int], feature_dim: int):
    n = len(reference_clips)
    return (
        torch.zeros(target_clips, feature_dim),
        torch.zeros(n),
        *[torch.zeros(int(c), feature_dim) for c in reference_clips],
    )


# -----------------------------------------------------------------------------
# One task
# -----------------------------------------------------------------------------


def count_task(task: str, spec: Dict[str, object]) -> Dict[str, object]:
    run_dir = next(
        (RESULTS_DIR / name for name in _run_dir_candidates({"seed": SEED}, task) if (RESULTS_DIR / name).is_dir()),
        None,
    )
    if run_dir is None:
        raise FileNotFoundError(f"No {task} seed-{SEED} run folder in {RESULTS_DIR}")
    model, config, checkpoint = load_model(run_dir / "best_model.pth")
    K = int(spec["K"])
    crop = int(config.get("crop_size", 182))
    one = torch.zeros(1, 3, 4, crop, crop)
    two = torch.zeros(2, 3, 4, crop, crop)

    backbone = s4.fvcore_count(model.backbone, (one,))
    linear = s4.linearity_ok(model.backbone, (one,), (two,))
    feature_dim = int(model.backbone(one).shape[-1])
    n_refs = len(checkpoint.get("reference_ids") or [0, 0, 0])
    head_module = HeadCall(model.head)

    # Standardized: target and each reference get K clips (as in the current Table S3)
    standard_inputs = head_inputs(K, [K] * n_refs, feature_dim)
    head = s4.fvcore_count(head_module, standard_inputs)
    target = K * backbone.total
    online = target + head.total
    references = n_refs * K * backbone.total

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    used_params = s4.used_parameters(model, lambda: (model.backbone(one), head_module(*standard_inputs)))

    row = {
        "Task": spec["label"],
        "Clips, K": K,
        "Target X3D-XS (GFLOPs)": target / G,
        "Online prediction head (GFLOPs)": head.total / G,
        "Head share of online (%)": 100.0 * head.total / online,
        "Total online inference (GFLOPs)": online / G,
        "Offline three-reference cache (GFLOPs)": references / G,
    }

    # Optional: real reference lengths from the CPU benchmark's saved bank
    bank_path = run_dir / REFERENCE_BANK_SUBPATH
    actual = {}
    if bank_path.exists():
        bank = torch.load(bank_path, map_location="cpu", weights_only=False)
        ref_clips = [int(c) for c in bank["clip_counts"]]
        actual_head = s4.fvcore_count(head_module, head_inputs(K, ref_clips, feature_dim))
        actual = {
            "Reference clips (actual)": ", ".join(str(c) for c in ref_clips),
            "Online head, actual references (GFLOPs)": actual_head.total / G,
            "Total online, actual references (GFLOPs)": (target + actual_head.total) / G,
            "Offline cache, actual references (GFLOPs)": sum(ref_clips) * backbone.total / G,
        }
    row.update(actual)

    details = {
        "Task": spec["label"],
        "run_dir": str(run_dir),
        "backbone_gflops_per_clip": backbone.total / G,
        "linearity_check": linear,
        "parameters_total": total_params,
        "parameters_trainable": trainable_params,
        "parameters_used_at_inference": used_params,
        "head_by_operator": json.dumps({k: v / G for k, v in head.by_operator.items()}),
        "fvcore_unsupported": s4._fmt_unsupported(backbone, head),
        "analytic_additions": s4._fmt_added(backbone, head),
        "reference_bank_found": bank_path.exists(),
    }
    print(
        f"{spec['label']}: K={K} | backbone {backbone.total / G:.4f} G/clip | target {target / G:.2f} | "
        f"head {head.total / G:.4f} ({row['Head share of online (%)']:.3f}%) | refs {references / G:.2f} | "
        f"params total {total_params:,} trainable {trainable_params:,} used {used_params:,}"
    )
    return {"row": row, "details": details}


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> None:
    global RESULTS_DIR, SEED
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", required=True, help="folder containing the trained run folders")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", default=str(OUTPUT_PATH))
    parser.add_argument("--tasks", nargs="*", default=list(TASKS), help="subset of task keys")
    args = parser.parse_args(argv)
    RESULTS_DIR, SEED = Path(args.results_root), args.seed

    rows: List[dict] = []
    details: List[dict] = []
    for task in args.tasks:
        print(f"\n=== {task} ===")
        try:
            result = count_task(task, TASKS[task])
        except Exception as exc:
            import traceback

            traceback.print_exc()
            print(f"[FAILED] {task}: {exc}")
            continue
        rows.append(result["row"])
        details.append(result["details"])

    table = pd.DataFrame(rows)
    rounding = {
        "Target X3D-XS (GFLOPs)": 2,
        "Online prediction head (GFLOPs)": 3,
        "Head share of online (%)": 3,
        "Total online inference (GFLOPs)": 2,
        "Offline three-reference cache (GFLOPs)": 2,
        "Online head, actual references (GFLOPs)": 3,
        "Total online, actual references (GFLOPs)": 2,
        "Offline cache, actual references (GFLOPs)": 2,
    }
    table_rounded = table.round({k: v for k, v in rounding.items() if k in table.columns})
    readme = pd.DataFrame(
        [
            ("Tool", "fvcore FlopCountAnalysis; one multiply-accumulate = one operation; same functions as table_s4_fvcore.py."),
            ("Target X3D-XS", "K × fvcore count of one 4-frame 182×182 clip (two-clip linearity check in details)."),
            ("Online prediction head", "fvcore count of the full prediction head with K target clips and three references of K clips each."),
            ("Total online inference", "Target X3D-XS + online prediction head; reference features cached."),
            ("Offline three-reference cache", "One-time backbone encoding of the three references (3K clips); not part of online cost."),
            ("Actual-reference columns", "Present only when reference_bank_cpu.pt exists: real reference clip counts instead of K."),
            ("Exclusions", "Training costs, including per-epoch reference-bank refreshes; element-wise operations (not counted by fvcore)."),
            ("Weights", "Random initialization from each task's checkpoint config; weights do not change operation counts."),
        ],
        columns=["item", "definition"],
    )
    output = Path(args.output)
    with pd.ExcelWriter(output) as writer:
        table_rounded.to_excel(writer, sheet_name="Table_S3", index=False)
        table.to_excel(writer, sheet_name="unrounded", index=False)
        pd.DataFrame(details).to_excel(writer, sheet_name="details", index=False)
        readme.to_excel(writer, sheet_name="README", index=False)
    table_rounded.to_csv(output.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    print(f"\nSaved: {output}\n")
    print(table_rounded.to_string(index=False))


if __name__ == "__main__":
    main()
