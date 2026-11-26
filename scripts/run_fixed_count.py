"""Run Paper 2 fixed-count GRS regression. See README.md for setup and examples."""

import argparse
import sys
from pathlib import Path

# Allow running from a checkout without ``pip install -e .``.
_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


TASKS = ("BalloonResection", "PegTransfer", "SutureAndKnot", "CircleCutting")
SEEDS = (139, 358, 605)
DEFAULT_PRESET = "direct"

# Validation-CCC smoothing for checkpoint selection (Section 2.7.2):
# tracked = s * tracked + (1 - s) * current. 0 selects on raw CCC.
CCC_SMOOTHING = 0.5

FIXED_COUNT_CONFIG = {
    "experiment": "fixed_count",
    "ccc_smoothing_factor": CCC_SMOOTHING,
    # Experiment and optimization overrides
    "preset_name": "EX_ATTN_AUG90",
    "objective_mode": "regression_only",
    "backbone_learning_rate": 1e-5,
    "micro_batch_size_grad": 256,
    "micro_batch_size_nograd": 40,
    "eval_every": 2,
    "patience": 15,

    # Loader and recovery overrides
    "eval_num_workers": 1,
    "eval_worker_fallback_sequence": [1, 0],
    "pin_memory": False,
    "start_from_best_model": True,
    "reuse_data_config_from_checkpoint": False,

    # Selected trainer defaults. K=0 derives a separate budget for each task.
    # "duration_controlled_fixed_k": 0,
    # "duration_controlled_k_source_fps": 2.5,
    # "frames_per_clip": 4,
    # "clip_candidate_stride_frames": 1,
    # "x3d_variant": "x3d_xs",
    # "crop_size": 182,
    # "camera": "left",
    # "augmentation_backend": "gpu",
    # "num_references": 3,
    # "reference_selection": "top",
    # "exclude_references_from_targets": True,
    # "reference_aggregation": "gated",
    # "pooling_mode": "attentive",
    # "attention_learning_rate": 1e-4,
    # "huber_delta": 0.5,
    # "max_epochs": 200,
    # "selection_metric": "ccc",
    # "selection_min_delta": 0.0,
}

PRESETS = {
    "direct": {
        "prediction_mode": "absolute_only",
        "use_absolute_branch": True,
    },
    "exemplar": {
        "prediction_mode": "exemplar_only",
        "use_absolute_branch": False,
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run fixed-count GRS regression on LASANA."
    )
    required = parser.add_argument_group("required inputs")
    required.add_argument(
        "--lasana-root",
        type=Path,
        required=True,
        help="LASANA dataset directory containing Annotation/ and the task folders.",
    )
    required.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Results directory. Use a fresh directory for a new reproduction.",
    )
    optional = parser.add_argument_group("optional run settings")
    optional.add_argument(
        "--preset",
        "--head",
        choices=PRESETS,
        default=DEFAULT_PRESET,
        help="Fixed-count scoring formulation (default: direct).",
    )
    optional.add_argument(
        "--frame-cache-root",
        type=Path,
        help="JPEG cache directory (default: FrameGridCache_FixedCountResampled under the LASANA root).",
    )
    optional.add_argument(
        "--tasks",
        nargs="+",
        choices=TASKS,
        default=TASKS,
        help="LASANA tasks to run (default: all four).",
    )
    optional.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        choices=SEEDS,
        default=SEEDS,
        help="Training seeds to run (default: 139 358 605).",
    )
    optional.add_argument(
        "--run-mode",
        choices=("auto", "restart", "evaluate"),
        default="auto",
        help="Use normal recovery (default), start fresh, or evaluate a saved checkpoint.",
    )
    args = parser.parse_args()

    from lasana_osat import trainer

    lasana_root = args.lasana_root.expanduser()
    frame_cache_root = args.frame_cache_root or lasana_root / "FrameGridCache_FixedCountResampled"
    launch_config = {
        **FIXED_COUNT_CONFIG,
        **PRESETS[args.preset],
        "lasana_root": str(lasana_root),
        "output_root": str(args.output_root.expanduser() / args.preset),
        "frame_cache_root": str(frame_cache_root.expanduser()),
        "run_mode": args.run_mode,
    }
    print(f"Loaded trainer from {trainer.__file__}", flush=True)
    print(f"Trainer version {trainer.CODE_VERSION}", flush=True)

    for task_name in args.tasks:
        for seed in args.seeds:
            print(f"Fixed-count {args.preset} | {task_name} | seed {seed}", flush=True)
            config = {**launch_config, "task_name": task_name, "seed": seed}
            output_directory = trainer.train(config)
            print(f"Results in {output_directory}", flush=True)


if __name__ == "__main__":
    main()
