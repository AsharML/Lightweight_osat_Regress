"""Run Paper 2 duration-plus-video residual regression. See README.md for setup and examples."""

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

RESIDUAL_CONFIG = {
    # Experiment and optimization overrides
    "ccc_smoothing_factor": 0.0,  # Select on reconstructed validation GRS.

    # X3D-XS input and augmentation (Table 2, Sections 2.3.2-2.3.3). The
    # residual trainer's own defaults are X3D-M, 16-frame clips, and CPU
    # augmentation, so these must be set explicitly.
    "x3d_variant": "x3d_xs",
    "sample_fps": 2.5,
    "frames_per_clip": 4,
    "crop_size": 182,
    "augmentation_backend": "gpu",
    "augmentation_translate_pixels": 6.0,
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

    # Selected trainer defaults. K=0 reads the budget from the fixed-count cache.
    # "duration_controlled_fixed_k": 0,
    # "duration_baseline_type": "linear_ols",
    # "clip_candidate_stride_frames": 1,
    # "camera": "left",
    # "num_references": 3,
    # "reference_selection": "top",
    # "exclude_references_from_targets": True,
    # "reference_aggregation": "gated",
    # "pooling_mode": "attentive",
    # "attention_learning_rate": 1e-4,
    # "huber_delta": 0.5,
    # "max_epochs": 200,
    # "selection_metric": "ccc",
    # "require_train_improvement": False,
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
        description="Run duration-plus-video residual regression on LASANA."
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
        help="Residual scoring formulation (default: direct).",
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

    from lasana_osat.trainers import duration_residual as runner

    lasana_root = args.lasana_root.expanduser()
    frame_cache_root = args.frame_cache_root or lasana_root / "FrameGridCache_FixedCountResampled"
    launch_config = {
        **RESIDUAL_CONFIG,
        **PRESETS[args.preset],
        "lasana_root": str(lasana_root),
        "output_root": str(args.output_root.expanduser() / args.preset),
        "frame_cache_root": str(frame_cache_root.expanduser()),
        "run_mode": args.run_mode,
    }
    print(f"Loaded runner from {runner.__file__}", flush=True)
    print(f"Runner version {runner.CODE_VERSION}", flush=True)

    for task_name in args.tasks:
        for seed in args.seeds:
            print(f"Duration residual | {args.preset} | {task_name} | seed {seed}", flush=True)
            config = {**launch_config, "task_name": task_name, "seed": seed}
            output_directory = runner.train_lasana_duration_visual_residual(config)
            print(f"Results in {output_directory}", flush=True)


if __name__ == "__main__":
    main()
