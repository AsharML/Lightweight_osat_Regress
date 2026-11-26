"""Run the full-video regression experiments from Paper 2 on LASANA.

Uses ``lasana_osat.trainers.full_video``. See README.md for setup and examples.
"""

import argparse
import sys
from pathlib import Path

# Allow running from a checkout without ``pip install -e .``.
_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


TASKS = ("BalloonResection", "PegTransfer", "SutureAndKnot", "CircleCutting")
SEEDS = (139, 358, 605)
DEFAULT_PRESET = "mean_fusion"

# Validation-CCC smoothing for checkpoint selection (Section 2.7.2):
# tracked = s * tracked + (1 - s) * current. 0 selects on raw CCC.
CCC_SMOOTHING = 0.5

FULL_VIDEO_CONFIG = {
    "experiment": "full_video",
    "ccc_smoothing_factor": CCC_SMOOTHING,
    # Positive sampling ratios derive clip counts from video length.
    "train_sample_ratio": 1.0,
    "eval_sample_ratio": 1.0,
    "augmentation_backend": "gpu",
    "objective_mode": "regression_only",
    "fusion_mode": "mean",  # Included in the watchdog's result names for all presets.
    # Clip starts (Section 2.3.1): random for training targets, fixed
    # midpoints for references, validation, and test.
    "train_sampling_policy": "random_stratified",
    "reference_train_sampling_policy": "deterministic_stratified",
    "eval_sampling_policy": "deterministic_stratified",

    # Optimization and validation.
    "backbone_learning_rate": 1e-5,
    "micro_batch_size_grad": 256,
    "micro_batch_size_nograd": 40,
    "eval_every": 2,
    "patience": 15,

    # Data loading and checkpoint recovery.
    "eval_num_workers": 1,
    "eval_worker_fallback_sequence": [1, 0],
    "pin_memory": False,
    "resume_from_last_checkpoint": False,
    "start_from_best_model": True,
    "reuse_data_config_from_checkpoint": False,

    # Selected defaults inherited from the watchdog and X3D-XS utility.
    # "camera": "left",
    # "frame_grid_fps": 2.5,
    # "enable_error_prediction": False,  # In regression_only mode.
    # "duration_control": False,
    # "num_references": 3,
    # "reference_selection": "top",
    # "exclude_references_from_targets": True,
    # "reference_aggregation": "gated",
    # "attention_dim": 128,
    # "attention_heads": 4,
    # "pooling_mode": "attentive",
    # "absolute_aux_loss_weight": 0.0,
    # "exemplar_aux_loss_weight": 0.0,
    # "huber_delta": 0.5,
    # "max_epochs": 200,
    # "selection_metric": "ccc",
    # "selection_min_delta": 0.0,
}

PRESETS = {
    "mean_fusion": {
        "prediction_mode": "fused",
        "use_absolute_branch": True,
        "consistency_loss_weight": 0.10,
    },
    "direct": {
        "preset_name": "native_100pct_absolute_only_matched",
        "prediction_mode": "absolute_only",
        "use_absolute_branch": True,
        "consistency_loss_weight": 0.0,
        "run_mode": "restart",
        "resume_from_last_checkpoint": True,
    },
    "exemplar": {
        "prediction_mode": "exemplar_only",
        "use_absolute_branch": False,
        "consistency_loss_weight": 0.0,
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full-video regression on LASANA.")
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
        choices=PRESETS,
        default=DEFAULT_PRESET,
        help="Scoring formulation (default: mean_fusion).",
    )
    optional.add_argument(
        "--frame-cache-root",
        type=Path,
        help="JPEG cache directory (default: FrameGridCache under the LASANA root).",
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
        help="Override the preset's run mode (direct: restart; others: auto).",
    )
    args = parser.parse_args()

    from lasana_osat import trainer

    preset = PRESETS[args.preset]
    lasana_root = args.lasana_root.expanduser()
    frame_cache_root = args.frame_cache_root or lasana_root / "FrameGridCache"
    launch_config = {
        **FULL_VIDEO_CONFIG,
        **preset,
        "lasana_root": str(lasana_root),
        "output_root": str(args.output_root.expanduser()),
        "frame_cache_root": str(frame_cache_root.expanduser()),
        "run_mode": args.run_mode or preset.get("run_mode", "auto"),
    }
    print(f"Loaded trainer from {trainer.__file__}", flush=True)
    print(f"Trainer version {trainer.CODE_VERSION}", flush=True)

    for task_name in args.tasks:
        for seed in args.seeds:
            print(f"{args.preset} | {task_name} | seed {seed}", flush=True)
            config = {**launch_config, "task_name": task_name, "seed": seed}
            output_directory = trainer.train(config)
            print(f"Results in {output_directory}", flush=True)


if __name__ == "__main__":
    main()
