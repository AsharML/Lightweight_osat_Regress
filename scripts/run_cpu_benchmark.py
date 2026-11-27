"""CPU inference benchmark of trained full-video models (Supplementary S5).

Times direct-from-video inference (decode, clips, X3D-XS, head) on the CPU
and counts GFLOPs. Nothing is trained and no frame cache is written. Each
run folder gets a ``cpu_inference_benchmark_v10/`` subfolder; the combined
workbooks and the S5 report go to the results root.

Modes:
  sweep      short settings sweep (first task, first seed): fastest
             micro-batch size and memory format for every thread count.
  benchmark  timed end-to-end trials for every task, seed and thread count,
             then the workbook, the length summary and the S5 report.
  workbook   rebuild the workbooks and the S5 report from saved results.

Run ``sweep`` once first, then ``benchmark``. For stable timings plug in the
machine, use a high-performance power plan and close other heavy programs.

Example:
    python scripts/run_cpu_benchmark.py --mode benchmark \\
        --lasana-root <LASANA folder> --results-root <folder with trained runs> --seeds 358
"""

import os

# Hide every GPU before PyTorch is imported, so the benchmark is CPU-only.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

from lasana_osat import cpu_benchmark  # noqa: E402

TASKS = ["PegTransfer", "BalloonResection", "SutureAndKnot", "CircleCutting"]
SUBDIR = "cpu_inference_benchmark_v10"


def make_config(args, task_name, seed):
    results = Path(args.results_root)
    sweep_path = results / "cpu_settings_sweep_v10.csv"
    return {
        "lasana_root": args.lasana_root,
        "output_root": str(results),
        "frame_cache_root": args.frame_cache_root or str(Path(args.lasana_root) / "FrameGridCache"),
        "task_name": task_name,
        "camera": "left",
        "seed": seed,
        # Selects the run folder; architecture, normalization, references and
        # input protocol are restored from best_model.pth.
        "prediction_mode": args.prediction_mode,
        "benchmark_subdir": SUBDIR,
        "splits": ["train"],
        "videos_per_split": args.videos_per_split,  # 3 = shortest, median-length, longest
        "cpu_threads": args.threads,
        "use_sweep_settings": not args.no_sweep_settings,
        "cpu_settings_file": str(sweep_path.with_suffix(".json")),
        # Fallback when a thread count is not in the sweep.
        "cpu_micro_batch_size": 40,
        "cpu_memory_format": "contiguous",
        "opencv_threads": 0,  # single-threaded resize, as in training
        "match_cache_jpeg": False,  # True only for an exact parity check vs saved predictions
        "warmup_iterations": 2,
        "warmup_videos": 1,
        "timing_repeats": args.repeats,  # median of these trials is reported
        "repeat_decode": True,  # every trial decodes the source file again
        "save_reference_bank": True,
        "fidelity_tolerance_std": 0.05,
        "memory_mode": "separate_pass",
        "memory_scope": "end_to_end",
        "memory_sample_interval_ms": 2.0,
        "skip_completed_runs": False,
        # Sweep only.
        "sweep_output_path": str(sweep_path),
        "sweep_threads": [1, 2, 4, 6, 8, "physical", "logical"],
        "sweep_micro_batch_sizes": [1, 4, 8, 16, 40],
        "sweep_memory_formats": ["contiguous", "channels_last_3d"],
        "sweep_clips": 80,
        "sweep_repeats": 3,
    }


def build_outputs(results_root, run_dirs):
    results = Path(results_root)
    cpu_benchmark.build_benchmark_workbook(run_dirs, results / "cpu_inference_benchmark_v10.xlsx", subdir=SUBDIR)
    cpu_benchmark.build_length_summary(
        run_dirs, results / "cpu_inference_by_length_v10.xlsx", split_name="train", subdir=SUBDIR
    )
    cpu_benchmark.build_s5_report(run_dirs, results / "S5_cpu_inference_v10.xlsx", split_name="train", subdir=SUBDIR)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["sweep", "benchmark", "workbook"], default="benchmark")
    parser.add_argument("--lasana-root", default=os.environ.get("LASANA_ROOT"), help="default: $LASANA_ROOT")
    parser.add_argument("--results-root", required=True, help="folder containing the trained run folders")
    parser.add_argument("--frame-cache-root", help="default: <lasana-root>/FrameGridCache (metadata only)")
    parser.add_argument("--tasks", nargs="+", default=TASKS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[358])
    parser.add_argument("--prediction-mode", default="fused")
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--videos-per-split", type=int, default=3)
    parser.add_argument("--no-sweep-settings", action="store_true", help="ignore the sweep's per-thread settings")
    args = parser.parse_args()
    if not args.lasana_root:
        parser.error("set --lasana-root or LASANA_ROOT")

    if args.mode == "sweep":
        cpu_benchmark.sweep_cpu_settings(make_config(args, args.tasks[0], args.seeds[0]))
        return

    run_dirs = [
        cpu_benchmark.resolve_run_dir(make_config(args, task, seed)) for task in args.tasks for seed in args.seeds
    ]
    if args.mode == "benchmark":
        for task in args.tasks:
            for seed in args.seeds:
                cpu_benchmark.benchmark_lasana_cpu_inference(make_config(args, task, seed))
                # Refresh after every run so finished results are never lost.
                cpu_benchmark.build_benchmark_workbook(
                    run_dirs, Path(args.results_root) / "cpu_inference_benchmark_v10.xlsx", subdir=SUBDIR
                )
    build_outputs(args.results_root, run_dirs)


if __name__ == "__main__":
    main()
