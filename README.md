# Beyond Duration: scoring formulation and temporal sampling in video-based laparoscopic skill assessment

Code for the manuscript *"Beyond Duration: A Controlled Evaluation of Scoring
Formulation and Temporal Sampling in Video-Based Laparoscopic Skill
Assessment"* (M. A. Jamal and M. Nazarahari, University of Alberta; not yet
published).

The study predicts the expert global rating score (GRS) of laparoscopic
training recordings from the LASANA (Laparoscopic Skill Analysis and Assessment)
benchmark with a shared X3D-XS video backbone, and asks what the reported
agreement actually reflects:

- **Scoring formulation.** Direct Regression, Exemplar-Relative Regression and
  Mean Fusion + Consistency, compared on Balloon Resection, Peg Transfer and
  Suture & Knot. Exemplar-Relative matched Direct Regression (mean CCC 0.86
  with full-video input).
- **Temporal sampling.** Full-video versus fixed-count clip sampling;
  fixed-count sampling lowered agreement (pooled CCC -0.067 Direct, -0.089
  Exemplar-Relative).
- **Recording duration.** Duration-only OLS baselines and video prediction of
  their residuals. Video added value beyond duration on Balloon Resection
  (CCC 0.82-0.83 vs 0.37), but not on Peg Transfer or Suture & Knot.
- **Cost.** 3.35 M parameters, about 98 GFLOPs per three-minute recording, and
  under seven seconds on a CPU for a ten-minute video.

<p align="center">
  <img src="assets/bland_altman.png" width="780" alt="Bland-Altman plots of Direct and Exemplar-Relative Regression on the four LASANA tasks">
  <br>
  <sub>Agreement between predicted and annotated GRS on the test recordings (Bland-Altman): Direct Regression (top) and Exemplar-Relative Regression (bottom), per task.</sub>
</p>

Until the paper is published, please contact the authors before reusing the
code or results.

## Quick start

1. **Environment.** Python 3.12, PyTorch 2.10 and CUDA 12.6; exact package
   versions are pinned in `pyproject.toml`.

   ```bash
   conda env create -f environment.yml
   conda activate lasana-osat
   pip install -e .[dev,figures]
   ```

   `fvcore` and `iopath` are required: PyTorch Hub loads the pretrained
   PyTorchVideo X3D-XS model with them. The launchers also run from a plain
   checkout (they add `src/` to the import path).
2. **Data.** Point `--lasana-root` at the LASANA folder (layout under
   [Data layout](#data-layout)). Optionally set the `LASANA_ROOT` environment
   variable; the PowerShell run script and the dataset tests read it.
3. **Run an experiment** with one of the launchers:

| Experiment | Launcher | Presets / methods | Paper sections |
|---|---|---|---|
| Full-video sampling | `scripts/run_full_video.py` | `mean_fusion` (default), `direct`, `exemplar` | 2.3.1, 2.4–2.5 |
| Fixed-count sampling | `scripts/run_fixed_count.py` (or `scripts/run_fixed_count.ps1`) | `direct` (default), `exemplar` | 2.3.2, 2.6.2 |
| Duration-only baselines (no video) | `scripts/run_duration_only.py` | `--method ols`, `--method spline` | 2.6.1 |
| Duration OLS + visual residual | `scripts/run_duration_residual.py` | `direct` (default), `exemplar` | 2.6.3 |

   Run fixed count before the residual experiment: the residual trainer
   reads the fixed-count frame cache.
4. **Results** are saved per run (see [Where results are saved](#where-results-are-saved));
   collect them into one Excel workbook with `scripts/compile_results.py`.
5. **Interrupted run?** Repeat the same command. The default `--run-mode auto`
   resumes from the last checkpoint; `--run-mode evaluate` re-scores the best
   checkpoint and `--run-mode restart` trains from scratch.

A neural run trains for up to 200 epochs (about 3 min per epoch for fixed
count on an RTX 4000 Ada) and stops after 15 validation checks without
improvement. Run one experiment at a time per GPU. A watchdog restarts the
training process if it makes no progress for 10 minutes.

## Data layout

```
LASANA_ROOT/
  Annotation/<task>.csv          official GRS annotations
  Annotation/<task>_split.csv    official train/val/test split
  <task>/left/                   left-camera videos
```

Task folder names are `BalloonResection`, `PegTransfer`, `SutureAndKnot` and
`CircleCutting`. Frame caches are created under the LASANA root on first use
(`FrameGridCache` for full video, `FrameGridCache_FixedCountResampled` for
fixed count and residual); `--frame-cache-root` puts them elsewhere.

## Repository layout

| Path | Contents |
|---|---|
| `src/lasana_osat/trainer.py` | The single training loop used by every neural experiment: references, optimization, validation, checkpoint selection, final evaluation, hang watchdog |
| `src/lasana_osat/experiments/full_video.py` | Full-video sampling (Section 2.3.1) |
| `src/lasana_osat/experiments/fixed_count.py` | Fixed-count sampling (Section 2.3.2) |
| `src/lasana_osat/experiments/duration_residual.py` | Duration OLS + visual residual (Section 2.6.3) |
| `src/lasana_osat/duration_baselines.py` | Duration-only OLS and spline baselines, no video (Section 2.6.1) |
| `src/lasana_osat/models.py` | X3D-XS model, projection, attention pooling, cross-attention, reference gate, loss |
| `src/lasana_osat/engine.py` | Per-recording training/inference steps and the reference bank |
| `src/lasana_osat/core.py` | LASANA discovery, frame caching, augmentation, loaders, metrics |
| `src/lasana_osat/results.py` | Collects finished runs into one table / workbook |
| `src/lasana_osat/cpu_benchmark.py` | CPU inference timing, memory and GFLOPs of trained models (Supplementary S5) |
| `scripts/` | Launchers, `run_fixed_count.ps1`, `run_cpu_benchmark.py`, `compile_results.py`; `scripts/figures/` holds the figure scripts, `scripts/supplementary/` the fvcore operation counts (Tables S3, S4) |
| `tests/` | Fast checks of the paper's rules (see [Tests](#tests)) |

## Shared model and training

All neural experiments share the same model and training loop; each
experiment class supplies only what differs (frame cache, clip sampling,
regression target, outputs).

| Setting | Configuration |
|---|---|
| Backbone | Pretrained X3D-XS with the classifier, head activation and head dropout removed. Stem and stages 1–3 frozen, stage 4 and the X3D head fine-tuned, batch-normalization statistics frozen. Input: four-frame clips at 2.5 Hz, 182 × 182 crop from a 224 × 224 JPEG cache. |
| Augmentation (training) | Horizontal reflection, affine transform, brightness scaling and random crop, applied consistently within a clip. Evaluation uses a centre crop. |
| Head | 2,048 → 128 projection with positional encoding. Direct branch: attentive pooling and a score MLP. Exemplar branch: four-head cross-attention to each of three references (the highest-scoring training recordings, excluded from target training), a relative score head, and a learned gate over the reference-anchored predictions. |
| Loss | Huber (`delta=0.5`) on GRS standardized with the training split; Mean Fusion adds the consistency penalty. Predictions are returned to the released GRS scale for evaluation. |
| Optimizer | Adam, backbone learning rate `1e-5`, head `1e-4`, no weight decay, gradient-norm clipping at 1.0. One recording per step; clip micro-batches of 256 with gradients and 40 without. |
| Checkpoint selection | Validation every 2 epochs, up to 200 epochs, patience 15 checks. The first finite validation CCC initializes the tracked value; later checks use `tracked = s * tracked + (1 - s) * current`, and a checkpoint is saved on a strict increase. `s` is the `CCC_SMOOTHING` constant at the top of each launcher: 0.5 for full video and fixed count, 0.0 (unsmoothed) for the residual runs. |

Training references are re-encoded with augmentation (without gradients) at
the start of every epoch; validation and test use unaugmented reference
features. Training-split metrics are logged but never used for selection.
Each launcher prints the loaded trainer path and version, and every run
records the trainer version and git commit in `config_and_metrics.json`.

## Full video

[scripts/run_full_video.py](scripts/run_full_video.py). Clip count grows with
recording length. Training targets draw one random start per temporal stratum
each epoch; references, validation and test use deterministic midpoint starts.

| Preset | Formulation | Score | Consistency weight |
|---|---|---|---|
| `mean_fusion` | Mean Fusion + Consistency | Arithmetic mean of the Direct and Exemplar predictions | 0.10 |
| `direct` | Direct Regression | Direct branch only | 0 |
| `exemplar` | Exemplar-Relative Regression | Gated average of predictions relative to three training references | 0 |

```bash
python scripts/run_full_video.py --lasana-root "LASANA_ROOT" --output-root "RESULTS_ROOT/full_video/mean_fusion" --tasks BalloonResection --seeds 139
python scripts/run_full_video.py --preset direct --lasana-root "LASANA_ROOT" --output-root "RESULTS_ROOT/full_video/direct" --tasks BalloonResection --seeds 139
python scripts/run_full_video.py --preset exemplar --lasana-root "LASANA_ROOT" --output-root "RESULTS_ROOT/full_video/exemplar" --tasks BalloonResection --seeds 139
```

| Argument | Default |
|---|---|
| `--tasks` | All four tasks. The paper reports Circle Cutting separately from the primary-task average. |
| `--seeds` | 139, 358 and 605 |
| `--frame-cache-root` | `FrameGridCache` under the LASANA root (shared by all presets) |
| `--run-mode` | `restart` for `direct`, `auto` for the others |

Full video writes its run directories directly under `--output-root`, so give
each preset its own output root as above.

## Fixed count

[scripts/run_fixed_count.py](scripts/run_fixed_count.py). Every recording in a
task contributes K clips, where K is the training-split median
2.5-Hz-equivalent frame count divided by four and rounded up (computed before
the references are set aside):

| Task | K | Cached frames per recording (4K) |
|---|---:|---:|
| Balloon Resection | 128 | 512 |
| Peg Transfer | 86 | 344 |
| Suture & Knot | 145 | 580 |
| Circle Cutting | 116 | 464 |

Each recording is resampled to 4K uniformly spaced native frames (both
endpoints included). The 4K − 3 valid four-frame clip starts are split into K
strata with one start per stratum: random each epoch for training targets, the
earlier midpoint for references, validation and test. Direct and Exemplar are
trained separately, without fusion or consistency regularization, and
duration is never a model input.

```bash
python scripts/run_fixed_count.py --lasana-root "LASANA_ROOT" --output-root "RESULTS_ROOT/fixed_count" --tasks BalloonResection --seeds 139
python scripts/run_fixed_count.py --preset exemplar --lasana-root "LASANA_ROOT" --output-root "RESULTS_ROOT/fixed_count" --tasks BalloonResection --seeds 139
```

Results go under `<output-root>/direct/` or `<output-root>/exemplar/`.
Omitting `--tasks` and `--seeds` runs all four tasks at seeds 139, 358 and 605.

On Windows, [scripts/run_fixed_count.ps1](scripts/run_fixed_count.ps1) runs
Direct then Exemplar and logs each to `log_<preset>.txt` in the output root.
With no selection it runs Peg Transfer at all three seeds:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_fixed_count.ps1 -LasanaRoot "LASANA_ROOT"
powershell -ExecutionPolicy Bypass -File scripts\run_fixed_count.ps1 -LasanaRoot "LASANA_ROOT" -Tasks BalloonResection,PegTransfer,SutureAndKnot -Seeds 139
```

`-LasanaRoot` defaults to `$env:LASANA_ROOT` and `-Python` to
`$env:LASANA_PYTHON` or `python`; `-Presets`, `-OutputRoot` (default
`<LASANA root>/FixedCount_UnifiedTrainer`) and `-CacheRoot` are optional.

## Duration-only baselines

[scripts/run_duration_only.py](scripts/run_duration_only.py). The only input is
the recording duration in seconds (left-camera frame count divided by reported
frame rate); no frame cache or GPU is needed. Each task's model is fitted on
the official training split (all training recordings) and evaluated on train,
validation and test. The fits are deterministic, so there are no seeds.

| Method | Model |
|---|---|
| `ols` | `GRS = intercept + slope × duration` (scikit-learn `LinearRegression`); the primary baseline and the model the residual experiment builds on |
| `spline` | Nonlinear sensitivity analysis: cubic spline (3 or 4 knots at training-duration quantiles, linear extrapolation) + ridge (alpha 0.1, 1 or 10). The six candidates are fitted on train; the one with the highest validation CCC is frozen and tested. All four tasks select alpha 0.1, with 3 knots for Balloon Resection and Peg Transfer and 4 for Suture & Knot and Circle Cutting. |

```bash
python scripts/run_duration_only.py --method ols --lasana-root "LASANA_ROOT" --output-root "RESULTS_ROOT/duration_only"
python scripts/run_duration_only.py --method spline --lasana-root "LASANA_ROOT" --output-root "RESULTS_ROOT/duration_only"
```

`--tasks` limits the run to some tasks (default: all four).

## Duration OLS + visual residual

[scripts/run_duration_residual.py](scripts/run_duration_residual.py). For each
task the trainer fits OLS of released GRS on duration using all training
recordings, standardizes the training residuals, and trains a fixed-count
Direct or Exemplar model to predict them (exemplar references are anchored by
their standardized residuals). At evaluation the predicted residual is
returned to GRS units and added to the OLS prediction; checkpoints are
selected on unsmoothed validation CCC of that reconstructed GRS.

```bash
python scripts/run_duration_residual.py --lasana-root "LASANA_ROOT" --output-root "RESULTS_ROOT/residual" --tasks BalloonResection --seeds 139
python scripts/run_duration_residual.py --preset exemplar --lasana-root "LASANA_ROOT" --output-root "RESULTS_ROOT/residual" --tasks BalloonResection --seeds 139
```

The residual trainer reads the fixed-count cache (`--frame-cache-root`,
default `FrameGridCache_FixedCountResampled` under the LASANA root), including
each recording's duration from its `metadata.json`. Results go under
`<output-root>/direct/` or `<output-root>/exemplar/`.

## Where results are saved

Each neural run gets its own directory named after the experiment, task,
formulation and seed, e.g.
`RESULTS_ROOT/fixed_count/direct/FixedCount_PegTransfer_absolute_only_K86_seed139/`:

| File | Contents |
|---|---|
| `config_and_metrics.json` | Final **val and test CCC, Spearman ρ, Pearson, MAE** (`metrics.val`, `metrics.test`), selected epoch, full configuration, references, sampling, trainer version and git commit |
| `predictions_val.csv`, `predictions_test.csv` | Per-recording target and prediction on the released GRS scale |
| `training_history.csv` | Per-epoch train loss/CCC and, every second epoch, validation CCC and the smoothed (tracked) value |
| `best_model.pth`, `last_checkpoint.pth` | Selected checkpoint and the resume point |

Duration-only fits write `<output-root>/<method>/<task>/metrics.json` (fitted
coefficients, metrics and, for the spline, every validation candidate) and
`predictions.csv`, plus `<output-root>/<method>/summary.csv`.

To gather everything into one workbook, pass any number of results roots;
they are searched recursively:

```bash
python scripts/compile_results.py "RESULTS_ROOT/fixed_count" "RESULTS_ROOT/duration_only" --out compiled_results.xlsx
```

The workbook has three sheets: **Test CCC** (method × task grid of mean test
CCC), **Summary** (mean and standard deviation over seeds of val/test CCC, ρ,
Pearson and MAE per method and task) and **Runs** (one row per run with its
directory). The grid is also printed to the console.

## Computational cost (Supplementary S3-S5)

All three read trained full-video Mean Fusion checkpoints (`best_model.pth`);
run folders are found by the current name (`FullVideo_{task}_fused_seed{seed}`)
or the earlier `ExAQA_..._PREDfused_FUSEmean_seed{seed}` name.

**CPU inference benchmark (S5).** Times direct-from-video inference (decoding,
clip assembly, X3D-XS, head) on the CPU with the GPU hidden, records peak
memory, and counts GFLOPs. Run the short settings sweep once per machine, then
the benchmark:

```bash
python scripts/run_cpu_benchmark.py --mode sweep --results-root RESULTS_ROOT --seeds 358
python scripts/run_cpu_benchmark.py --mode benchmark --results-root RESULTS_ROOT --seeds 358
```

Defaults: all four tasks, threads 1, 8 and 32, five timed trials per recording
(median reported), and three training recordings per task (shortest, median,
longest). Each run folder gets `cpu_inference_benchmark/`; the combined
`cpu_inference_benchmark.xlsx`, `cpu_inference_by_length.xlsx` and
`S5_cpu_inference.xlsx` (with a Markdown draft of the S5 text) go to
`RESULTS_ROOT`. `--mode workbook` rebuilds these from saved results. For stable
timings, plug the machine in, use a high-performance power plan and close other
heavy programs.

**Operation counts (S3, S4).** fvcore, one multiply-accumulate = one operation.
Table S3 counts the present model at each task's clip budget K; Table S4
compares it with released skill-assessment models, cloned at fixed commits into
`external_repos/` (needs git, internet once, and `pip install -e .[compare]`):

```bash
python scripts/supplementary/table_s3_fvcore.py --results-root RESULTS_ROOT --seed 358
python scripts/supplementary/table_s4_fvcore.py --checkpoint RESULTS_ROOT/<Peg Transfer run>/best_model.pth
```

Both write an `.xlsx` and `.csv` in the current folder (`--output` to change).
If the CPU benchmark has run, pass its `reference_bank_cpu.pt` to S4 with
`--reference-bank` (S3 finds it itself) to use the real reference lengths.

## Tests

`tests/` holds fast checks of the rules the paper states, so an edit that
changes them fails in seconds rather than after a long training run:

| File | Checks |
|---|---|
| `test_selection_and_metrics.py` | Smoothed-CCC checkpoint selection (initialization, 0.5 and 0 smoothing, a sequence from a real log); CCC, MAE and Pearson on known inputs |
| `test_fixed_count_sampling.py` | One clip start per stratum, earlier-midpoint starts for evaluation and references, per-epoch random starts for training, too-short recordings rejected, 2.5-Hz grid frame count, K = ceil(median / 4) |
| `test_duration_baselines.py` | OLS on an exact line; spline fitted on train and selected on validation, with tie-breaking; with the dataset, that OLS and spline reproduce the reported test CCCs |
| `test_results.py` | Result collection, seed averaging and the workbook |

```bash
python -m pytest
```

Tests marked `lasana` need the dataset: set `LASANA_ROOT` to run them;
otherwise they are skipped. The suite takes about 10 seconds and needs no GPU.
