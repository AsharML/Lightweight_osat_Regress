# Paper 2 LASANA video regression experiments

The launchers train and evaluate models for predicting the LASANA global
rating score (GRS) from full-length left-camera recordings.

## Quick start

1. **Environment.** Use the paper environment (Python 3.12, PyTorch 2.10,
   CUDA 12.6); exact package versions are pinned in `pyproject.toml`. On the
   lab machine this is the conda env `torch_n`:
   `C:\Users\labuser\.conda\envs\torch_n\python.exe`. The system Python 3.13
   lacks `fvcore` and cannot load X3D-XS. To build the environment elsewhere:

   ```bash
   conda env create -f environment.yml
   conda activate lasana-osat
   pip install -e .[dev,figures]
   ```

   The launchers also run from a plain checkout (they add `src/` to the
   import path).
2. **Data.** Point `--lasana-root` at the LASANA folder holding `Annotation/`
   and the task folders (layout under [Setup](#setup)). On the lab machine:
   `D:\Ashar\Majep\LASANA`.
3. **Run an experiment** with one of the three launchers, each of which has
   `--preset`, `--tasks`, `--seeds` and `--run-mode`:

| Experiment | Launcher | Presets | Paper sections |
|---|---|---|---|
| Full-video sampling | `scripts/run_full_video.py` | `mean_fusion` (default), `direct`, `exemplar` | 2.3.1, 2.6.1 |
| Fixed-count sampling | `scripts/run_fixed_count.py` (or `scripts/run_fixed_count.ps1`) | `direct` (default), `exemplar` | 2.3.2, 2.6.2 |
| Duration-only baselines (no video) | `scripts/run_duration_only.py` | `--method ols`, `--method spline` | 2.6.1 |
| Duration OLS + visual residual | `scripts/run_duration_residual.py` | `direct` (default), `exemplar` | 2.6.3 |

   Run fixed count before the residual experiment: the residual trainer
   reads the fixed-count frame cache.
4. **Results** are saved per run; see [Where results are saved](#where-results-are-saved)
   and compile them into one Excel workbook with `scripts/compile_results.py`.
5. **Interrupted run?** Repeat the same command. The default `--run-mode auto`
   resumes from the last checkpoint. `--run-mode evaluate` re-scores the best
   checkpoint; `--run-mode restart` trains from scratch.

Each run trains for up to 200 epochs (about 3 min per epoch for fixed count
on an RTX 4000 Ada) with early stopping after 15 validation checks without
improvement. Run one experiment at a time per GPU. A watchdog restarts the
training process if it produces no progress for 10 minutes.

## Where results are saved

Each neural run (full video, fixed count, residual) gets its own directory,
`<output-root>/<preset>/<run name>/` (full video writes directly under the
output root you pass), named after the configuration, task and seed, e.g.
`.../FixedCount_UnifiedTrainer/direct/X3D_XS_..._PegTransfer_..._seed139/`:

| File | Contents |
|---|---|
| `config_and_metrics.json` | Final **val and test CCC, Spearman ρ, Pearson, MAE** (`metrics.val`, `metrics.test`), selected epoch, full configuration, references, sampling |
| `predictions_val.csv`, `predictions_test.csv` | Per-recording target and prediction on the released GRS scale |
| `training_history.csv` | Per-epoch train loss/CCC and, every second epoch, validation CCC and the smoothed (tracked) value |
| `best_model.pth`, `last_checkpoint.pth` | Selected checkpoint and the resume point |

Duration-only fits write `<output-root>/<method>/<task>/metrics.json` and
`predictions.csv`, plus `<output-root>/<method>/summary.csv`.

To gather everything into one workbook, pass any number of results roots;
they are searched recursively:

```bash
python scripts/compile_results.py "RESULTS_ROOT/FixedCount_UnifiedTrainer" "RESULTS_ROOT/DurationOnly_Unified" --out compiled_results.xlsx
```

The workbook has three sheets: **Test CCC** (method × task grid of mean test
CCC), **Summary** (mean and standard deviation over seeds of val/test CCC, ρ,
Pearson and MAE per method and task) and **Runs** (one row per run with its
directory). The same grid is printed to the console.

## Tests

`tests/` holds fast checks of the rules the paper states, so an edit that
changes them fails in seconds rather than after a long training run:

| File | Checks |
|---|---|
| `test_selection_and_metrics.py` | Smoothed-CCC checkpoint selection (initialization, 0.5 and 0 smoothing, a sequence from a real log); CCC, MAE and Pearson on known inputs |
| `test_fixed_count_sampling.py` | One clip start per stratum, earlier-midpoint starts for evaluation and references, per-epoch random starts for training, too-short recordings rejected, 2.5-Hz grid frame count, K = ceil(median / 4) |
| `test_duration_baselines.py` | OLS on an exact line; spline fitted on train and selected on validation, with tie-breaking; and, when the dataset is present, that OLS and spline reproduce the reported test CCCs |

```bash
python -m pytest
```

Tests marked `lasana` read the dataset from `D:\Ashar\Majep\LASANA` or the
`LASANA_ROOT` environment variable and are skipped when it is missing. The
suite takes about 10 seconds and needs no GPU.

## Full-video launcher

[scripts/run_full_video.py](scripts/run_full_video.py) runs all three
full-video formulations. Mean Fusion + Consistency is the default preset.

| Preset | Formulation | Score prediction | Consistency weight |
|---|---|---|---|
| `mean_fusion` | Mean Fusion + Consistency | Arithmetic mean of the direct and exemplar-relative predictions | 0.10 |
| `direct` | Direct Regression | Direct-head prediction from the target video | 0 |
| `exemplar` | Exemplar-Relative Regression | Learned weighted average of predictions relative to three training references | 0 |

## Setup

Install the package from the repository root (or run the launchers directly
from a checkout; they add `src/` to the import path):

```bash
pip install -e .
```

| Path | Contents |
|---|---|
| `src/lasana_osat/trainer.py` | The single training loop used by every experiment: references, optimization, validation, checkpoint selection, final evaluation, hang watchdog |
| `src/lasana_osat/experiments/full_video.py` | Full-video sampling (Section 2.3.1) |
| `src/lasana_osat/experiments/fixed_count.py` | Fixed-count sampling (Section 2.3.2) |
| `src/lasana_osat/experiments/duration_residual.py` | Duration OLS + visual residual (Section 2.6.3) |
| `src/lasana_osat/duration_baselines.py` | Duration-only OLS and spline baselines, no video (Section 2.6.1) |
| `src/lasana_osat/models.py` | X3D-XS backbone wrapper, projection, attention pooling, cross-attention, gate, loss |
| `src/lasana_osat/engine.py` | Per-recording training/inference steps and the reference bank |
| `src/lasana_osat/core.py` | LASANA discovery, frame caching, augmentation, loaders, metrics |
| `src/lasana_osat/results.py` | Collects finished runs into one table / workbook |
| `scripts/` | Experiment launchers and `compile_results.py`; `scripts/figures/` holds the figure scripts |

Every experiment uses the same X3D-XS backbone: stem and stages 1–3 frozen,
stage 4 and the X3D head fine-tuned, with the classifier, head activation, and
head dropout removed. Each experiment class supplies only what differs
(frame cache, sampling, regression target, outputs).

Checkpoint selection uses validation CCC smoothed as
`tracked = s * tracked + (1 - s) * current`, where `s` is the
`CCC_SMOOTHING` constant at the top of each launcher (`ccc_smoothing_factor`
in the config): 0.5 for full-video and fixed-count, 0.0 (unsmoothed) for the
residual runs. Training-split metrics are logged but never used for selection,
and the training split is not re-evaluated after training.

Each launcher prints the loaded trainer path and version.

The paper used Python 3.12.9 and PyTorch 2.10.0 on an NVIDIA RTX 4090. The
runner uses CUDA with bfloat16 mixed precision and imports torchvision,
OpenCV, NumPy, pandas, SciPy, and tqdm. PyTorch Hub loads the pretrained
PyTorchVideo X3D-XS model.

At the LASANA root, keep the complete official annotation and split files
in `Annotation/`. For each task, the runner reads
`Annotation/<task>.csv`, `Annotation/<task>_split.csv`, and
the videos in `<task>/left/`. Task folder names are `BalloonResection`,
`PegTransfer`, `SutureAndKnot`, and `CircleCutting`.

## Run a full-video task and seed

Replace `LASANA_ROOT` and `RESULTS_ROOT` with local paths. These commands
run Balloon Resection at seed 139.

```bash
python scripts/run_full_video.py --lasana-root "LASANA_ROOT" --output-root "RESULTS_ROOT/mean_fusion" --tasks BalloonResection --seeds 139
python scripts/run_full_video.py --preset direct --lasana-root "LASANA_ROOT" --output-root "RESULTS_ROOT/direct_regression" --tasks BalloonResection --seeds 139
python scripts/run_full_video.py --preset exemplar --lasana-root "LASANA_ROOT" --output-root "RESULTS_ROOT/exemplar_relative" --tasks BalloonResection --seeds 139
```

| Optional argument | Default or use |
|---|---|
| `--preset` | `mean_fusion`, `direct`, or `exemplar`. The default is `mean_fusion`. |
| `--tasks` | All four tasks. The paper reports Circle Cutting separately from the primary task average. |
| `--seeds` | 139, 358, and 605 |
| `--frame-cache-root` | `FrameGridCache` under the LASANA root. All three presets can reuse this JPEG cache. |
| `--run-mode` | `restart` for Direct Regression and `auto` for Exemplar-Relative Regression and Mean Fusion + Consistency. `auto` can recover a run, and `evaluate` re-evaluates a saved best checkpoint. |

Use a fresh output directory for new training. To evaluate an existing checkpoint,
pass the corresponding preset, its original `--output-root`, and
`--run-mode evaluate`. The runner saves
`best_model.pth`, `last_checkpoint.pth`, `training_history.csv`,
`predictions_val.csv`, `predictions_test.csv`, and `config_and_metrics.json`
in a subdirectory for each formulation, task, and seed.

## Full-video settings

All three presets use the official participant-separated splits and the same
target training sets. They exclude the three highest-scoring official
training recordings for each task from target training.

| Setting | Shared configuration |
|---|---|
| Full-video sampling | Four consecutive frames per clip on a 2.5-Hz grid. Clip count scales with video length. Training targets use a random start per stratum. References, validation, and test use deterministic midpoint starts. |
| Frame preparation | 224 × 224 JPEG cache and 182 × 182 model crop. Training augmentation uses horizontal reflection, affine transforms, brightness scaling, and random cropping. |
| Backbone and heads | Pretrained X3D-XS. The stem and stages 1–3 are frozen, stage 4 and the X3D head are fine-tuned, and batch-normalization statistics are frozen. The shared projection maps 2,048 features to 128 dimensions. |
| Score loss | Huber with `delta=0.5` on the predicted GRS standardized using the official training split. Evaluation uses predictions returned to the released GRS scale. |
| Optimizer | Adam with backbone learning rate `1e-5`, head learning rate `1e-4`, zero weight decay, and gradient-norm clipping at 1.0. |
| Batching | One recording per optimizer step. Clip micro-batches of up to 256 with gradients and 40 without. |
| Checkpoint selection | Validation every 2 epochs for up to 200 epochs. Select by strictly improved smoothed validation concordance correlation coefficient (CCC), with smoothing 0.5 and patience of 15 validation checks. |

The Direct Regression preset uses `prediction_mode="absolute_only"`
and `consistency_loss_weight=0.0`. The score and its loss depend on the
target branch. The shared watchdog still computes the reference bank and
exemplar diagnostics in this mode.

The Exemplar-Relative Regression preset uses
`prediction_mode="exemplar_only"` and `use_absolute_branch=False`. The
exemplar-relative head uses four-head cross-attention to predict a
target-minus-reference difference for each of the three references. It adds
the known reference GRS on the standardized scale and combines the three scores
by learned gated aggregation. The runner re-encodes augmented training
references without gradients at the start of each epoch and uses unaugmented
reference features for validation and test.

The Mean Fusion + Consistency preset averages the two heads and adds a
training penalty on their squared difference. The launcher defines the
shared overrides once and lists the settings specific to each preset.

## Fixed-count sampling

[scripts/run_fixed_count.py](scripts/run_fixed_count.py) runs the two
fixed-count GRS models in Paper 2, Sections 2.3.2 and 2.6.2, using
`lasana_osat.experiments.fixed_count` through the shared trainer. Training
references are augmented at fixed clip starts.

### Run a formulation

The fixed-count launcher shares one configuration across two presets.
These examples use the task and seed selections from the saved Balloon
Resection configurations and the earlier exemplar runs.

| Preset | Scoring formulation |
|---|---|
| `direct` (default) | Direct Regression from the target recording |
| `exemplar` | Exemplar-Relative Regression using three training references |

```bash
python scripts/run_fixed_count.py --lasana-root "LASANA_ROOT" --output-root "RESULTS_ROOT/fixed_count" --tasks BalloonResection --seeds 139
python scripts/run_fixed_count.py --preset exemplar --lasana-root "LASANA_ROOT" --output-root "RESULTS_ROOT/fixed_count" --tasks BalloonResection --seeds 139
python scripts/run_fixed_count.py --preset exemplar --lasana-root "LASANA_ROOT" --output-root "RESULTS_ROOT/fixed_count" --tasks PegTransfer CircleCutting --seeds 358
```

On Windows, [scripts/run_fixed_count.ps1](scripts/run_fixed_count.ps1) runs
Direct then Exemplar in sequence and logs each to `log_<preset>.txt` in the
output root (default `D:\Ashar\Majep\LASANA\FixedCount_UnifiedTrainer`).
With no arguments it runs the full Peg Transfer fixed-count experiment
(both presets, seeds 139, 358 and 605):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_fixed_count.ps1
powershell -ExecutionPolicy Bypass -File scripts\run_fixed_count.ps1 -Tasks BalloonResection,PegTransfer,SutureAndKnot -Seeds 139
```

`-Presets`, `-Python`, `-LasanaRoot`, `-OutputRoot` and `-CacheRoot` override
the other defaults.

Use `--preset direct` to select the default explicitly. Existing commands
can still use `--head` as an alias for `--preset`.
Omit `--tasks` and `--seeds` to run all four tasks at seeds 139, 358, and 605
for the selected preset. The launcher writes under `direct/` or `exemplar/`
because the trainer's task-and-seed directory name omits the formulation.
Both heads share the `FrameGridCache_FixedCountResampled` cache under the
dataset root. Use `--frame-cache-root` to put it elsewhere. Start a new
reproduction in a fresh results root. The default `--run-mode auto` resumes
a matching run, preferring the last checkpoint. Use `evaluate` for its best
checkpoint or `restart` for fresh training.

### Sampling and scoring

The trainer calculates K from the official training split, before setting
aside the three reference recordings. It divides the median 2.5-Hz-equivalent
frame count by four and rounds up. Table 1 gives the following budgets.

| Task | Clips per recording (K) | Distinct source frames cached (4K) |
|---|---:|---:|
| Balloon Resection | 128 | 512 |
| Peg Transfer | 86 | 344 |
| Suture & Knot | 145 | 580 |
| Circle Cutting | 116 | 464 |

Each target and reference contributes 4K uniformly spaced native frames,
including both endpoints. Each clip uses four consecutive cached frames.
The trainer divides the 4K − 3 valid starts into K strata and draws one
start per stratum. Training targets draw randomly each epoch. References,
validation, and test use the earlier midpoint when a stratum has two central
starts. Training references receive spatial augmentation at those fixed
starts. Evaluation references use a centre crop.

Both heads predict standardized GRS from video alone. Direct Regression
uses the target branch. Exemplar-Relative Regression aggregates scores
relative to the three highest-scoring training references. The saved Balloon
Resection exemplar run (seed 139) uses four-head cross-attention at width 128,
attentive pooling, and learned gated aggregation. Its training median of 509
frames gives 128 four-frame clips sampled from a 512-frame cache. Both reserve the
same references from target training. The trainer disables fusion, consistency
regularization, and explicit duration input. Clip count is fixed within a
task, while the real-time interval between sampled frames varies by recording.

### Reproduction notes

- **Checkpoint selection.** The stored Balloon Resection Direct run used raw
  validation CCC and also required training CCC to improve. The launcher
  follows Section 2.7 for both heads. The saved Balloon Resection exemplar
  configuration already matches this rule. Validation runs
  every two epochs. The first finite validation CCC initializes the running
  value, and subsequent checks weight the previous value and current CCC
  equally. A strict increase saves a checkpoint. Patience is 15 checks and
  the maximum is 200 epochs. The launcher keeps its sampling and model
  settings on recovery. Both saved runs allowed recovery to import settings
  from the checkpoint. A historical checkpoint still carries its earlier
  weights and selection history.
- **Backbone implementation.** All experiments now share the full-video
  X3D-XS wrapper (classifier, head activation, and head dropout removed).
  Fixed-count and residual results produced before the unified trainer
  (`2026-11-26-lasana-unified-trainer-v1`) used a wrapper that kept
  PyTorchVideo's 0.5 head dropout during training and must be re-run to match
  this code.

## Duration-only baselines

[scripts/run_duration_only.py](scripts/run_duration_only.py) uses
`lasana_osat.duration_baselines` (Section 2.6.1). The only input is the
left-camera recording duration in seconds, read from the video container as
frame count divided by reported frame rate; no frame cache or GPU is needed.
Each task's model is fitted on the official training split (all training
recordings, including the three exemplar references) and evaluated on
train, validation and test. The fits are deterministic, so there are no seeds.

| Method | Model |
|---|---|
| `ols` | `GRS = intercept + slope × duration` (scikit-learn `LinearRegression`); the primary baseline and the model the residual experiment builds on |
| `spline` | Nonlinear sensitivity analysis: cubic spline (3 or 4 knots at training-duration quantiles, linear extrapolation) + ridge (alpha 0.1, 1 or 10). The six candidates are fitted on train; the one with the highest validation CCC is frozen and tested. All four tasks select alpha 0.1, with 3 knots for Balloon Resection and Peg Transfer and 4 for Suture & Knot and Circle Cutting |

```bash
python scripts/run_duration_only.py --method ols --lasana-root "LASANA_ROOT" --output-root "RESULTS_ROOT/duration_only"
python scripts/run_duration_only.py --method spline --lasana-root "LASANA_ROOT" --output-root "RESULTS_ROOT/duration_only"
```

`--tasks` limits the run to some tasks (default: all four). Output:
`<output-root>/<method>/<task>/predictions.csv` (per-recording duration,
GRS and prediction), `<output-root>/<method>/<task>/metrics.json` (fitted
coefficients, train/val/test MAE, Spearman, Pearson, CCC and, for the
spline, every validation candidate with the selected one marked), and
`<output-root>/<method>/summary.csv` with one row per task.

## Duration-plus-video residual assessment

[scripts/run_duration_residual.py](scripts/run_duration_residual.py) uses
`lasana_osat.experiments.duration_residual`. First generate the fixed-count cache above.
The residual trainer reads the cached JPEGs, clip budget, and original
recording duration from that cache and its `metadata.json` files. The
default cache is `FrameGridCache_FixedCountResampled` under the LASANA root.
Use `--frame-cache-root` to select another cache. When several cache versions
exist for a recording, point the launcher to the intended cache tree because
the trainer uses the first matching metadata directory.

The residual launcher shares one configuration across two presets. Direct
Regression is the default, matching the saved residual run.

| Preset | Visual residual prediction |
|---|---|
| `direct` (default) | Direct Regression from the target recording |
| `exemplar` | Exemplar-Relative Regression using three training references |

```bash
python scripts/run_duration_residual.py --lasana-root "LASANA_ROOT" --output-root "RESULTS_ROOT/residual" --tasks BalloonResection --seeds 139
python scripts/run_duration_residual.py --preset exemplar --lasana-root "LASANA_ROOT" --output-root "RESULTS_ROOT/residual" --tasks BalloonResection --seeds 139
```

Use `--preset direct` to select the default explicitly. Existing commands
can still use `--head` as an alias for `--preset`.
Omitting `--tasks` and `--seeds` runs the chosen preset on all four tasks
at seeds 139, 358, and 605. Results go under `direct/` or `exemplar/`
within the supplied output root.

For each task, the trainer fits linear OLS on duration in seconds and
released GRS using all official training recordings. It standardizes the
training residuals and uses them as visual targets. Direct Regression
predicts the residual from the target recording. Exemplar-Relative
Regression predicts differences from three references, adds their
standardized residuals, and combines the predictions by learned gated
aggregation. The references are ranked by released training GRS.
At evaluation, the trainer converts the predicted residual back to GRS
units and adds it to the duration-only prediction.

The launcher follows Paper 2 and the saved Direct configuration by
selecting on unsmoothed validation CCC of reconstructed GRS. Validation
runs every two epochs, with a maximum of 200 epochs and patience of
15 validation checks. The pasted historical launcher set smoothing to
0.9. The saved Balloon Resection run used 128 four-frame clips and
smoothing of 0.0. The launcher uses each task's cache budget and keeps its
configuration during checkpoint recovery.

Training references receive spatial augmentation at deterministic clip
starts, and evaluation references are unaugmented. Earlier residual trainer
copies (`2026-08-15-duration-visual-residual-train-ols-v1`) disabled
training-reference augmentation. The trainer enforces the X3D-XS input
(4-frame clips, 2.5 Hz, 182-pixel crop).
