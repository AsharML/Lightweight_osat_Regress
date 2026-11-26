"""Create journal-styled LASANA Figures 2 to 4 from a reviewed catalogue.

This script performs no directory discovery.  It reads the editable catalogue
created by ``discover_lasana_figure_inputs.py`` and uses only the paths recorded
there.  This separation makes every input auditable and prevents accidental
method substitution when the merged archive contains renamed or duplicate
folders.

Figure 2
    Recording-level absolute-error distributions for full-video absolute and
    exemplar-only regression.  Predictions are first averaged across seeds,
    and the two methods are restricted to shared test recordings.

Figure 3
    A 3 x 3 task-by-evidence matrix for Balloon Resection, Peg Transfer, and
    Suture & Knot.  The rows show the observed duration-score relationship,
    duration-only predictions, and duration-plus-video-residual predictions.
    The residual output should normally contain its matched duration-only
    prediction.  A separately catalogued duration-only file is used only as a
    fallback.

The Figure 2 comparison is additionally accompanied by paired bootstraps written
    to a workbook (``Figure2_paired_bootstrap.xlsx``) giving percentile confidence
    intervals for each method's CCC and for the comparison-minus-reference
    difference.  The workbook holds one sheet for exemplar-only versus direct
    full-video absolute regression, one sheet for mean fusion + consistency versus
    the same direct full-video reference, and a combined sheet carrying both.

Figure 4
    Bland-Altman agreement plots for the same two Figure 2 streams, computed on
    exactly the recordings Figure 2 reports.  Agreement is reported both for
    seed-averaged predictions and as per-seed metrics averaged across seeds.

Examples
--------

    python plot_lasana_figures_2_3.py ^
        --catalogue-csv "D:/Ashar/LASANA_Figure_Inputs/lasana_figure_input_catalogue.csv" ^
        --output-dir "D:/Ashar/LASANA_Paper_Figures"

    python plot_lasana_figures_2_3.py --demo --output-dir demo_figures

Demo exports are visibly labelled and must not be reported as study results.
"""

from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mpl_colors
from matplotlib import patheffects as mpl_patheffects
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Manuscript visual system
# ---------------------------------------------------------------------------

# One sans-serif font across all manuscript figures (Arial; metric-compatible
# fallbacks keep the layout identical where Arial is not installed).
FIGURE_SANS_FONTS = ["Arial", "Liberation Sans", "Helvetica", "Nimbus Sans", "DejaVu Sans"]
FIGURE_SERIF_FONTS = [
    "Times New Roman",
    "Times",
    "Nimbus Roman",
    "Liberation Serif",
    "DejaVu Serif",
]

FONT_SIZE = 11 + 2
FONT_TITLE = 13.5 + 2
FONT_LABEL = 11.5 + 2
FONT_TICK = 11 + 2
FONT_LEGEND = 11 + 2
FONT_SMALL = 11 + 2
FONT_PANEL = 15.5 + 2

COLORS = {
    "Absolute regression": "#0072B2",
    # One colour per formulation, matching Figure 1 (Okabe-Ito palette).
    "Exemplar only": "#009E73",
    "Mean fusion + consistency": "#E69F00",
    "Duration only": "#7A7A7A",
    "Duration + video residual": "#CC79A7",
    "Structure": "#C8C8C8",
    "Text": "#222222",
    "Muted": "#5A5A5A",
}

TASK_COLORS = {
    "Balloon Resection": "#0072B2",
    "Peg Transfer": "#009E73",
    "Suture & Knot": "#D55E00",
    "Circle Cutting": "#7A5195",
}

TASK_ORDER = [
    "Balloon Resection",
    "Peg Transfer",
    "Suture & Knot",
    "Circle Cutting",
]

TASK_ALIASES = {
    "balloonresection": "Balloon Resection",
    "balloon": "Balloon Resection",
    "pegtransfer": "Peg Transfer",
    "peg": "Peg Transfer",
    "sutureandknot": "Suture & Knot",
    "sutureknot": "Suture & Knot",
    "suturingandknot": "Suture & Knot",
    "suture": "Suture & Knot",
    "circlecutting": "Circle Cutting",
    "circle": "Circle Cutting",
}




ROLE_LABELS = {
    "absolute_full": "Absolute regression",
    "exemplar_full": "Exemplar only",
    "absolute_fixed_count": "Absolute regression",
    "exemplar_fixed_count": "Exemplar only",
    "duration_residual_absolute": "Duration + video residual",
    "duration_residual_exemplar": "Duration + video residual",
    "duration_only_external": "Duration only",
    "absolute_control": "Absolute, duration-controlled",
    "exemplar_control": "Exemplar, duration-controlled",
    "fusion_consistency_full": "Mean fusion + consistency",
    "mean_fusion": "Mean fusion + consistency",
    "mean_fusion_consistency": "Mean fusion + consistency",
    "fusion_full": "Mean fusion + consistency",
}

# Catalogue ``input_role`` spellings accepted for the mean fusion + consistency
# stream, in preference order.  The first spelling actually present in the
# reviewed catalogue is the one loaded, so no catalogue column or file-naming
# convention has to change.
MEAN_FUSION_ROLES = (
    "fusion_consistency_full",
    "mean_fusion",
    "mean_fusion_consistency",
    "fusion_full",
)

COMPARISON_LABELS = {
    "duration_residual_absolute": "Duration + video residual (absolute)",
    "duration_residual_exemplar": "Duration + video residual (exemplar)",
}
FIGURE3_RESIDUAL_ROLES = ("duration_residual_absolute", "duration_residual_exemplar")
# Task order for every figure comes from TASK_ORDER; Figure 3 omits Circle Cutting.
FIGURE3_EXCLUDED_TASKS = ("Circle Cutting",)
FIGURE3_TASKS = tuple(task for task in TASK_ORDER if task not in FIGURE3_EXCLUDED_TASKS)
POOLED_EXCLUDED_TASKS = ("Circle Cutting",)

DURATION_CONTROL_COMPARISONS = (
    "absolute_full:absolute_control",
    "exemplar_full:exemplar_control",
    "absolute_control:exemplar_control",
    "duration_only_external:duration_residual_absolute",
)

# Duration-only predictions for Figure 3 and the duration-residual bootstrap are
# always re-read from the catalogue's ``duration_only_external`` files, replacing
# any duration_prediction values stored in the residual-run outputs. The recording
# durations used for Figure 3's duration bars are taken from the same files
# (``duration_seconds``), matched by task and recording ID. Set to False to
# restore the previous behaviour (stored values first, catalogue as fallback).
FORCE_CATALOGUE_DURATION_BASELINE = True


def apply_journal_style() -> None:
    """Match the restrained typography and export system used by Blueprint."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": FIGURE_SANS_FONTS,
            # Italic symbols (rho, n) typed in the same sans font, as in the
            # equation editor.
            "mathtext.fontset": "custom",
            "mathtext.rm": "sans",
            "mathtext.it": "sans:italic",
            "mathtext.bf": "sans:bold",
            "mathtext.sf": "sans",
            "mathtext.cal": "sans",
            "mathtext.tt": "monospace",
            "axes.unicode_minus": True,
            "font.size": FONT_SIZE,
            "axes.titlesize": FONT_TITLE,
            "axes.labelsize": FONT_LABEL,
            "xtick.labelsize": FONT_TICK,
            "ytick.labelsize": FONT_TICK,
            "legend.fontsize": FONT_LEGEND,
            "axes.linewidth": 0.8,
            "axes.grid": False,
            "lines.linewidth": 1.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": 600,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "legend.frameon": False,
            "legend.fancybox": False,
            "legend.borderpad": 0.0,
            "legend.labelspacing": 0.3,
            "legend.handlelength": 1.6,
        }
    )


def style_axes(ax: plt.Axes, *, left: bool = True, bottom: bool = True) -> None:
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    for name in ("left", "bottom"):
        ax.spines[name].set_color(COLORS["Structure"])
        ax.spines[name].set_linewidth(0.8)
    ax.tick_params(
        axis="both",
        colors="#333333",
        width=0.8,
        length=3.5,
        labelsize=FONT_TICK,
    )


# One panel-letter style for every figure: plain bold A, B, C ...
PANEL_LETTER_PARENTHESES = False


def panel_letter(index: int) -> str:
    letter = chr(ord("A") + int(index))
    return f"({letter})" if PANEL_LETTER_PARENTHESES else letter


def panel_label(ax: plt.Axes, label: str, x: float = -0.13, y: float = 1.055) -> None:
    bare = label.strip("()")
    shown = f"({bare})" if PANEL_LETTER_PARENTHESES else bare
    ax.text(
        x,
        y,
        shown,
        transform=ax.transAxes,
        fontsize=FONT_PANEL,
        fontweight="bold",
        ha="left",
        va="top",
        color=COLORS["Text"],
        clip_on=False,
    )


def save_figure(
    fig: plt.Figure, output_base: Path, *, bbox_inches: Optional[str] = "tight"
) -> None:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    for suffix, file_format, options in (
        (".png", "png", {"dpi": 600}),
        (".pdf", "pdf", {}),
        (".svg", "svg", {}),
    ):
        final_path = output_base.with_suffix(suffix)
        temporary_path = final_path.with_name(final_path.name + ".tmp")
        fig.savefig(
            temporary_path,
            format=file_format,
            bbox_inches=bbox_inches,
            facecolor="white",
            **options,
        )
        if not temporary_path.exists() or temporary_path.stat().st_size < 100:
            raise OSError(f"Incomplete export: {temporary_path}")
        temporary_path.replace(final_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Catalogue and prediction readers
# ---------------------------------------------------------------------------


def _key(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def canonical_task(value: object) -> str:
    key = _key(value)
    for alias, task in sorted(TASK_ALIASES.items(), key=lambda item: len(item[0]), reverse=True):
        if alias in key:
            return task
    return str(value).strip()


def resolve_column(
    frame: pd.DataFrame,
    candidates: Sequence[str],
    *,
    required: bool = True,
) -> Optional[str]:
    lookup = {_key(column): column for column in frame.columns}
    for candidate in candidates:
        if _key(candidate) in lookup:
            return lookup[_key(candidate)]
    if required:
        raise ValueError(
            f"None of {list(candidates)} was found. Available columns: {list(frame.columns)}"
        )
    return None


def extract_seed(*values: object) -> object:
    for value in values:
        if value is None or (isinstance(value, float) and not np.isfinite(value)):
            continue
        if isinstance(value, (int, np.integer)):
            return int(value)
        text = str(value).strip()
        match = re.search(r"(?:seed|(?<![a-z])s)[_-]?(\d+)", text, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
        if text.isdigit():
            return int(text)
    return "unknown"


def canonical_baseline_type(value: object) -> str:
    key = _key(value)
    if "ridgecv" in key:
        return "RidgeCV"
    if "ridge" in key:
        return "Ridge"
    if "ols" in key or "linearregression" in key:
        return "OLS"
    return "Unknown"


def read_catalogue(path: Path) -> pd.DataFrame:
    """Read the reviewed catalogue from CSV, TSV, or a single-sheet workbook."""
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls", ".xlsm"}:
        sheets = pd.read_excel(path, sheet_name=None, dtype=str)
        if len(sheets) != 1:
            raise ValueError(
                f"The catalogue workbook has {len(sheets)} sheets; it must have exactly "
                "one. Delete or merge the extras."
            )
        frame = next(iter(sheets.values())).fillna("")
    elif suffix == ".tsv":
        frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    else:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"input_role", "task", "seed", "run_directory", "predictions_file"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Catalogue is missing columns: {missing}")
    for optional in ("status", "baseline_type", "config_file", "notes"):
        if optional not in frame.columns:
            frame[optional] = ""
    frame["task"] = frame["task"].map(canonical_task)
    return frame


def _catalogue_path(value: object, catalogue_directory: Path) -> Optional[Path]:
    text = str(value).strip()
    if not text:
        return None
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = catalogue_directory / path
    return path


def resolve_predictions_path(row: Mapping[str, object], catalogue_directory: Path) -> Optional[Path]:
    explicit = _catalogue_path(row.get("predictions_file", ""), catalogue_directory)
    if explicit is not None:
        if explicit.is_file():
            return explicit
        if explicit.is_dir():
            for filename in ("predictions_test.csv", "predictions.csv", "test_predictions.csv"):
                candidate = explicit / filename
                if candidate.is_file():
                    return candidate

    run_directory = _catalogue_path(row.get("run_directory", ""), catalogue_directory)
    if run_directory is not None and run_directory.is_dir():
        for filename in ("predictions_test.csv", "predictions.csv", "test_predictions.csv"):
            candidate = run_directory / filename
            if candidate.is_file():
                return candidate

    # Fallback for folders holding one file per task, e.g.
    # BalloonResection_DurSpline_Official_<timestamp>_predictions.csv.
    requested_task = canonical_task(row.get("task", ""))
    for directory in (explicit, run_directory):
        if directory is None or not directory.is_dir():
            continue
        matches = sorted(
            (
                candidate
                for candidate in directory.glob("*predictions.csv")
                if canonical_task(candidate.name.split("_")[0]) == requested_task
            ),
            key=lambda candidate: candidate.stat().st_mtime,
        )
        if matches:
            if len(matches) > 1:
                warnings.warn(
                    f"{len(matches)} {requested_task} prediction files in {directory}; "
                    f"using the most recent: {matches[-1].name}"
                )
            return matches[-1]
    return None


def _read_sheets(path: Path) -> list[tuple[str, pd.DataFrame]]:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        sheets = pd.read_excel(path, sheet_name=None)
        return [(str(name), frame) for name, frame in sheets.items()]
    if suffix == ".tsv":
        return [(path.stem, pd.read_csv(path, sep="\t"))]
    if suffix == ".csv":
        return [(path.stem, pd.read_csv(path))]
    raise ValueError(f"Unsupported input type: {path}")


def _filter_test_rows(frame: pd.DataFrame) -> pd.DataFrame:
    split_column = resolve_column(
        frame,
        ["evaluation_split", "split", "dataset_split", "partition"],
        required=False,
    )
    if split_column is None:
        return frame
    split = frame[split_column].astype(str).str.strip().str.lower()
    test_mask = split.str.contains("test", na=False)
    # predictions_test.csv occasionally retains an internal ``split`` field
    # whose values are nonstandard.  Only filter when recognizable test rows
    # are actually present.
    return frame.loc[test_mask].copy() if test_mask.any() else frame


def _standard_prediction_frame(
    source: pd.DataFrame,
    *,
    catalogue_row: Mapping[str, object],
    source_path: Path,
    role: str,
) -> pd.DataFrame:
    frame = _filter_test_rows(source.copy())
    id_column = resolve_column(
        frame,
        ["recording_id", "video_id", "record_id", "filename", "video", "id"],
    )
    target_column = resolve_column(
        frame,
        ["target", "target_grs", "actual_grs", "actual_score", "raw_target", "y_true", "grs"],
    )
    if role == "duration_residual_absolute":
        prediction_column = resolve_column(
            frame,
            [
                "absolute_final_prediction",
                "prediction",
                "final_prediction",
                "predicted_grs",
                "pred_raw",
                "y_pred",
            ],
        )
    elif role == "duration_residual_exemplar":
        prediction_column = resolve_column(
            frame,
            [
                "exemplar_final_prediction",
                "prediction",
                "final_prediction",
                "predicted_grs",
                "pred_raw",
                "y_pred",
            ],
        )
    else:
        prediction_column = resolve_column(
            frame,
            ["prediction", "final_prediction", "predicted_grs", "pred_raw", "y_pred"],
        )

    task_column = resolve_column(frame, ["task", "task_name"], required=False)
    seed_column = resolve_column(frame, ["seed", "run_seed", "random_seed"], required=False)
    duration_column = resolve_column(
        frame,
        ["duration_seconds", "duration_sec", "duration_s", "recording_duration", "duration"],
        required=False,
    )
    duration_prediction_column = resolve_column(
        frame,
        [
            "duration_only_prediction",
            "duration_prediction",
            "duration_pred",
            "ridgecv_prediction",
            "ridge_prediction",
            "ols_prediction",
        ],
        required=False,
    )

    output = pd.DataFrame(
        {
            "Task": (
                frame[task_column].map(canonical_task)
                if task_column is not None
                else canonical_task(catalogue_row.get("task", ""))
            ),
            "Recording": frame[id_column].astype(str),
            "Target": pd.to_numeric(frame[target_column], errors="coerce"),
            "Prediction": pd.to_numeric(frame[prediction_column], errors="coerce"),
            "Seed": (
                frame[seed_column].map(extract_seed)
                if seed_column is not None
                else extract_seed(catalogue_row.get("seed"), source_path)
            ),
        }
    )
    if duration_column is not None:
        output["Duration"] = pd.to_numeric(frame[duration_column], errors="coerce")
    if duration_prediction_column is not None:
        output["DurationPrediction"] = pd.to_numeric(
            frame[duration_prediction_column], errors="coerce"
        )
    output["Role"] = role
    output["Method"] = ROLE_LABELS[role]
    output["Source"] = str(source_path)
    output["BaselineType"] = canonical_baseline_type(
        catalogue_row.get("baseline_type", source_path)
    )
    requested_task = canonical_task(catalogue_row.get("task", ""))
    output = output[output["Task"] == requested_task]
    return output.dropna(subset=["Task", "Recording", "Target", "Prediction"])


def load_run_role(
    catalogue: pd.DataFrame,
    catalogue_path: Path,
    role: str,
) -> tuple[pd.DataFrame, list[str]]:
    rows = catalogue[catalogue["input_role"] == role]
    frames: list[pd.DataFrame] = []
    missing: list[str] = []
    seen_files: set[tuple[str, str, str]] = set()
    for _, row in rows.iterrows():
        path = resolve_predictions_path(row, catalogue_path.parent)
        label = f"{row['task']} / seed {row['seed']}"
        if path is None:
            missing.append(label)
            continue
        deduplication_key = (str(path.resolve()), str(row["task"]), str(row["seed"]))
        if deduplication_key in seen_files:
            continue
        seen_files.add(deduplication_key)
        try:
            sheets = _read_sheets(path)
            if len(sheets) != 1:
                raise ValueError("Run-level prediction inputs must contain one sheet/table.")
            frames.append(
                _standard_prediction_frame(
                    sheets[0][1],
                    catalogue_row=row,
                    source_path=path,
                    role=role,
                )
            )
        except Exception as error:
            raise ValueError(f"Could not load {label} from {path}: {error}") from error
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return combined, missing


def _prediction_columns(frame: pd.DataFrame) -> list[str]:
    columns = []
    for column in frame.columns:
        key = _key(column)
        if "residual" in key or "normalized" in key:
            continue
        if any(token in key for token in ("prediction", "predicted", "ypred")):
            columns.append(column)
    return columns


def _baseline_rows_from_sheet(
    frame: pd.DataFrame,
    *,
    source_path: Path,
    sheet_name: str,
    catalogue_row: Mapping[str, object],
) -> pd.DataFrame:
    frame = _filter_test_rows(frame.copy())
    id_column = resolve_column(
        frame,
        ["recording_id", "video_id", "record_id", "filename", "video", "id"],
    )
    target_column = resolve_column(
        frame,
        ["target", "target_grs", "actual_grs", "actual_score", "raw_target", "y_true", "grs"],
        required=False,
    )
    duration_column = resolve_column(
        frame,
        ["duration_seconds", "duration_sec", "duration_s", "recording_duration", "duration"],
        required=False,
    )
    task_column = resolve_column(frame, ["task", "task_name"], required=False)
    seed_column = resolve_column(frame, ["seed", "run_seed", "random_seed"], required=False)
    prediction_columns = _prediction_columns(frame)
    if not prediction_columns:
        return pd.DataFrame()

    requested_task = canonical_task(catalogue_row.get("task", ""))
    outputs: list[pd.DataFrame] = []
    direct_prediction = resolve_column(
        frame,
        [
            "duration_only_prediction",
            "duration_prediction",
            "ridgecv_prediction",
            "ridge_prediction",
            "ols_prediction",
            "prediction",
            "y_pred",
        ],
        required=False,
    )
    if direct_prediction is not None and seed_column is not None:
        prediction_columns = [direct_prediction]

    for prediction_column in prediction_columns:
        seed = (
            frame[seed_column].map(extract_seed)
            if seed_column is not None
            else extract_seed(prediction_column, sheet_name, source_path)
        )
        output = pd.DataFrame(
            {
                "Task": (
                    frame[task_column].map(canonical_task)
                    if task_column is not None
                    else requested_task
                ),
                "Recording": frame[id_column].astype(str),
                "DurationPrediction": pd.to_numeric(frame[prediction_column], errors="coerce"),
                "Seed": seed,
            }
        )
        if target_column is not None:
            output["Target"] = pd.to_numeric(frame[target_column], errors="coerce")
        if duration_column is not None:
            output["Duration"] = pd.to_numeric(frame[duration_column], errors="coerce")
        output["Source"] = str(source_path)
        output["BaselineType"] = canonical_baseline_type(
            catalogue_row.get("baseline_type", source_path)
        )
        output = output[output["Task"] == requested_task]
        outputs.append(output.dropna(subset=["Recording", "DurationPrediction"]))
    return pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame()


def load_external_duration_baselines(
    catalogue: pd.DataFrame,
    catalogue_path: Path,
) -> pd.DataFrame:
    rows = catalogue[catalogue["input_role"] == "duration_only_external"]
    frames: list[pd.DataFrame] = []
    seen: set[tuple[str, str]] = set()
    for _, row in rows.iterrows():
        path = resolve_predictions_path(row, catalogue_path.parent)
        if path is None:
            continue
        key = (str(path.resolve()), str(row["task"]))
        if key in seen:
            continue
        seen.add(key)
        for sheet_name, sheet in _read_sheets(path):
            parsed = _baseline_rows_from_sheet(
                sheet,
                source_path=path,
                sheet_name=sheet_name,
                catalogue_row=row,
            )
            if not parsed.empty:
                frames.append(parsed)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------------------
# Figure 2: recording-level absolute versus exemplar error distributions
# ---------------------------------------------------------------------------


def _ensemble_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    """Average predictions across seeds while retaining one target per recording."""
    if frame.empty:
        return pd.DataFrame(
            columns=["Task", "Recording", "Target", "Prediction", "SeedCount"]
        )
    target_spread = frame.groupby(["Task", "Recording"])["Target"].agg(
        lambda values: float(np.nanmax(values) - np.nanmin(values))
    )
    if (target_spread > 1e-5).any():
        warnings.warn("Some recording targets differ across seeds; the median is used.")
    return frame.groupby(["Task", "Recording"], as_index=False).agg(
        Target=("Target", "median"),
        Prediction=("Prediction", "mean"),
        SeedCount=("Seed", lambda values: int(pd.Series(values).astype(str).nunique())),
    )


def build_figure2_data(
    absolute: pd.DataFrame,
    exemplar: pd.DataFrame,
) -> pd.DataFrame:
    """Build paired, long-form absolute errors on shared test recordings."""
    absolute_ensemble = _ensemble_predictions(absolute).rename(
        columns={
            "Target": "AbsoluteTarget",
            "Prediction": "AbsolutePrediction",
            "SeedCount": "AbsoluteSeedCount",
        }
    )
    exemplar_ensemble = _ensemble_predictions(exemplar).rename(
        columns={
            "Target": "ExemplarTarget",
            "Prediction": "ExemplarPrediction",
            "SeedCount": "ExemplarSeedCount",
        }
    )
    if absolute_ensemble.empty or exemplar_ensemble.empty:
        raise ValueError("Figure 2 requires both full-video absolute and exemplar runs.")
    paired = absolute_ensemble.merge(
        exemplar_ensemble,
        on=["Task", "Recording"],
        how="inner",
    )
    if paired.empty:
        raise ValueError(
            "No recording identifiers were shared by the absolute and exemplar runs."
        )
    target_difference = np.abs(paired["AbsoluteTarget"] - paired["ExemplarTarget"])
    if (target_difference > 1e-5).any():
        warnings.warn("Target-mismatched recording pairs were removed from Figure 2.")
        paired = paired[target_difference <= 1e-5].copy()

    common = paired[["Task", "Recording"]].copy()
    absolute_rows = common.assign(
        Target=paired["AbsoluteTarget"].to_numpy(),
        Prediction=paired["AbsolutePrediction"].to_numpy(),
        AbsoluteError=np.abs(
            paired["AbsoluteTarget"].to_numpy()
            - paired["AbsolutePrediction"].to_numpy()
        ),
        Method="Absolute regression",
        SeedCount=paired["AbsoluteSeedCount"].to_numpy(),
    )
    exemplar_rows = common.assign(
        Target=paired["ExemplarTarget"].to_numpy(),
        Prediction=paired["ExemplarPrediction"].to_numpy(),
        AbsoluteError=np.abs(
            paired["ExemplarTarget"].to_numpy()
            - paired["ExemplarPrediction"].to_numpy()
        ),
        Method="Exemplar only",
        SeedCount=paired["ExemplarSeedCount"].to_numpy(),
    )
    return pd.concat([absolute_rows, exemplar_rows], ignore_index=True)


def build_paired_comparison(
    reference: pd.DataFrame,
    comparison: pd.DataFrame,
    *,
    reference_label: str,
    comparison_label: str,
) -> pd.DataFrame:
    """Pair two roles on shared test recordings, as :func:`build_figure2_data` does.

    Returns the same long-form shape Figure 2 uses, so the paired bootstrap can be
    applied to any two runs rather than only to absolute versus exemplar.
    """
    if reference_label == comparison_label:
        raise ValueError("A paired comparison needs two distinct method labels.")
    reference_ensemble = _ensemble_predictions(reference).rename(
        columns={
            "Target": "ReferenceTarget",
            "Prediction": "ReferencePrediction",
            "SeedCount": "ReferenceSeedCount",
        }
    )
    comparison_ensemble = _ensemble_predictions(comparison).rename(
        columns={
            "Target": "ComparisonTarget",
            "Prediction": "ComparisonPrediction",
            "SeedCount": "ComparisonSeedCount",
        }
    )
    if reference_ensemble.empty or comparison_ensemble.empty:
        raise ValueError(
            f"No usable runs for {reference_label!r} or {comparison_label!r}."
        )
    paired = reference_ensemble.merge(
        comparison_ensemble, on=["Task", "Recording"], how="inner"
    )
    if paired.empty:
        raise ValueError(
            f"{reference_label!r} and {comparison_label!r} share no recording "
            "identifiers, so they cannot be compared pairwise."
        )
    target_difference = np.abs(paired["ReferenceTarget"] - paired["ComparisonTarget"])
    if (target_difference > 1e-5).any():
        warnings.warn(
            f"Target-mismatched recordings were removed from the "
            f"{reference_label} versus {comparison_label} comparison."
        )
        paired = paired[target_difference <= 1e-5].copy()
    if paired.empty:
        raise ValueError("No target-consistent recordings remain for the comparison.")

    common = paired[["Task", "Recording"]].copy()
    frames = []
    for label, target_column, prediction_column, seed_column in (
        (reference_label, "ReferenceTarget", "ReferencePrediction", "ReferenceSeedCount"),
        (
            comparison_label,
            "ComparisonTarget",
            "ComparisonPrediction",
            "ComparisonSeedCount",
        ),
    ):
        target_values = paired[target_column].to_numpy()
        prediction_values = paired[prediction_column].to_numpy()
        frames.append(
            common.assign(
                Target=target_values,
                Prediction=prediction_values,
                AbsoluteError=np.abs(target_values - prediction_values),
                Method=label,
                SeedCount=paired[seed_column].to_numpy(),
            )
        )
    return pd.concat(frames, ignore_index=True)


def figure2_summary(data: pd.DataFrame) -> pd.DataFrame:
    return data.groupby(["Task", "Method"], as_index=False).agg(
        Recordings=("AbsoluteError", "count"),
        Mean_absolute_error=("AbsoluteError", "mean"),
        Median_absolute_error=("AbsoluteError", "median"),
        Q1=("AbsoluteError", lambda values: float(np.quantile(values, 0.25))),
        Q3=("AbsoluteError", lambda values: float(np.quantile(values, 0.75))),
        Seed_count_min=("SeedCount", "min"),
        Seed_count_max=("SeedCount", "max"),
    )


BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20260904
BOOTSTRAP_CHUNK = 2000


def _ccc_along_rows(target: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Row-wise concordance correlation, matching the scalar helper exactly."""
    target_mean = target.mean(axis=1, keepdims=True)
    prediction_mean = prediction.mean(axis=1, keepdims=True)
    target_deviation = target - target_mean
    prediction_deviation = prediction - prediction_mean
    target_variance = np.mean(target_deviation * target_deviation, axis=1)
    prediction_variance = np.mean(prediction_deviation * prediction_deviation, axis=1)
    covariance = np.mean(target_deviation * prediction_deviation, axis=1)
    denominator = (
        target_variance
        + prediction_variance
        + (target_mean[:, 0] - prediction_mean[:, 0]) ** 2
    )
    coefficient = np.full(denominator.shape, np.nan, dtype=float)
    usable = denominator > 0
    coefficient[usable] = 2.0 * covariance[usable] / denominator[usable]
    return coefficient


def _stratified_indices(
    generator: np.random.Generator,
    group_sizes: Sequence[int],
    group_offsets: Sequence[int],
    count: int,
) -> np.ndarray:
    """A ``(count, n)`` index matrix resampled with replacement inside each group."""
    blocks = [
        offset + generator.integers(0, size, size=(count, size))
        for size, offset in zip(group_sizes, group_offsets)
        if size > 0
    ]
    if not blocks:
        raise ValueError("Bootstrap resampling requires at least one non-empty group.")
    return np.concatenate(blocks, axis=1)


def paired_bootstrap_ccc(
    data: pd.DataFrame,
    *,
    reference_method: str = "Absolute regression",
    comparison_method: str = "Exemplar only",
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    confidence: float = 0.95,
    chunk_size: int = BOOTSTRAP_CHUNK,
    pooled_exclusions: Sequence[str] = (),
) -> pd.DataFrame:
    """Paired bootstrap confidence intervals for absolute versus exemplar regression.

    Deltas are ``comparison`` minus ``reference``.  Recordings are resampled with
    replacement and both methods are re-evaluated on the *same* resample, so the
    interval on the difference reflects the paired design rather than two
    independent intervals.  Per-task scopes resample
    recordings directly; the pooled scope resamples within task, which holds the
    task composition of the test set fixed instead of letting it vary from draw to
    draw.  ``pooled_exclusions`` drops named tasks from the pooled scope only; their
    per-task rows are still reported.  Intervals are percentile intervals over the resampled statistics, while
    the reported point estimates come from the observed data.
    """
    if resamples < 2:
        raise ValueError("Paired bootstrap requires at least two resamples.")
    if not 0.0 < confidence < 1.0:
        raise ValueError("Bootstrap confidence must lie strictly between 0 and 1.")

    wide = data.pivot_table(
        index=["Task", "Recording"],
        columns="Method",
        values=["Target", "Prediction"],
        aggfunc="first",
    )
    required = [
        ("Target", reference_method),
        ("Prediction", reference_method),
        ("Prediction", comparison_method),
    ]
    missing = [column for column in required if column not in wide.columns]
    if missing:
        raise ValueError(
            f"The paired bootstrap needs {reference_method!r} and "
            f"{comparison_method!r} rows for the same recordings; the supplied "
            "comparison data is incomplete."
        )
    wide = wide.dropna(subset=required).reset_index().sort_values(["Task", "Recording"])
    if wide.empty:
        raise ValueError("No paired recordings remain for the bootstrap.")

    tasks = [task for task in TASK_ORDER if task in set(wide["Task"])]
    tasks.extend(sorted(set(wide["Task"]).difference(TASK_ORDER)))
    lower_percentile = 100.0 * (1.0 - confidence) / 2.0
    upper_percentile = 100.0 - lower_percentile

    excluded = {canonical_task(task) for task in pooled_exclusions}
    unknown = excluded.difference(set(wide["Task"]))
    if unknown:
        warnings.warn(
            "Pooled exclusions name tasks that are not in this comparison: "
            f"{', '.join(sorted(unknown))}"
        )
    pooled_tasks = [task for task in tasks if task not in excluded]
    if excluded and not pooled_tasks:
        raise ValueError("Every task was excluded from the pooled scope.")

    rows: list[dict[str, object]] = []
    for scope_task, scope in [(task, "per_task") for task in tasks] + [
        (POOLED_TASK_LABEL, "pooled")
    ]:
        subset = (
            wide[wide["Task"].isin(pooled_tasks)]
            if scope == "pooled"
            else wide[wide["Task"] == scope_task]
        )
        subset = subset.sort_values(["Task", "Recording"])
        count = int(len(subset))
        if count < MINIMUM_AGREEMENT_RECORDINGS:
            warnings.warn(
                f"Skipping the paired bootstrap for {scope_task}: only {count} "
                "paired recordings."
            )
            continue

        target = subset[("Target", reference_method)].to_numpy(dtype=float)
        absolute = subset[("Prediction", reference_method)].to_numpy(dtype=float)
        exemplar = subset[("Prediction", comparison_method)].to_numpy(dtype=float)

        if scope == "pooled":
            sizes = [int((subset["Task"] == task).sum()) for task in pooled_tasks]
            offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(int)
            resampling = "within_task_stratified"
        else:
            sizes, offsets, resampling = [count], [0], "recording_level"

        generator = np.random.default_rng(seed)
        absolute_draws: list[np.ndarray] = []
        exemplar_draws: list[np.ndarray] = []
        absolute_error_draws: list[np.ndarray] = []
        exemplar_error_draws: list[np.ndarray] = []
        remaining = int(resamples)
        while remaining > 0:
            block = min(chunk_size, remaining)
            indices = _stratified_indices(generator, sizes, offsets, block)
            drawn_target = target[indices]
            drawn_absolute = absolute[indices]
            drawn_exemplar = exemplar[indices]
            absolute_draws.append(_ccc_along_rows(drawn_target, drawn_absolute))
            exemplar_draws.append(_ccc_along_rows(drawn_target, drawn_exemplar))
            absolute_error_draws.append(
                np.abs(drawn_target - drawn_absolute).mean(axis=1)
            )
            exemplar_error_draws.append(
                np.abs(drawn_target - drawn_exemplar).mean(axis=1)
            )
            remaining -= block

        absolute_ccc = np.concatenate(absolute_draws)
        exemplar_ccc = np.concatenate(exemplar_draws)
        delta_ccc = exemplar_ccc - absolute_ccc
        delta_error = np.concatenate(exemplar_error_draws) - np.concatenate(
            absolute_error_draws
        )

        finite = np.isfinite(delta_ccc)
        valid = int(finite.sum())
        if valid < 2:
            warnings.warn(
                f"The paired bootstrap for {scope_task} produced no usable resamples."
            )
            continue
        if valid < resamples:
            warnings.warn(
                f"{resamples - valid} of {resamples} bootstrap resamples for "
                f"{scope_task} were degenerate and were dropped."
            )
        delta_finite = delta_ccc[finite]
        below = float(np.mean(delta_finite <= 0.0))
        above = float(np.mean(delta_finite >= 0.0))
        p_value = min(1.0, 2.0 * min(below, above))
        p_value = max(p_value, 1.0 / valid)

        observed_absolute = concordance_correlation_coefficient(target, absolute)
        observed_exemplar = concordance_correlation_coefficient(target, exemplar)
        rows.append(
            {
                "Task": scope_task,
                "Scope": scope,
                "Reference_method": reference_method,
                "Comparison_method": comparison_method,
                "Pooled_excluded_tasks": (
                    "; ".join(sorted(excluded)) if scope == "pooled" and excluded else ""
                ),
                "Resampling": resampling,
                "N_recordings": count,
                "Resamples": int(resamples),
                "Valid_resamples": valid,
                "Bootstrap_seed": int(seed),
                "Confidence": confidence,
                "CCC_reference": observed_absolute,
                "CCC_reference_CI_low": float(
                    np.nanpercentile(absolute_ccc, lower_percentile)
                ),
                "CCC_reference_CI_high": float(
                    np.nanpercentile(absolute_ccc, upper_percentile)
                ),
                "CCC_comparison": observed_exemplar,
                "CCC_comparison_CI_low": float(
                    np.nanpercentile(exemplar_ccc, lower_percentile)
                ),
                "CCC_comparison_CI_high": float(
                    np.nanpercentile(exemplar_ccc, upper_percentile)
                ),
                "Delta_CCC": observed_exemplar - observed_absolute,
                "Delta_CCC_CI_low": float(
                    np.percentile(delta_finite, lower_percentile)
                ),
                "Delta_CCC_CI_high": float(
                    np.percentile(delta_finite, upper_percentile)
                ),
                "Delta_CCC_bootstrap_SE": float(delta_finite.std(ddof=1)),
                "Delta_CCC_p_two_sided": p_value,
                "Fraction_favouring_comparison": float(np.mean(delta_finite > 0.0)),
                "Delta_MAE": float(
                    np.mean(np.abs(target - exemplar)) - np.mean(np.abs(target - absolute))
                ),
                "Delta_MAE_CI_low": float(np.percentile(delta_error, lower_percentile)),
                "Delta_MAE_CI_high": float(np.percentile(delta_error, upper_percentile)),
            }
        )
    if not rows:
        raise ValueError("The paired bootstrap produced no usable scopes.")
    return pd.DataFrame(rows)


def build_figure3_comparison(figure3_data: pd.DataFrame) -> pd.DataFrame:
    """Reshape :func:`build_figure3_data` output into the paired long form.

    Reusing Figure 3's own frame means the bootstrap sees exactly the recordings,
    the attached external baseline, and the across-seed averaging that Figure 3
    plots, so the resampled CCCs are intervals around the numbers already printed
    on that figure rather than around a separately assembled set.
    """
    required = {"Task", "Recording", "Target", "DurationOnlyPrediction", "ResidualFinalPrediction"}
    missing = sorted(required.difference(figure3_data.columns))
    if missing:
        raise ValueError(f"Figure 3 comparison data is missing columns: {missing}")
    common = figure3_data[["Task", "Recording"]].copy()
    seed_count = (
        figure3_data["SeedCount"].to_numpy()
        if "SeedCount" in figure3_data.columns
        else np.ones(len(figure3_data), dtype=int)
    )
    frames = []
    for label, column in (
        ("Duration only", "DurationOnlyPrediction"),
        ("Duration + video residual (absolute)", "ResidualFinalPrediction"),
    ):
        target = figure3_data["Target"].to_numpy(dtype=float)
        prediction = figure3_data[column].to_numpy(dtype=float)
        frames.append(
            common.assign(
                Target=target,
                Prediction=prediction,
                AbsoluteError=np.abs(target - prediction),
                Method=label,
                SeedCount=seed_count,
            )
        )
    return pd.concat(frames, ignore_index=True)


def _parse_comparison(spec: str) -> tuple[str, str]:
    parts = [part.strip() for part in str(spec).split(":")]
    if len(parts) != 2 or not all(parts):
        raise ValueError(
            f"Comparison {spec!r} must be written as reference_role:comparison_role."
        )
    for role in parts:
        if role not in ROLE_LABELS:
            raise ValueError(
                f"Unknown input_role {role!r}. Known roles: "
                f"{', '.join(sorted(ROLE_LABELS))}."
            )
    return parts[0], parts[1]


def run_duration_control_bootstrap(
    catalogue: pd.DataFrame,
    catalogue_path: Path,
    output_path: Path,
    *,
    comparisons: Sequence[str] = DURATION_CONTROL_COMPARISONS,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    pooled_exclusions: Sequence[str] = POOLED_EXCLUDED_TASKS,
) -> pd.DataFrame:
    """Paired bootstrap for each duration-control comparison, written to a workbook.

    Each entry of ``comparisons`` is ``reference_role:comparison_role``; deltas are
    reported as comparison minus reference.  A recording contributes only when both
    roles supply a prediction for it, so a shrinking ``N_recordings`` means the two
    arms were not evaluated on the same test split.  The
    ``duration_only_external:duration_residual_*`` pair is routed through Figure 3's
    own loaders instead of the generic pairing, since the duration baseline lives in
    one file covering every task rather than one file per run.
    """
    sections: dict[str, pd.DataFrame] = {}
    combined: list[pd.DataFrame] = []
    problems: list[str] = []
    for spec in comparisons:
        reference_role, comparison_role = _parse_comparison(spec)
        reference_label = COMPARISON_LABELS.get(reference_role, ROLE_LABELS[reference_role])
        comparison_label = COMPARISON_LABELS.get(
            comparison_role, ROLE_LABELS[comparison_role]
        )
        figure3_pair = (
            reference_role == "duration_only_external"
            and comparison_role in FIGURE3_RESIDUAL_ROLES
        )
        if reference_label == comparison_label:
            problems.append(
                f"{spec}: both roles map to {reference_label!r}, so the two arms "
                "cannot be told apart. Give them distinct ROLE_LABELS entries."
            )
            continue
        try:
            if figure3_pair:
                residual, missing_residual = load_run_role(
                    catalogue, catalogue_path, comparison_role
                )
                if missing_residual:
                    warnings.warn(
                        f"{comparison_role} is missing prediction files for: "
                        f"{', '.join(missing_residual)}"
                    )
                baseline = load_external_duration_baselines(catalogue, catalogue_path)
                paired = build_figure3_comparison(
                    build_figure3_data(residual, baseline)
                )
                comparison_label = "Duration + video residual (absolute)"
                table = paired_bootstrap_ccc(
                    paired,
                    reference_method="Duration only",
                    comparison_method=comparison_label,
                    resamples=resamples,
                    seed=seed,
                    pooled_exclusions=pooled_exclusions,
                )
                table.insert(0, "Comparison", spec)
                table.insert(1, "Reference_role", reference_role)
                table.insert(2, "Comparison_role", comparison_role)
                sections[f"{reference_role}_vs_{comparison_role}"[:31]] = table
                combined.append(table)
                continue
            reference, missing_reference = load_run_role(
                catalogue, catalogue_path, reference_role
            )
            comparison, missing_comparison = load_run_role(
                catalogue, catalogue_path, comparison_role
            )
            for role, absent in (
                (reference_role, missing_reference),
                (comparison_role, missing_comparison),
            ):
                if absent:
                    warnings.warn(
                        f"{role} is missing prediction files for: {', '.join(absent)}"
                    )
            paired = build_paired_comparison(
                reference,
                comparison,
                reference_label=reference_label,
                comparison_label=comparison_label,
            )
            table = paired_bootstrap_ccc(
                paired,
                reference_method=reference_label,
                comparison_method=comparison_label,
                resamples=resamples,
                seed=seed,
                pooled_exclusions=pooled_exclusions,
            )
        except Exception as error:
            problems.append(f"{spec}: {error}")
            continue
        table.insert(0, "Comparison", spec)
        table.insert(1, "Reference_role", reference_role)
        table.insert(2, "Comparison_role", comparison_role)
        sections[f"{reference_role}_vs_{comparison_role}"[:31]] = table
        combined.append(table)

    if not combined:
        raise ValueError(
            "No duration-control comparison could be computed:\n  - "
            + "\n  - ".join(problems)
        )
    for problem in problems:
        warnings.warn(f"Duration-control comparison skipped -- {problem}")

    everything = pd.concat(combined, ignore_index=True)
    try:
        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
            everything.to_excel(writer, sheet_name="all_comparisons", index=False)
            for name, table in sections.items():
                table.to_excel(writer, sheet_name=name, index=False)
    except ImportError:
        fallback = output_path.with_suffix(".csv")
        warnings.warn(
            "openpyxl is unavailable, so the duration-control bootstrap was written "
            f"to {fallback.name} instead of a workbook."
        )
        everything.to_csv(fallback, index=False)
    return everything


FIGURE2_BOOTSTRAP_REFERENCE_ROLE = "absolute_full"
FIGURE2_BOOTSTRAP_COMPARISON_ROLE = "exemplar_full"


def _resolve_mean_fusion_role(catalogue: pd.DataFrame) -> Optional[str]:
    """Return the catalogue ``input_role`` used for mean fusion + consistency.

    The reviewed catalogue is the single source of truth for role spellings, so
    the accepted aliases in :data:`MEAN_FUSION_ROLES` are matched against the
    roles actually present rather than assumed.
    """
    if catalogue is None or "input_role" not in catalogue.columns:
        return None
    available = {str(value).strip() for value in catalogue["input_role"].dropna()}
    for role in MEAN_FUSION_ROLES:
        if role in available:
            return role
    return None


def _write_bootstrap_workbook(
    sections: Mapping[str, pd.DataFrame],
    combined: pd.DataFrame,
    output_path: Path,
) -> None:
    """Write the combined table plus one sheet per comparison, as elsewhere."""
    try:
        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
            combined.to_excel(writer, sheet_name="all_comparisons", index=False)
            for name, table in sections.items():
                table.to_excel(writer, sheet_name=name, index=False)
    except ImportError:
        fallback = output_path.with_suffix(".csv")
        warnings.warn(
            "openpyxl is unavailable, so the Figure 2 paired bootstrap was written "
            f"to {fallback.name} instead of a workbook."
        )
        combined.to_csv(fallback, index=False)


def run_figure2_bootstrap(
    figure2_data: pd.DataFrame,
    output_path: Path,
    *,
    catalogue: Optional[pd.DataFrame] = None,
    catalogue_path: Optional[Path] = None,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    pooled_exclusions: Sequence[str] = POOLED_EXCLUDED_TASKS,
) -> pd.DataFrame:
    """Paired bootstraps for the Figure 2 streams, written to one workbook.

    The first comparison is the established exemplar-only versus direct
    full-video absolute regression pairing, computed on the frame Figure 2 plots.
    The second pairs mean fusion + consistency against the same direct full-video
    reference and is added only when the catalogue supplies that run; a missing or
    unpairable fusion arm is reported as a warning so the exemplar comparison is
    still written.  Deltas remain comparison minus reference in both cases.
    """
    sections: dict[str, pd.DataFrame] = {}
    combined: list[pd.DataFrame] = []
    problems: list[str] = []

    exemplar_spec = (
        f"{FIGURE2_BOOTSTRAP_REFERENCE_ROLE}:{FIGURE2_BOOTSTRAP_COMPARISON_ROLE}"
    )
    table = paired_bootstrap_ccc(
        figure2_data,
        reference_method=ROLE_LABELS[FIGURE2_BOOTSTRAP_REFERENCE_ROLE],
        comparison_method=ROLE_LABELS[FIGURE2_BOOTSTRAP_COMPARISON_ROLE],
        resamples=resamples,
        seed=seed,
        pooled_exclusions=pooled_exclusions,
    )
    table.insert(0, "Comparison", exemplar_spec)
    table.insert(1, "Reference_role", FIGURE2_BOOTSTRAP_REFERENCE_ROLE)
    table.insert(2, "Comparison_role", FIGURE2_BOOTSTRAP_COMPARISON_ROLE)
    sections[
        f"{FIGURE2_BOOTSTRAP_REFERENCE_ROLE}_vs_{FIGURE2_BOOTSTRAP_COMPARISON_ROLE}"[:31]
    ] = table
    combined.append(table)

    fusion_role = _resolve_mean_fusion_role(catalogue)
    if fusion_role is None:
        problems.append(
            "no mean fusion + consistency run is catalogued under any of the "
            f"recognized roles ({', '.join(MEAN_FUSION_ROLES)}), so that "
            "comparison was skipped"
        )
    elif catalogue_path is None:
        problems.append(
            "the catalogue path was not supplied, so the mean fusion + "
            "consistency runs could not be loaded"
        )
    else:
        fusion_spec = f"{FIGURE2_BOOTSTRAP_REFERENCE_ROLE}:{fusion_role}"
        try:
            reference, missing_reference = load_run_role(
                catalogue, catalogue_path, FIGURE2_BOOTSTRAP_REFERENCE_ROLE
            )
            fusion, missing_fusion = load_run_role(
                catalogue, catalogue_path, fusion_role
            )
            for role, absent in (
                (FIGURE2_BOOTSTRAP_REFERENCE_ROLE, missing_reference),
                (fusion_role, missing_fusion),
            ):
                if absent:
                    warnings.warn(
                        f"{role} is missing prediction files for: {', '.join(absent)}"
                    )
            paired = build_paired_comparison(
                reference,
                fusion,
                reference_label=ROLE_LABELS[FIGURE2_BOOTSTRAP_REFERENCE_ROLE],
                comparison_label=ROLE_LABELS[fusion_role],
            )
            fusion_table = paired_bootstrap_ccc(
                paired,
                reference_method=ROLE_LABELS[FIGURE2_BOOTSTRAP_REFERENCE_ROLE],
                comparison_method=ROLE_LABELS[fusion_role],
                resamples=resamples,
                seed=seed,
                pooled_exclusions=pooled_exclusions,
            )
        except Exception as error:
            problems.append(f"{fusion_spec}: {error}")
        else:
            fusion_table.insert(0, "Comparison", fusion_spec)
            fusion_table.insert(1, "Reference_role", FIGURE2_BOOTSTRAP_REFERENCE_ROLE)
            fusion_table.insert(2, "Comparison_role", fusion_role)
            sections[
                f"{FIGURE2_BOOTSTRAP_REFERENCE_ROLE}_vs_{fusion_role}"[:31]
            ] = fusion_table
            combined.append(fusion_table)

    for problem in problems:
        warnings.warn(f"Figure 2 paired bootstrap skipped -- {problem}")

    everything = pd.concat(combined, ignore_index=True)
    _write_bootstrap_workbook(sections, everything, output_path)
    return everything


def plot_figure2(
    data: pd.DataFrame,
    output_base: Path,
    *,
    tasks: Sequence[str] = tuple(TASK_ORDER),
    demo: bool = False,
) -> None:
    selected_tasks = [canonical_task(task) for task in tasks]
    selected_tasks = [task for task in selected_tasks if task in set(data["Task"])]
    methods = [
        method
        for method in ("Absolute regression", "Exemplar only")
        if method in set(data["Method"])
    ]
    if not selected_tasks or len(methods) != 2:
        raise ValueError("Figure 2 requires absolute and exemplar data.")

    fig, ax = plt.subplots(
        figsize=(8.35, max(4.8, 0.92 * len(selected_tasks) + 1.65)),
        constrained_layout=True,
    )
    y_centres = np.arange(len(selected_tasks))[::-1].astype(float)
    offsets = {"Absolute regression": 0.14, "Exemplar only": -0.14}
    rng = np.random.default_rng(20260823)

    finite = data["AbsoluteError"].to_numpy(dtype=float)
    finite = finite[np.isfinite(finite)]
    upper_limit = max(float(np.quantile(finite, 0.995)) * 1.12, 0.25)

    for y_centre, task in zip(y_centres, selected_tasks):
        for method in methods:
            group = data[(data["Task"] == task) & (data["Method"] == method)]
            if group.empty:
                continue
            values = group["AbsoluteError"].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if not values.size:
                continue
            y = y_centre + offsets[method] + rng.uniform(-0.037, 0.037, len(values))
            color = COLORS[method]
            ax.scatter(
                values,
                y,
                s=29,
                marker="o",
                facecolor=color,
                edgecolor="#333333",
                linewidth=0.35,
                alpha=0.44,
                zorder=3,
            )
            q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
            summary_y = y_centre + offsets[method]
            ax.hlines(summary_y, q1, q3, color=color, linewidth=3.0, zorder=5)
            ax.scatter(
                [median],
                [summary_y],
                s=67,
                marker="D",
                color=color,
                edgecolor="white",
                linewidth=0.9,
                zorder=6,
            )

    ax.text(
        0.5,
        1.015,
        "Lower prediction error  \u2190        \u2192  Higher prediction error",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=FONT_SMALL,
        color=COLORS["Muted"],
    )
    ax.set_yticks(y_centres)
    ax.set_yticklabels(selected_tasks)
    ax.set_ylim(y_centres.min() - 0.52, y_centres.max() + 0.52)
    ax.set_xlim(0.0, upper_limit)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.set_xlabel("Absolute prediction error (GRS units)", labelpad=8)
    ax.tick_params(axis="y", length=0, pad=8)
    style_axes(ax)
    handles = [
        Line2D(
            [0],
            [0],
            marker="D",
            linestyle="none",
            markerfacecolor=COLORS[method],
            markeredgecolor="white",
            markersize=7.3,
            label=method,
        )
        for method in methods
    ]
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=2,
        columnspacing=1.8,
        handletextpad=0.45,
        frameon=False,
    )
    if demo:
        ax.text(
            0.99,
            0.02,
            "DEMO DATA",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=FONT_SMALL,
            fontweight="bold",
            color="#A00000",
        )
    save_figure(fig, output_base)


# ---------------------------------------------------------------------------
# Figure 3: duration-only versus duration-plus-residual predictions
# ---------------------------------------------------------------------------


def _attach_external_baseline(
    residual: pd.DataFrame,
    external: pd.DataFrame,
) -> pd.DataFrame:
    if residual.empty:
        return residual
    if FORCE_CATALOGUE_DURATION_BASELINE:
        if external.empty:
            raise ValueError(
                "FORCE_CATALOGUE_DURATION_BASELINE is True, but no duration-only "
                "predictions were loaded from the catalogue's duration_only_external "
                "rows. Fill those rows or set the flag to False."
            )
    else:
        if "DurationPrediction" in residual.columns and residual["DurationPrediction"].notna().all():
            return residual
        if external.empty:
            return residual

    residual_types = {
        value for value in residual.get("BaselineType", pd.Series(dtype=str)).unique() if value != "Unknown"
    }
    external_types = {
        value for value in external.get("BaselineType", pd.Series(dtype=str)).unique() if value != "Unknown"
    }
    if residual_types and external_types and residual_types.isdisjoint(external_types):
        raise ValueError(
            "Duration-baseline mismatch: residual runs use "
            f"{sorted(residual_types)}, but external files use {sorted(external_types)}."
        )

    use_seed = (
        "Seed" in external.columns
        and set(external["Seed"].astype(str)) != {"unknown"}
        and "Seed" in residual.columns
        # A deterministic duration-only file often carries a single seed label;
        # match per seed only when it covers every residual seed.
        and set(residual["Seed"].astype(str)).issubset(set(external["Seed"].astype(str)))
    )
    join_columns = ["Task", "Recording"]
    residual_for_join = residual.copy()
    external_for_join = external.copy()
    if use_seed:
        residual_for_join["_SeedKey"] = residual_for_join["Seed"].astype(str)
        external_for_join["_SeedKey"] = external_for_join["Seed"].astype(str)
        join_columns.append("_SeedKey")

    aggregation = {"DurationPrediction": "mean"}
    if "Duration" in external_for_join.columns:
        aggregation["Duration"] = "median"
    external_for_join = external_for_join.groupby(join_columns, as_index=False).agg(aggregation)
    if FORCE_CATALOGUE_DURATION_BASELINE:
        if "Duration" not in external_for_join.columns:
            raise ValueError(
                "FORCE_CATALOGUE_DURATION_BASELINE is True, but the catalogue's "
                "duration-only files have no duration_seconds column for Figure 3."
            )
        external_for_join = external_for_join.rename(
            columns={
                "DurationPrediction": "_CatalogueDurationPrediction",
                "Duration": "_CatalogueDuration",
            }
        )
        merged = residual_for_join.merge(
            external_for_join,
            on=join_columns,
            how="left",
            suffixes=("", "_External"),
        )
        catalogue_values = merged["_CatalogueDurationPrediction"]
        unmatched = catalogue_values.isna()
        if unmatched.any():
            examples = (
                merged.loc[unmatched, ["Task", "Recording"]]
                .drop_duplicates()
                .head(10)
                .astype(str)
                .agg(" / ".join, axis=1)
                .tolist()
            )
            raise ValueError(
                f"{int(unmatched.sum())} residual prediction rows have no matching "
                "duration-only prediction in the catalogue files. First: "
                + ", ".join(examples)
            )
        if "DurationPrediction" in merged.columns:
            stored = pd.to_numeric(merged["DurationPrediction"], errors="coerce")
            comparable = stored.notna()
            if comparable.any():
                largest = float((stored[comparable] - catalogue_values[comparable]).abs().max())
                print(
                    "[DURATION BASELINE] Using catalogue duration-only predictions; "
                    f"replaced {int(comparable.sum())} stored residual-run values "
                    f"(max |difference| = {largest:.6g} GRS)."
                )
        else:
            print("[DURATION BASELINE] Using catalogue duration-only predictions.")
        merged["DurationPrediction"] = catalogue_values
        merged = merged.drop(columns="_CatalogueDurationPrediction")

        # Recording durations for Figure 3 also come from the duration-only files.
        catalogue_durations = pd.to_numeric(merged["_CatalogueDuration"], errors="coerce")
        missing_duration = catalogue_durations.isna()
        if missing_duration.any():
            examples = (
                merged.loc[missing_duration, ["Task", "Recording"]]
                .drop_duplicates()
                .head(10)
                .astype(str)
                .agg(" / ".join, axis=1)
                .tolist()
            )
            raise ValueError(
                f"{int(missing_duration.sum())} residual prediction rows have no "
                "duration_seconds in the catalogue's duration-only files. First: "
                + ", ".join(examples)
            )
        if "Duration" in merged.columns:
            stored_duration = pd.to_numeric(merged["Duration"], errors="coerce")
            comparable = stored_duration.notna()
            if comparable.any():
                largest = float(
                    (stored_duration[comparable] - catalogue_durations[comparable]).abs().max()
                )
                print(
                    "[DURATION BASELINE] Using catalogue recording durations; "
                    f"max |difference| from residual-run durations = {largest:.6g} s."
                )
        merged["Duration"] = catalogue_durations
        merged = merged.drop(columns="_CatalogueDuration")
        return merged.drop(columns="_SeedKey", errors="ignore")
    merged = residual_for_join.merge(
        external_for_join,
        on=join_columns,
        how="left",
        suffixes=("", "_External"),
    )
    if "DurationPrediction_External" in merged.columns:
        if "DurationPrediction" not in merged.columns:
            merged["DurationPrediction"] = merged["DurationPrediction_External"]
        else:
            merged["DurationPrediction"] = merged["DurationPrediction"].fillna(
                merged["DurationPrediction_External"]
            )
        merged = merged.drop(columns="DurationPrediction_External")
    if "Duration_External" in merged.columns:
        if "Duration" not in merged.columns:
            merged["Duration"] = merged["Duration_External"]
        else:
            merged["Duration"] = merged["Duration"].fillna(merged["Duration_External"])
        merged = merged.drop(columns="Duration_External")
    return merged.drop(columns="_SeedKey", errors="ignore")


def build_figure3_data(
    residual: pd.DataFrame,
    external_baseline: pd.DataFrame,
) -> pd.DataFrame:
    if residual.empty:
        raise ValueError("No duration-residual absolute predictions were loaded.")
    residual = _attach_external_baseline(residual.copy(), external_baseline)
    if "DurationPrediction" not in residual.columns:
        raise ValueError(
            "Residual prediction files do not contain duration_only_prediction, and no "
            "matching external duration baseline was available. Fill the catalogue's "
            "duration_only_external rows or use corrected residual outputs containing "
            "the matched baseline prediction."
        )
    if "Duration" not in residual.columns:
        raise ValueError("Figure 3 requires duration_seconds for colour encoding.")

    residual = residual.dropna(
        subset=["Task", "Recording", "Target", "Prediction", "DurationPrediction", "Duration"]
    )
    if residual.empty:
        raise ValueError("No complete Figure 3 recording rows remain after validation.")
    grouped = residual.groupby(["Task", "Recording"], as_index=False).agg(
        Target=("Target", "median"),
        DurationOnlyPrediction=("DurationPrediction", "mean"),
        ResidualFinalPrediction=("Prediction", "mean"),
        Duration=("Duration", "median"),
        SeedCount=("Seed", lambda values: int(pd.Series(values).astype(str).nunique())),
    )
    return grouped


def spearman_correlation(x: Iterable[float], y: Iterable[float]) -> float:
    """Spearman rank correlation, computed as Pearson on the ranks (ties averaged)."""
    first = pd.Series(list(x), dtype=float)
    second = pd.Series(list(y), dtype=float)
    usable = first.notna() & second.notna()
    if usable.sum() < 2:
        return float("nan")
    return pearson_correlation(
        first[usable].rank(method="average"), second[usable].rank(method="average")
    )


def concordance_correlation_coefficient(x: Iterable[float], y: Iterable[float]) -> float:
    x_array = np.asarray(list(x), dtype=float)
    y_array = np.asarray(list(y), dtype=float)
    valid = np.isfinite(x_array) & np.isfinite(y_array)
    x_array, y_array = x_array[valid], y_array[valid]
    if x_array.size < 2:
        return float("nan")
    mean_x, mean_y = float(x_array.mean()), float(y_array.mean())
    var_x, var_y = float(x_array.var(ddof=0)), float(y_array.var(ddof=0))
    covariance = float(np.mean((x_array - mean_x) * (y_array - mean_y)))
    denominator = var_x + var_y + (mean_x - mean_y) ** 2
    return float(2.0 * covariance / denominator) if denominator > 0 else float("nan")


def pearson_correlation(x: Iterable[float], y: Iterable[float]) -> float:
    x_array = np.asarray(list(x), dtype=float)
    y_array = np.asarray(list(y), dtype=float)
    valid = np.isfinite(x_array) & np.isfinite(y_array)
    x_array, y_array = x_array[valid], y_array[valid]
    if x_array.size < 2 or np.isclose(x_array.std(ddof=0), 0.0) or np.isclose(
        y_array.std(ddof=0), 0.0
    ):
        return float("nan")
    return float(np.corrcoef(x_array, y_array)[0, 1])


def _square_limits(values: np.ndarray) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if not finite.size:
        return 0.0, 1.0
    span = max(float(finite.max() - finite.min()), 1.0)
    padding = 0.065 * span
    return float(finite.min() - padding), float(finite.max() + padding)


# Figures 3 and 4 are drawn at their printed widths, so every font size below is
# the printed point size when the file is placed at 100 %.  The main export is
# FIGURE_MAIN_SIZE wide; a copy at the other preset width gets a _<size>mm suffix.
FIGURE_SIZE_PRESETS_MM = {"165": 165.0, "190": 190.0}
FIGURE_MAIN_SIZE = "165"          # 6.5 in, the width the figures are placed at now
FIGURE_RENDER_OTHER_SIZE = True   # also export the 190 mm copy
# Width (mm) the figure is placed at in the manuscript, for the printed-size
# check only.  None = placed at its design width (100 %).
FIGURE_PLACED_WIDTH_MM: Optional[float] = None
FIGURE_MIN_PRINTED_PT = 8.0

# Printed sizes (pt); all at least the "larger" set of the Fig. S4 reference
# (panel 11, axis 10, labels 9, strips 8).  Tick values are 11 pt as requested.
FIG3_FONT_TICK = 11.0
FIG3_FONT_AXIS = 11.0
FIG3_FONT_STAT = 11.0
FIG3_FONT_TASK = 12.0
FIG3_FONT_ROW = 11.0
FIG3_FONT_PANEL = 12.0
FIG3_FONT_COLORBAR_TICK = 11.0
FIG3_FONT_COLORBAR_LABEL = 11.0

# Layout in inches.
FIG3_LEFT_IN = 1.02          # row headings, y-axis labels, y tick labels
FIG3_RIGHT_IN = 0.10
FIG3_COLUMN_GAP_IN = 0.30    # inner columns show no y tick labels (shared y scale)
FIG3_MAX_PANEL_IN = 1.72     # wider exports widen the column gaps instead
FIG3_ROW_GAP_IN = 0.84       # panel bottom to the next row's panel top
FIG3_XLABEL_OFFSET_IN = 0.29 # panel bottom to the top of the x-axis label
FIG3_PANEL_LABEL_RAISE_IN = 0.07   # panel top edge to the panel-label baseline
FIG3_TASK_RULE_RAISE_IN = 0.31     # first-row panel top to the task rule
FIG3_TASK_TEXT_GAP_IN = 0.05       # task rule to the bottom of the task name
FIG3_TOP_MARGIN_IN = 0.04
FIG3_COLORBAR_OFFSET_IN = 0.64     # last-row panel bottom to colorbar top
FIG3_COLORBAR_HEIGHT_IN = 0.12
FIG3_COLORBAR_LABEL_OFFSET_IN = 0.28  # colorbar bottom to the top of its label
FIG3_BOTTOM_IN = 1.29        # last-row panel bottom to canvas bottom

# Row 1 uses neutral grey so it cannot be read against the duration colour scale.
FIG3_OBSERVED_POINT = "#4D4D4D"
FIG3_OLS_LINE = "#000000"
FIG3_IDENTITY_LINE = "#595959"
FIG3_RULE = "#8C8C8C"
FIG3_MARKER_EDGE = "#1A1A1A"
# Viridis without its palest yellow end, so long-duration points keep contrast
# against the white panel background.
FIG3_COLORMAP_RANGE = ("viridis", 0.0, 0.88)

FIG3_ROW_LABELS = (
    "Observed GRS\nvs. duration",
    "Duration-only\nOLS prediction",
    "Duration + video\nresidual prediction",
)
FIG3_DURATION_LABEL = "Recording duration (s)"
FIG3_PREDICTED_LABEL = "Predicted GRS"
FIG3_COLORBAR_LABEL = "Recording duration (s), panels D\u2013I"


def _figure3_colormap() -> mpl_colors.Colormap:
    name, low, high = FIG3_COLORMAP_RANGE
    base = plt.get_cmap(name)
    return mpl_colors.LinearSegmentedColormap.from_list(
        f"{name}_{low:.2f}_{high:.2f}", base(np.linspace(low, high, 256))
    )


def figure_size_variants(output_base: Path) -> list[tuple[float, Path]]:
    """(width in inches, output base) for the main export and, if enabled, the
    other preset width with a _<size>mm suffix."""
    base = Path(output_base)
    variants = [(FIGURE_SIZE_PRESETS_MM[FIGURE_MAIN_SIZE] / 25.4, base)]
    if FIGURE_RENDER_OTHER_SIZE:
        for key, millimetres in FIGURE_SIZE_PRESETS_MM.items():
            if key != FIGURE_MAIN_SIZE:
                variants.append((millimetres / 25.4, base.with_name(f"{base.name}_{key}mm")))
    return variants


def _line_height_in(size: float) -> float:
    return size * 1.2 / 72.0


def _text_width_in(fig: plt.Figure, content: str, size: float, weight: str = "normal") -> float:
    probe = fig.text(0, 0, content, fontsize=size, fontweight=weight)
    width = probe.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    probe.remove()
    return width


def _wrap_to_width(
    fig: plt.Figure, content: str, size: float, max_in: float, weight: str = "normal"
) -> str:
    """Break a too-wide line at the space that gives the narrowest two lines."""
    if "\n" in content or _text_width_in(fig, content, size, weight) <= max_in:
        return content
    words = content.split(" ")
    best, best_width = content, None
    for index in range(1, len(words)):
        candidate = " ".join(words[:index]) + "\n" + " ".join(words[index:])
        widest = max(_text_width_in(fig, part, size, weight) for part in candidate.split("\n"))
        if best_width is None or widest < best_width:
            best, best_width = candidate, widest
    return best


def _audit_figure_text(fig: plt.Figure, name: str) -> None:
    """Report the smallest text size, as drawn and as printed at the placed width."""
    sizes = [
        artist.get_fontsize()
        for artist in fig.findobj(matplotlib.text.Text)
        if artist.get_visible() and artist.get_text().strip()
    ]
    if not sizes:
        return
    width_mm = fig.get_size_inches()[0] * 25.4
    placed = FIGURE_PLACED_WIDTH_MM or width_mm
    scale = placed / width_mm
    smallest = min(sizes) * scale
    status = "OK" if smallest >= FIGURE_MIN_PRINTED_PT - 1e-6 else "TOO SMALL"
    print(
        f"[CHECK] {name} ({width_mm:.0f} mm wide, placed at {placed:.1f} mm): smallest text "
        f"{min(sizes):.1f} pt, printing at {smallest:.1f} pt "
        f"(minimum {FIGURE_MIN_PRINTED_PT:g} pt) -- {status}."
    )


def _signed(value: float, digits: int = 2, *, plus: bool = False) -> str:
    """Format with a typographic minus sign (U+2212), optionally with a plus sign."""
    if not np.isfinite(value):
        return "n/a"
    text = f"{value:+.{digits}f}" if plus else f"{value:.{digits}f}"
    return text.replace("-", "\u2212")


def _figure3_score_locator() -> MaxNLocator:
    return MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10])


def plot_figure3(
    data: pd.DataFrame,
    output_base: Path,
    *,
    tasks: Sequence[str] = FIGURE3_TASKS,
    score_label: str = "Annotated GRS",
    annotate_baseline: bool = True,
    demo: bool = False,
    width_in: Optional[float] = None,
) -> None:
    if width_in is None:
        for variant_width, variant_base in figure_size_variants(output_base):
            plot_figure3(
                data,
                variant_base,
                tasks=tasks,
                score_label=score_label,
                annotate_baseline=annotate_baseline,
                demo=demo,
                width_in=variant_width,
            )
        return

    selected_tasks = [canonical_task(task) for task in tasks]
    selected_tasks = [task for task in selected_tasks if task in set(data["Task"])]
    if len(selected_tasks) != 3:
        raise ValueError(
            "Figure 3 requires exactly three available tasks. Found: "
            f"{selected_tasks}."
        )

    work = data[data["Task"].isin(selected_tasks)].copy()
    score_limits = _square_limits(
        work[["Target", "DurationOnlyPrediction", "ResidualFinalPrediction"]]
        .to_numpy(dtype=float)
        .ravel()
    )

    # -------------------------------------------------------------- layout
    # All positions are in inches from the canvas's lower-left corner, so the
    # three columns, the three rows, and the colorbars align exactly.
    width = float(width_in)
    column_gap = FIG3_COLUMN_GAP_IN
    panel = (width - FIG3_LEFT_IN - FIG3_RIGHT_IN - 2.0 * column_gap) / 3.0
    if panel <= 0.5:
        raise ValueError(f"A {width:.2f} in wide Figure 3 leaves no room for the panels.")
    if panel > FIG3_MAX_PANEL_IN:
        column_gap += 1.5 * (panel - FIG3_MAX_PANEL_IN)
        panel = FIG3_MAX_PANEL_IN

    # Task names that are wider than their panel break onto two lines; the
    # space above the panels grows to fit.
    probe = plt.figure(figsize=(width, 2.0))
    headings = [
        _wrap_to_width(probe, task, FIG3_FONT_TASK, panel, weight="bold") for task in selected_tasks
    ]
    plt.close(probe)
    heading_lines = max(heading.count("\n") + 1 for heading in headings)
    top_block = (
        FIG3_TASK_RULE_RAISE_IN
        + FIG3_TASK_TEXT_GAP_IN
        + heading_lines * _line_height_in(FIG3_FONT_TASK)
        + FIG3_TOP_MARGIN_IN
    )
    height = top_block + 3.0 * panel + 2.0 * FIG3_ROW_GAP_IN + FIG3_BOTTOM_IN
    fig = plt.figure(figsize=(width, height))

    def fx(inches: float) -> float:
        return inches / width

    def fy(inches: float) -> float:
        return inches / height

    column_left = [FIG3_LEFT_IN + c * (panel + column_gap) for c in range(3)]
    row_top = [height - top_block - r * (panel + FIG3_ROW_GAP_IN) for r in range(3)]
    row_bottom = [top - panel for top in row_top]
    block_center = (column_left[0] + column_left[2] + panel) / 2.0

    def text(x_in: float, y_in: float, content: str, **kwargs) -> plt.Text:
        kwargs.setdefault("color", COLORS["Text"])
        return fig.text(fx(x_in), fy(y_in), content, **kwargs)

    def rule(x0: float, y0: float, x1: float, y1: float) -> None:
        fig.add_artist(
            Line2D(
                [fx(x0), fx(x1)],
                [fy(y0), fy(y1)],
                transform=fig.transFigure,
                color=FIG3_RULE,
                linewidth=0.8,
                solid_capstyle="butt",
            )
        )

    def finish_axis(ax: plt.Axes, *, show_y_ticklabels: bool) -> None:
        style_axes(ax)
        ax.tick_params(axis="both", labelsize=FIG3_FONT_TICK, length=3.5, width=0.8, pad=3.0)
        if not show_y_ticklabels:
            ax.tick_params(axis="y", labelleft=False)

    colormap = _figure3_colormap()
    axes = np.empty((3, 3), dtype=object)
    duration_scales: list[mpl_colors.Normalize] = []

    for column, task in enumerate(selected_tasks):
        task_rows = work[work["Task"] == task]
        duration_min = float(task_rows["Duration"].min())
        duration_max = float(task_rows["Duration"].max())
        if np.isclose(duration_min, duration_max):
            duration_max = duration_min + 1.0
        normalization = mpl_colors.Normalize(vmin=duration_min, vmax=duration_max)
        duration_scales.append(normalization)
        left = column_left[column]

        # Row 1: observed GRS against duration (neutral grey points) with the
        # training-fitted duration-only OLS line evaluated at the test durations.
        observed_axis = fig.add_axes([fx(left), fy(row_bottom[0]), fx(panel), fy(panel)])
        axes[0, column] = observed_axis
        observed_axis.scatter(
            task_rows["Duration"],
            task_rows["Target"],
            s=26,
            color=FIG3_OBSERVED_POINT,
            alpha=1.0,
            edgecolors="white",
            linewidths=0.5,
            zorder=3,
        )
        ordered = task_rows.sort_values("Duration")
        observed_axis.plot(
            ordered["Duration"],
            ordered["DurationOnlyPrediction"],
            color=FIG3_OLS_LINE,
            linewidth=1.4,
            solid_capstyle="round",
            zorder=4,
            path_effects=[
                mpl_patheffects.Stroke(linewidth=3.2, foreground="white"),
                mpl_patheffects.Normal(),
            ],
        )
        observed_axis.set_ylim(*score_limits)
        observed_axis.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        observed_axis.yaxis.set_major_locator(_figure3_score_locator())
        if column == 0:
            observed_axis.set_ylabel(score_label, fontsize=FIG3_FONT_AXIS, labelpad=5)
        finish_axis(observed_axis, show_y_ticklabels=column == 0)

        # Rows 2 and 3: predicted against annotated GRS, coloured by duration on
        # this task's own scale.
        for logical_row, prediction_column in (
            (1, "DurationOnlyPrediction"),
            (2, "ResidualFinalPrediction"),
        ):
            ax = fig.add_axes([fx(left), fy(row_bottom[logical_row]), fx(panel), fy(panel)])
            axes[logical_row, column] = ax
            ax.plot(
                score_limits,
                score_limits,
                color=FIG3_IDENTITY_LINE,
                linestyle=(0, (4.0, 2.6)),
                linewidth=1.0,
                zorder=1,
            )
            ax.scatter(
                task_rows["Target"],
                task_rows[prediction_column],
                c=task_rows["Duration"],
                cmap=colormap,
                norm=normalization,
                s=28,
                alpha=0.95,
                edgecolors=FIG3_MARKER_EDGE,
                linewidths=0.5,
                zorder=3,
            )
            ax.set_xlim(*score_limits)
            ax.set_ylim(*score_limits)
            ax.xaxis.set_major_locator(_figure3_score_locator())
            ax.yaxis.set_major_locator(_figure3_score_locator())
            if column == 0:
                ax.set_ylabel(FIG3_PREDICTED_LABEL, fontsize=FIG3_FONT_AXIS, labelpad=5)
            finish_axis(ax, show_y_ticklabels=column == 0)

        # Task heading: centred over the column, with a rule spanning the panel
        # width so it reads as the heading for all three panels beneath it.
        text(
            left + panel / 2.0,
            row_top[0] + FIG3_TASK_RULE_RAISE_IN + FIG3_TASK_TEXT_GAP_IN,
            headings[column],
            ha="center",
            va="bottom",
            multialignment="center",
            linespacing=1.05,
            fontsize=FIG3_FONT_TASK,
            fontweight="bold",
        )
        rule(left, row_top[0] + FIG3_TASK_RULE_RAISE_IN, left + panel, row_top[0] + FIG3_TASK_RULE_RAISE_IN)

        # Panel labels at the upper-left corner of every panel, below the rule.
        for row in range(3):
            text(
                left,
                row_top[row] + FIG3_PANEL_LABEL_RAISE_IN,
                panel_letter(row * 3 + column),
                ha="left",
                va="baseline",
                fontsize=FIG3_FONT_PANEL,
                fontweight="bold",
            )

        # Test-set duration-GRS association, right-aligned on the panel-label
        # line so it never overlaps the data.
        if annotate_baseline:
            duration_score_rho = spearman_correlation(task_rows["Duration"], task_rows["Target"])
            text(
                left + panel,
                row_top[0] + FIG3_PANEL_LABEL_RAISE_IN,
                f"$\\rho$ = {_signed(duration_score_rho)}, $n$ = {len(task_rows)}",
                ha="right",
                va="baseline",
                fontsize=FIG3_FONT_STAT,
            )

        # One duration colorbar per task column, shared by its rows 2 and 3,
        # aligned to the panel width.
        colorbar_bottom = row_bottom[2] - FIG3_COLORBAR_OFFSET_IN - FIG3_COLORBAR_HEIGHT_IN
        color_axis = fig.add_axes(
            [fx(left), fy(colorbar_bottom), fx(panel), fy(FIG3_COLORBAR_HEIGHT_IN)]
        )
        colorbar = fig.colorbar(
            plt.cm.ScalarMappable(norm=normalization, cmap=colormap),
            cax=color_axis,
            orientation="horizontal",
        )
        colorbar.locator = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10], integer=True)
        colorbar.formatter = plt.FormatStrFormatter("%.0f")
        colorbar.update_ticks()
        colorbar.ax.tick_params(
            labelsize=FIG3_FONT_COLORBAR_TICK, length=3.0, width=0.8, pad=2.5, colors="#333333"
        )
        colorbar.outline.set_edgecolor(FIG3_RULE)
        colorbar.outline.set_linewidth(0.8)

    # Shared x-axis labels, one under each row.
    for row, label in enumerate((FIG3_DURATION_LABEL, score_label, score_label)):
        text(
            block_center,
            row_bottom[row] - FIG3_XLABEL_OFFSET_IN,
            label,
            ha="center",
            va="top",
            fontsize=FIG3_FONT_AXIS,
        )
    colorbar_bottom = row_bottom[2] - FIG3_COLORBAR_OFFSET_IN - FIG3_COLORBAR_HEIGHT_IN
    text(
        block_center,
        colorbar_bottom - FIG3_COLORBAR_LABEL_OFFSET_IN,
        FIG3_COLORBAR_LABEL,
        ha="center",
        va="top",
        fontsize=FIG3_FONT_COLORBAR_LABEL,
    )

    # Row headings: placed left of the (aligned) y-axis labels, each with a
    # vertical rule spanning its panel height, mirroring the task headings.
    fig.align_ylabels(list(axes[:, 0]))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ylabel_left_in = min(
        ax.yaxis.label.get_window_extent(renderer).x0 / fig.dpi for ax in axes[:, 0]
    )
    rule_x = ylabel_left_in - 0.10
    for row, label in enumerate(FIG3_ROW_LABELS):
        rule(rule_x, row_bottom[row], rule_x, row_top[row])
        text(
            rule_x - 0.07,
            (row_top[row] + row_bottom[row]) / 2.0,
            label,
            rotation=90,
            ha="right",
            va="center",
            multialignment="center",
            linespacing=1.15,
            fontsize=FIG3_FONT_ROW,
            fontweight="bold",
        )

    if demo:
        text(
            width - 0.05,
            0.05,
            "DEMO DATA",
            ha="right",
            va="bottom",
            fontsize=FIG3_FONT_STAT,
            fontweight="bold",
            color="#A00000",
        )

    _audit_figure_text(fig, "Figure 3")
    _save_on_designed_canvas(fig, output_base, "Figure 3")


# ---------------------------------------------------------------------------
# Figure 4: Bland-Altman agreement for the Figure 2 streams
# ---------------------------------------------------------------------------

try:  # SciPy is optional; only the exact interval bounds depend on it.
    from scipy import stats as _scipy_stats
except ImportError:  # pragma: no cover - exercised only without SciPy
    _scipy_stats = None

FIGURE4_METHODS = ("Absolute regression", "Exemplar only")
POOLED_TASK_LABEL = "Pooled across tasks"
LOA_MULTIPLIER = 1.96
MINIMUM_AGREEMENT_RECORDINGS = 3

BLAND_ALTMAN_FIELDS = (
    "Bias",
    "SD_of_differences",
    "LoA_lower",
    "LoA_upper",
)
BLAND_ALTMAN_INTERVALS = (
    "Bias_CI_low",
    "Bias_CI_high",
    "LoA_lower_CI_low",
    "LoA_lower_CI_high",
    "LoA_upper_CI_low",
    "LoA_upper_CI_high",
)


def _t_quantile(probability: float, degrees_of_freedom: float) -> float:
    """Two-sided t quantile, falling back to the normal quantile without SciPy."""
    if _scipy_stats is None or not np.isfinite(degrees_of_freedom) or degrees_of_freedom <= 0:
        return LOA_MULTIPLIER
    return float(_scipy_stats.t.ppf(probability, degrees_of_freedom))


def _paired_finite(
    first: Iterable[float],
    second: Iterable[float],
) -> tuple[np.ndarray, np.ndarray]:
    first_array = np.asarray(list(first), dtype=float)
    second_array = np.asarray(list(second), dtype=float)
    if first_array.size != second_array.size:
        raise ValueError("Agreement statistics require paired vectors of equal length.")
    valid = np.isfinite(first_array) & np.isfinite(second_array)
    return first_array[valid], second_array[valid]


def bland_altman_stats(
    target: Iterable[float],
    prediction: Iterable[float],
) -> dict[str, float]:
    """Bland-Altman bias, limits of agreement, and their 95% confidence intervals.

    Differences are ``prediction - target`` in the units of the annotated score.
    Limits of agreement are ``bias +/- 1.96 * SD``.  Interval widths use the
    standard Bland-Altman standard errors: ``SD / sqrt(n)`` for the bias and
    ``SD * sqrt(1 / n + 1.96 ** 2 / (2 * (n - 1)))`` for each limit.  Fewer than
    three usable recordings yields NaN intervals and a warning instead of an
    exception.
    """
    target_array, prediction_array = _paired_finite(target, prediction)
    count = int(target_array.size)
    stats: dict[str, float] = {"N": float(count)}
    for field in BLAND_ALTMAN_FIELDS + BLAND_ALTMAN_INTERVALS:
        stats[field] = float("nan")
    if count == 0:
        warnings.warn("Bland-Altman statistics requested for an empty recording set.")
        return stats

    difference = prediction_array - target_array
    stats["Bias"] = float(difference.mean())
    if count < 2:
        warnings.warn(
            "Fewer than two usable recordings; Bland-Altman spread is undefined."
        )
        return stats

    deviation = float(difference.std(ddof=1))
    stats["SD_of_differences"] = deviation
    stats["LoA_lower"] = stats["Bias"] - LOA_MULTIPLIER * deviation
    stats["LoA_upper"] = stats["Bias"] + LOA_MULTIPLIER * deviation
    if count < MINIMUM_AGREEMENT_RECORDINGS:
        warnings.warn(
            f"Only {count} usable recordings; Bland-Altman confidence intervals are "
            "reported as NaN."
        )
        return stats

    critical = _t_quantile(0.975, count - 1)
    bias_error = deviation / np.sqrt(count)
    limit_error = deviation * np.sqrt(
        1.0 / count + LOA_MULTIPLIER**2 / (2.0 * (count - 1))
    )
    stats["Bias_CI_low"] = stats["Bias"] - critical * bias_error
    stats["Bias_CI_high"] = stats["Bias"] + critical * bias_error
    stats["LoA_lower_CI_low"] = stats["LoA_lower"] - critical * limit_error
    stats["LoA_lower_CI_high"] = stats["LoA_lower"] + critical * limit_error
    stats["LoA_upper_CI_low"] = stats["LoA_upper"] - critical * limit_error
    stats["LoA_upper_CI_high"] = stats["LoA_upper"] + critical * limit_error
    return stats


def build_figure4_data(
    absolute: pd.DataFrame,
    exemplar: pd.DataFrame,
) -> pd.DataFrame:
    """Long-form agreement rows on exactly the recordings Figure 2 reports.

    The seed handling, task canonicalisation, and shared-recording restriction
    are the ones already used by :func:`build_figure2_data`.  Two aggregations
    are emitted and labelled in the ``Aggregation`` column: ``seed_ensemble``
    rows carry one seed-averaged prediction per recording, and ``per_seed`` rows
    retain the individual seeds so that per-seed metrics can be averaged.
    """
    absolute_ensemble = _ensemble_predictions(absolute).rename(
        columns={
            "Target": "AbsoluteTarget",
            "Prediction": "AbsolutePrediction",
            "SeedCount": "AbsoluteSeedCount",
        }
    )
    exemplar_ensemble = _ensemble_predictions(exemplar).rename(
        columns={
            "Target": "ExemplarTarget",
            "Prediction": "ExemplarPrediction",
            "SeedCount": "ExemplarSeedCount",
        }
    )
    if absolute_ensemble.empty or exemplar_ensemble.empty:
        raise ValueError("Figure 4 requires both full-video absolute and exemplar runs.")
    paired = absolute_ensemble.merge(
        exemplar_ensemble,
        on=["Task", "Recording"],
        how="inner",
    )
    if paired.empty:
        raise ValueError(
            "No recording identifiers were shared by the absolute and exemplar runs."
        )
    target_difference = np.abs(paired["AbsoluteTarget"] - paired["ExemplarTarget"])
    if (target_difference > 1e-5).any():
        warnings.warn("Target-mismatched recording pairs were removed from Figure 4.")
        paired = paired[target_difference <= 1e-5].copy()
    if paired.empty:
        raise ValueError("No complete Figure 4 recording rows remain after validation.")

    shared = paired[["Task", "Recording"]].copy()
    frames: list[pd.DataFrame] = []
    for method, target_column, prediction_column, seed_column in (
        (
            "Absolute regression",
            "AbsoluteTarget",
            "AbsolutePrediction",
            "AbsoluteSeedCount",
        ),
        (
            "Exemplar only",
            "ExemplarTarget",
            "ExemplarPrediction",
            "ExemplarSeedCount",
        ),
    ):
        frames.append(
            shared.assign(
                Method=method,
                Seed="ensemble",
                Aggregation="seed_ensemble",
                Target=paired[target_column].to_numpy(dtype=float),
                Prediction=paired[prediction_column].to_numpy(dtype=float),
                SeedCount=paired[seed_column].to_numpy(),
            )
        )

    for method, source in (
        ("Absolute regression", absolute),
        ("Exemplar only", exemplar),
    ):
        if source.empty:
            continue
        per_seed = source[["Task", "Recording", "Seed", "Target", "Prediction"]].copy()
        per_seed = per_seed.merge(shared, on=["Task", "Recording"], how="inner")
        per_seed = per_seed.dropna(subset=["Target", "Prediction"])
        if per_seed.empty:
            warnings.warn(
                f"No per-seed {method} rows survived the shared-recording restriction; "
                "only seed-ensemble agreement will be reported for that method."
            )
            continue
        per_seed["Seed"] = per_seed["Seed"].astype(str)
        per_seed["Method"] = method
        per_seed["Aggregation"] = "per_seed"
        per_seed["SeedCount"] = 1
        frames.append(per_seed)

    records = pd.concat(frames, ignore_index=True)
    records["Target"] = pd.to_numeric(records["Target"], errors="coerce")
    records["Prediction"] = pd.to_numeric(records["Prediction"], errors="coerce")
    records = records.dropna(subset=["Target", "Prediction"])
    records["Difference"] = records["Prediction"] - records["Target"]
    records["Mean"] = 0.5 * (records["Prediction"] + records["Target"])
    return records[
        [
            "Task",
            "Recording",
            "Method",
            "Seed",
            "Aggregation",
            "SeedCount",
            "Target",
            "Prediction",
            "Difference",
            "Mean",
        ]
    ].reset_index(drop=True)


def _agreement_row(
    frame: pd.DataFrame,
    *,
    method: str,
    task: str,
    scope: str,
) -> dict[str, object]:
    """Analytic Bland-Altman statistics for one seed-ensemble subset."""
    agreement = bland_altman_stats(frame["Target"], frame["Prediction"])
    row: dict[str, object] = {
        "Method": method,
        "Task": task,
        "Scope": scope,
        "Aggregation": "seed_ensemble",
        "CI_basis": "analytic_95pct",
        "N_recordings": int(agreement["N"]),
        "N_seeds": int(pd.Series(frame.get("SeedCount", pd.Series(dtype=float))).max())
        if "SeedCount" in frame.columns and not frame.empty
        else 0,
    }
    for field in BLAND_ALTMAN_FIELDS:
        row[field] = agreement[field]
        row[f"{field}_SD_across_seeds"] = float("nan")
    for field in BLAND_ALTMAN_INTERVALS:
        row[field] = agreement[field]
    return row


def _per_seed_row(
    frame: pd.DataFrame,
    *,
    method: str,
    task: str,
    scope: str,
) -> Optional[dict[str, object]]:
    """Per-seed metrics averaged across seeds (mean and SD), matching Figures 2 and 3."""
    if frame.empty:
        return None
    per_seed: list[dict[str, float]] = []
    recording_counts: list[int] = []
    for _, group in frame.groupby("Seed", sort=True):
        agreement = bland_altman_stats(group["Target"], group["Prediction"])
        recording_counts.append(int(agreement["N"]))
        entry = {field: agreement[field] for field in BLAND_ALTMAN_FIELDS}
        per_seed.append(entry)
    if not per_seed:
        return None
    table = pd.DataFrame(per_seed)
    row: dict[str, object] = {
        "Method": method,
        "Task": task,
        "Scope": scope,
        "Aggregation": "per_seed_mean",
        "CI_basis": "not_applicable_mean_across_seeds",
        "N_recordings": int(np.median(recording_counts)) if recording_counts else 0,
        "N_seeds": int(len(per_seed)),
    }
    for field in BLAND_ALTMAN_FIELDS:
        values = table[field].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        row[field] = float(finite.mean()) if finite.size else float("nan")
        row[f"{field}_SD_across_seeds"] = (
            float(finite.std(ddof=1)) if finite.size > 1 else float("nan")
        )
    for field in BLAND_ALTMAN_INTERVALS:
        row[field] = float("nan")
    return row


def figure4_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Per-task and pooled agreement metrics for both aggregations."""
    if data.empty:
        raise ValueError("Figure 4 summary requires non-empty agreement records.")
    ensemble = data[data["Aggregation"] == "seed_ensemble"]
    per_seed = data[data["Aggregation"] == "per_seed"]
    tasks = [task for task in TASK_ORDER if task in set(data["Task"])]
    tasks.extend(sorted(set(data["Task"]).difference(TASK_ORDER)))
    methods = [method for method in FIGURE4_METHODS if method in set(data["Method"])]

    rows: list[dict[str, object]] = []
    for method in methods:
        for task in tasks:
            ensemble_subset = ensemble[
                (ensemble["Method"] == method) & (ensemble["Task"] == task)
            ]
            if not ensemble_subset.empty:
                rows.append(
                    _agreement_row(ensemble_subset, method=method, task=task, scope="per_task")
                )
            seeded = _per_seed_row(
                per_seed[(per_seed["Method"] == method) & (per_seed["Task"] == task)],
                method=method,
                task=task,
                scope="per_task",
            )
            if seeded is not None:
                rows.append(seeded)
        pooled_ensemble = ensemble[ensemble["Method"] == method]
        if not pooled_ensemble.empty:
            rows.append(
                _agreement_row(
                    pooled_ensemble,
                    method=method,
                    task=POOLED_TASK_LABEL,
                    scope="pooled",
                )
            )
        pooled_seeded = _per_seed_row(
            per_seed[per_seed["Method"] == method],
            method=method,
            task=POOLED_TASK_LABEL,
            scope="pooled",
        )
        if pooled_seeded is not None:
            rows.append(pooled_seeded)
    if not rows:
        raise ValueError("No Figure 4 agreement summary rows could be computed.")
    return pd.DataFrame(rows)


def _format_interval(low: float, high: float) -> str:
    if not np.isfinite(low) or not np.isfinite(high):
        return "CI n/a"
    return f"{low:+.2f}, {high:+.2f}"


# Figure 4 uses the same printed widths (FIGURE_SIZE_PRESETS_MM) and type sizes
# as Figure 3, so every font size below is the printed point size at 100 %.
FIG4_PANEL_HEIGHT_IN = 1.45
FIG4_LEFT_MARGIN_IN = 0.05   # canvas edge to the y-axis label (horizontal headings)
FIG4_RIGHT_IN = 0.05
FIG4_COLUMN_GAP_IN = 0.14    # inner columns show no y tick labels (identical limits)
FIG4_BOTTOM_IN = 0.61
FIG4_XLABEL_OFFSET_IN = 0.30
FIG4_TICK_BAND_IN = 0.28     # panel bottom to below its x tick values
FIG4_ROW_SPACING_IN = 0.12   # x tick values to the next row's statistics
FIG4_STAT_BASE_IN = 0.06     # panel top to the baseline of the lowest statistics line
FIG4_STAT_CAP_IN = 0.12      # cap height of the top statistics line
FIG4_TASK_RULE_GAP_IN = 0.08 # top statistics line to the task rule
FIG4_TASK_TEXT_GAP_IN = 0.05 # task rule to the bottom of the task name
FIG4_LEGEND_GAP_IN = 0.06    # task names to the line legend
FIG4_LEGEND_ROW_IN = 0.22    # height of one legend row
FIG4_TOP_MARGIN_IN = 0.04
FIG4_ROW_HEADING_GAP_IN = 0.08  # panel letters / task names to the method heading above them

# Method row headings: "horizontal" (default; bold, above each row, reaching left
# only as far as the shared y-axis label, which stays the only thing in the left
# margin) or "vertical" (rotated, left of the y-axis label, with a rule spanning
# the row).
FIG4_ROW_HEADING = "horizontal"
# Bias, LoA and n above each panel (False: values are reported in the table).
FIG4_SHOW_STATISTICS = False

# Printed sizes (pt) at 100 %: tick values and panel statistics 11.5 pt as
# requested; nothing smaller than Figure 3 (Arial, set in apply_journal_style).
FIG4_FONT_TICK = 11.5
FIG4_FONT_STAT = 11.5
FIG4_FONT_STAT_MIN = 10.5    # only used if a statistic would not fit its panel
FIG4_FONT_AXIS = 11.5
FIG4_FONT_LEGEND = 11.0
FIG4_FONT_ROW_HORIZONTAL = 12.0
FIG4_POINT_ALPHA = 0.72
FIG4_LOA_COLOR = "#4D4D4D"
FIG4_LOA_STYLE = (0, (3.6, 2.2))
# Zero difference: dark grey, heavy round dots, drawn above the points and
# beneath the bias line so it stays visible next to it.
FIG4_ZERO_COLOR = "#333333"
FIG4_ZERO_WIDTH = 2.0         # dots slightly wider than the bias line
FIG4_ZERO_STYLE = (0, (0.1, 2.2))
FIG4_BIAS_WIDTH = 1.4
FIG4_UNITS = "GRS units"

# Display names in figure labels (manuscript terminology).  The internal keys
# stay unchanged, so catalogue roles and the CSV/XLSX outputs are unaffected.
METHOD_DISPLAY_NAMES = {
    "Absolute regression": "Direct Regression",
    "Exemplar only": "Exemplar-Relative Regression",
}


def method_display_name(method: str) -> str:
    return METHOD_DISPLAY_NAMES.get(method, method)


def _save_on_designed_canvas(fig: plt.Figure, output_base: Path, name: str) -> None:
    """Export at the exact designed size when everything fits on the canvas;
    otherwise fall back to a tight crop so nothing is clipped."""
    width, height = fig.get_size_inches()
    fig.canvas.draw()
    content = fig.get_tightbbox(fig.canvas.get_renderer())
    tolerance = 0.01
    fits = (
        content.x0 >= -tolerance
        and content.y0 >= -tolerance
        and content.x1 <= width + tolerance
        and content.y1 <= height + tolerance
    )
    if not fits:
        warnings.warn(
            f"{name} content extends beyond the designed canvas "
            f"({content.x0:.2f}, {content.y0:.2f}, {content.x1:.2f}, {content.y1:.2f} in "
            f"vs {width:.2f} x {height:.2f} in); saving with a tight bounding box."
        )
    save_figure(fig, output_base, bbox_inches=None if fits else "tight")


def _keep_legend_on_canvas(fig: plt.Figure, legend, x_center_in: float, y_center_in: float) -> None:
    """Shift a centred legend sideways if it would run off the canvas."""
    width, height = fig.get_size_inches()
    fig.canvas.draw()
    box = legend.get_window_extent(fig.canvas.get_renderer())
    x0, x1 = box.x0 / fig.dpi, box.x1 / fig.dpi
    shift = 0.0
    if x1 > width - 0.04:
        shift = (width - 0.04) - x1
    if x0 + shift < 0.04:
        shift = 0.04 - x0
    if shift:
        legend.set_bbox_to_anchor(
            ((x_center_in + shift) / width, y_center_in / height), transform=fig.transFigure
        )


def plot_figure4(
    data: pd.DataFrame,
    output_base: Path,
    *,
    tasks: Sequence[str] = tuple(TASK_ORDER),
    score_label: str = "Annotated GRS",
    demo: bool = False,
    width_in: Optional[float] = None,
    row_heading: Optional[str] = None,
    show_statistics: Optional[bool] = None,
) -> None:
    """Bland-Altman grid; rows are methods and columns are tasks."""
    row_heading = (row_heading or FIG4_ROW_HEADING).lower()
    if row_heading not in ("horizontal", "vertical"):
        raise ValueError(f"row_heading must be 'horizontal' or 'vertical', not {row_heading!r}.")
    show_statistics = FIG4_SHOW_STATISTICS if show_statistics is None else bool(show_statistics)
    if width_in is None:
        for variant_width, variant_base in figure_size_variants(output_base):
            plot_figure4(
                data,
                variant_base,
                tasks=tasks,
                score_label=score_label,
                demo=demo,
                width_in=variant_width,
                row_heading=row_heading,
                show_statistics=show_statistics,
            )
        return

    selected_tasks = [canonical_task(task) for task in tasks]
    selected_tasks = [task for task in selected_tasks if task in set(data["Task"])]
    methods = [method for method in FIGURE4_METHODS if method in set(data["Method"])]
    if not selected_tasks or not methods:
        raise ValueError("Figure 4 requires at least one task and one method.")

    ensemble = data[
        (data["Aggregation"] == "seed_ensemble") & (data["Task"].isin(selected_tasks))
    ].copy()
    if ensemble.empty:
        raise ValueError("Figure 4 requires seed-ensemble agreement records to plot.")

    panel_statistics: dict[tuple[str, str], dict[str, float]] = {}
    for method in methods:
        for task in selected_tasks:
            subset = ensemble[(ensemble["Method"] == method) & (ensemble["Task"] == task)]
            if subset.empty:
                continue
            panel_statistics[(method, task)] = bland_altman_stats(
                subset["Target"], subset["Prediction"]
            )

    # Identical limits in every panel; nothing is drawn inside the axes, so the
    # difference axis needs no extra headroom and is symmetric.
    mean_limits = _square_limits(ensemble["Mean"].to_numpy(dtype=float))
    extremes = [np.abs(ensemble["Difference"].to_numpy(dtype=float))]
    for agreement in panel_statistics.values():
        for field in ("LoA_lower", "LoA_upper"):
            value = agreement[field]
            if np.isfinite(value):
                extremes.append(np.array([abs(value)]))
    stacked = np.concatenate(extremes) if extremes else np.array([1.0])
    stacked = stacked[np.isfinite(stacked)]
    reach = float(stacked.max()) if stacked.size else 1.0
    difference_limits = (-1.12 * reach, 1.12 * reach)

    # -------------------------------------------------------------- layout
    column_count = len(selected_tasks)
    row_count = len(methods)
    width = float(width_in)
    probe = plt.figure(figsize=(width, 2.0))
    y_ticks = [
        value
        for value in MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]).tick_values(*difference_limits)
        if difference_limits[0] - 1e-9 <= value <= difference_limits[1] + 1e-9
    ]
    widest_tick = max(
        (_text_width_in(probe, f"{value:g}".replace("-", "\u2212"), FIG4_FONT_TICK) for value in y_ticks),
        default=0.2,
    )
    # canvas edge | [vertical headings | rule] | y label | tick values | ticks | panel
    left_in = (
        FIG4_LEFT_MARGIN_IN
        + _line_height_in(FIG4_FONT_AXIS)
        + 0.07
        + widest_tick
        + 0.11
    )
    if row_heading == "vertical":
        left_in += 2 * FIG3_FONT_ROW * 1.15 / 72.0 + 0.07 + 0.10
    panel_width = (
        width - left_in - FIG4_RIGHT_IN - (column_count - 1) * FIG4_COLUMN_GAP_IN
    ) / column_count
    if panel_width <= 0.5:
        raise ValueError(f"A {width:.2f} in wide Figure 4 leaves no room for {column_count} panels.")
    panel_height = FIG4_PANEL_HEIGHT_IN

    # Statistics text per panel.  Bias and n share the panel-letter line when
    # that fits the panel width; otherwise n gets its own line.  The LoA pair is
    # written "a to b", or "a, b" if that is too wide.
    # Two decimals on standardized scales; one when any value reaches 10.
    magnitudes = [
        abs(a[field])
        for a in panel_statistics.values()
        for field in ("Bias", "LoA_lower", "LoA_upper")
        if np.isfinite(a[field])
    ]
    digits = 1 if magnitudes and max(magnitudes) >= 10.0 else 2

    def bias_text(agreement: Mapping[str, float]) -> str:
        return f"Bias {_signed(agreement['Bias'], digits, plus=True)}"

    def n_text(agreement: Mapping[str, float]) -> str:
        return f"$n$ = {int(agreement['N'])}"

    def loa_text(agreement: Mapping[str, float], joiner: str) -> Optional[str]:
        if not (np.isfinite(agreement["LoA_lower"]) and np.isfinite(agreement["LoA_upper"])):
            return None
        return (
            f"LoA {_signed(agreement['LoA_lower'], digits, plus=True)}{joiner}"
            f"{_signed(agreement['LoA_upper'], digits, plus=True)}"
        )

    letter_room = _text_width_in(probe, "W", FIG3_FONT_PANEL, "bold") + 0.08

    def widest_loa(joiner: str, size: float) -> float:
        widths = [
            _text_width_in(probe, loa_text(a, joiner), size)
            for a in panel_statistics.values()
            if loa_text(a, joiner) is not None
        ]
        return max(widths, default=0.0)

    stat_font = FIG4_FONT_STAT
    loa_joiner = " to "
    while show_statistics:
        if widest_loa(" to ", stat_font) <= panel_width:
            loa_joiner = " to "
            break
        if widest_loa(", ", stat_font) <= panel_width:
            loa_joiner = ", "
            break
        if stat_font - 0.5 < FIG4_FONT_STAT_MIN - 1e-9:
            loa_joiner = ", "
            break
        stat_font -= 0.5
    if show_statistics and stat_font < FIG4_FONT_STAT:
        print(
            f"[CHECK] Figure 4 ({width * 25.4:.0f} mm): panel statistics reduced to "
            f"{stat_font:g} pt to fit {panel_width:.2f} in panels."
        )
    compact_fits = all(
        letter_room + _text_width_in(probe, f"{bias_text(a)}, {n_text(a)}", stat_font)
        <= panel_width
        for a in panel_statistics.values()
    )
    headings = [
        _wrap_to_width(probe, task, FIG3_FONT_TASK, panel_width, weight="bold")
        for task in selected_tasks
    ]
    plt.close(probe)
    stat_lines = (2 if compact_fits else 3) if show_statistics else 1
    stat_step = _line_height_in(stat_font) * 0.98
    stat_top = FIG4_STAT_BASE_IN + (stat_lines - 1) * stat_step + FIG4_STAT_CAP_IN
    heading_lines = max(heading.count("\n") + 1 for heading in headings)
    rule_raise = stat_top + FIG4_TASK_RULE_GAP_IN
    heading_top = rule_raise + FIG4_TASK_TEXT_GAP_IN + heading_lines * _line_height_in(FIG3_FONT_TASK)
    # Horizontal method headings sit above each row: above the task names in
    # the first row, above the panel letters in the others.
    row_heading_height = _line_height_in(FIG4_FONT_ROW_HORIZONTAL)
    if row_heading == "horizontal":
        first_heading_base = heading_top + FIG4_ROW_HEADING_GAP_IN
        other_heading_base = stat_top + FIG4_ROW_HEADING_GAP_IN
        above_first = first_heading_base + row_heading_height
        above_other = other_heading_base + row_heading_height
    else:
        first_heading_base = other_heading_base = 0.0
        above_first = heading_top
        above_other = stat_top
    legend_line_raise = above_first + FIG4_LEGEND_GAP_IN + FIG4_LEGEND_ROW_IN / 2.0
    legend_method_raise = legend_line_raise + FIG4_LEGEND_ROW_IN
    top_block = legend_method_raise + FIG4_LEGEND_ROW_IN / 2.0 + FIG4_TOP_MARGIN_IN
    row_gap = FIG4_TICK_BAND_IN + FIG4_ROW_SPACING_IN + above_other

    height = (
        top_block + row_count * panel_height + (row_count - 1) * row_gap + FIG4_BOTTOM_IN
    )
    fig = plt.figure(figsize=(width, height))

    def fx(inches: float) -> float:
        return inches / width

    def fy(inches: float) -> float:
        return inches / height

    column_left = [
        left_in + c * (panel_width + FIG4_COLUMN_GAP_IN) for c in range(column_count)
    ]
    row_top = [height - top_block - r * (panel_height + row_gap) for r in range(row_count)]
    row_bottom = [top - panel_height for top in row_top]
    block_center = (column_left[0] + column_left[-1] + panel_width) / 2.0

    def text(x_in: float, y_in: float, content: str, **kwargs) -> plt.Text:
        kwargs.setdefault("color", COLORS["Text"])
        return fig.text(fx(x_in), fy(y_in), content, **kwargs)

    def rule(x0: float, y0: float, x1: float, y1: float) -> None:
        fig.add_artist(
            Line2D(
                [fx(x0), fx(x1)],
                [fy(y0), fy(y1)],
                transform=fig.transFigure,
                color=FIG3_RULE,
                linewidth=0.8,
                solid_capstyle="butt",
            )
        )

    annotated = score_label[:1].lower() + score_label[1:]
    axes = np.empty((row_count, column_count), dtype=object)

    for row_index, method in enumerate(methods):
        color = COLORS[method]
        top_line = row_top[row_index] + FIG4_STAT_BASE_IN + (stat_lines - 1) * stat_step
        for column_index, task in enumerate(selected_tasks):
            left = column_left[column_index]
            ax = fig.add_axes(
                [fx(left), fy(row_bottom[row_index]), fx(panel_width), fy(panel_height)]
            )
            axes[row_index, column_index] = ax
            ax.axhline(
                0.0,
                color=FIG4_ZERO_COLOR,
                linestyle=FIG4_ZERO_STYLE,
                linewidth=FIG4_ZERO_WIDTH,
                dash_capstyle="round",
                zorder=4.5,
            )
            subset = ensemble[(ensemble["Method"] == method) & (ensemble["Task"] == task)]
            if not subset.empty:
                ax.scatter(
                    subset["Mean"].to_numpy(dtype=float),
                    subset["Difference"].to_numpy(dtype=float),
                    s=22,
                    marker="o",
                    facecolor=color,
                    edgecolor="#333333",
                    linewidth=0.4,
                    alpha=FIG4_POINT_ALPHA,
                    zorder=3,
                )
            agreement = panel_statistics.get((method, task))
            if agreement is not None:
                for field in ("LoA_lower", "LoA_upper"):
                    if np.isfinite(agreement[field]):
                        ax.axhline(
                            agreement[field],
                            color=FIG4_LOA_COLOR,
                            linestyle=FIG4_LOA_STYLE,
                            linewidth=1.05,
                            zorder=4,
                        )
                if np.isfinite(agreement["Bias"]):
                    ax.axhline(
                        agreement["Bias"],
                        color=color,
                        linewidth=FIG4_BIAS_WIDTH,
                        solid_capstyle="butt",
                        zorder=5,
                    )

                # Optional statistics above the panel, right-aligned, top to
                # bottom: bias (and n when it fits), LoA, then n if needed.
                lines = [] if not show_statistics else [
                    f"{bias_text(agreement)}, {n_text(agreement)}"
                    if compact_fits
                    else bias_text(agreement)
                ]
                loa = loa_text(agreement, loa_joiner) if show_statistics else None
                if loa is not None:
                    lines.append(loa)
                if show_statistics and not compact_fits:
                    lines.append(n_text(agreement))
                for line_index, line in enumerate(lines):
                    text(
                        left + panel_width,
                        top_line - line_index * stat_step,
                        line,
                        ha="right",
                        va="baseline",
                        fontsize=stat_font,
                    )

            ax.set_xlim(*mean_limits)
            ax.set_ylim(*difference_limits)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            style_axes(ax)
            ax.tick_params(axis="both", labelsize=FIG4_FONT_TICK, length=3.5, width=0.8, pad=3.0)
            if column_index > 0:
                ax.tick_params(axis="y", labelleft=False)

            # Panel letter at the upper-left corner of every panel.
            text(
                left,
                top_line,
                panel_letter(row_index * column_count + column_index),
                ha="left",
                va="baseline",
                fontsize=FIG3_FONT_PANEL,
                fontweight="bold",
            )

    # Task headings centred over their columns, each with a rule spanning the
    # panel width (the same convention as Figure 3).
    for column_index, heading in enumerate(headings):
        left = column_left[column_index]
        text(
            left + panel_width / 2.0,
            row_top[0] + rule_raise + FIG4_TASK_TEXT_GAP_IN,
            heading,
            ha="center",
            va="bottom",
            multialignment="center",
            linespacing=1.05,
            fontsize=FIG3_FONT_TASK,
            fontweight="bold",
        )
        rule(left, row_top[0] + rule_raise, left + panel_width, row_top[0] + rule_raise)

    # Shared x-axis label (tick values are shown on every row).
    text(
        block_center,
        row_bottom[-1] - FIG4_XLABEL_OFFSET_IN,
        f"Mean of predicted and {annotated} ({FIG4_UNITS})",
        ha="center",
        va="top",
        fontsize=FIG4_FONT_AXIS,
    )

    # Two legend lines: method colours (as in Figure 2), then the line types.
    method_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=6.0,
            markerfacecolor=mpl_colors.to_rgba(COLORS[method], FIG4_POINT_ALPHA),
            markeredgecolor="#333333",
            markeredgewidth=0.5,
            label=method_display_name(method),
        )
        for method in methods
    ]
    bias_handle = tuple(
        Line2D([0], [0], color=COLORS[method], linewidth=FIG4_BIAS_WIDTH) for method in methods
    )
    line_handles = [
        bias_handle,
        Line2D([0], [0], color=FIG4_LOA_COLOR, linestyle=FIG4_LOA_STYLE, linewidth=1.05),
        Line2D(
            [0],
            [0],
            color=FIG4_ZERO_COLOR,
            linestyle=FIG4_ZERO_STYLE,
            linewidth=FIG4_ZERO_WIDTH,
            dash_capstyle="round",
        ),
    ]
    line_labels = [
        "Bias (mean difference)",
        "95% limits of agreement (LoA)" if show_statistics else "95% limits of agreement",
        "Zero difference",
    ]
    common_legend = dict(
        loc="center",
        bbox_transform=fig.transFigure,
        frameon=False,
        fontsize=FIG4_FONT_LEGEND,
        handletextpad=0.5,
        borderaxespad=0.0,
    )
    method_y = row_top[0] + legend_method_raise
    line_y = row_top[0] + legend_line_raise
    first_legend = fig.legend(
        handles=method_handles,
        bbox_to_anchor=(fx(block_center), fy(method_y)),
        ncol=len(method_handles),
        columnspacing=2.0,
        **common_legend,
    )
    fig.add_artist(first_legend)
    second_legend = fig.legend(
        handles=line_handles,
        labels=line_labels,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.15)},
        handlelength=2.0,
        bbox_to_anchor=(fx(block_center), fy(line_y)),
        ncol=len(line_handles),
        columnspacing=1.1,
        **common_legend,
    )
    _keep_legend_on_canvas(fig, first_legend, block_center, method_y)
    _keep_legend_on_canvas(fig, second_legend, block_center, line_y)

    # Shared y-axis label spanning both rows, then the method row headings to
    # its left, each with a vertical rule spanning its panel height.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tick_left_in = min(
        min(
            (label.get_window_extent(renderer).x0 for label in ax.get_yticklabels() if label.get_text()),
            default=ax.get_window_extent(renderer).x0,
        )
        / fig.dpi
        for ax in axes[:, 0]
    )
    ylabel = text(
        tick_left_in - 0.07,
        (row_top[0] + row_bottom[-1]) / 2.0,
        f"Predicted \u2212 {annotated} ({FIG4_UNITS})",
        rotation=90,
        ha="right",
        va="center",
        fontsize=FIG4_FONT_AXIS,
    )
    fig.canvas.draw()
    ylabel_box = ylabel.get_window_extent(fig.canvas.get_renderer())
    ylabel_left = ylabel_box.x0 / fig.dpi
    heading_left = ylabel_box.x1 / fig.dpi + 0.06
    for row_index, method in enumerate(methods):
        name = method_display_name(method)
        if row_heading == "horizontal":
            text(
                heading_left,
                row_top[row_index] + (first_heading_base if row_index == 0 else other_heading_base),
                name,
                ha="left",
                va="bottom",
                fontsize=FIG4_FONT_ROW_HORIZONTAL,
                fontweight="bold",
            )
            continue
        rule_x = ylabel_left - 0.10
        rule(rule_x, row_bottom[row_index], rule_x, row_top[row_index])
        heading = "\n".join(name.rsplit(" ", 1)) if " " in name else name
        text(
            rule_x - 0.07,
            (row_top[row_index] + row_bottom[row_index]) / 2.0,
            heading,
            rotation=90,
            ha="right",
            va="center",
            multialignment="center",
            linespacing=1.15,
            fontsize=FIG3_FONT_ROW,
            fontweight="bold",
        )

    if demo:
        text(
            0.05,
            height - 0.05,
            "DEMO DATA",
            ha="left",
            va="top",
            fontsize=FIG4_FONT_STAT,
            fontweight="bold",
            color="#A00000",
        )
    _audit_figure_text(fig, "Figure 4")
    _save_on_designed_canvas(fig, output_base, "Figure 4")


# ---------------------------------------------------------------------------
# Demo data and command line
# ---------------------------------------------------------------------------


def make_demo_figure2_data(seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    method_noise = {
        "Balloon Resection": (0.64, 0.53),
        "Peg Transfer": (0.55, 0.48),
        "Suture & Knot": (0.72, 0.56),
        "Circle Cutting": (0.76, 0.67),
    }
    for task_index, (task, (absolute_noise, exemplar_noise)) in enumerate(
        method_noise.items()
    ):
        count = 48 + task_index
        target = rng.normal(0.0, 1.0, count)
        for method, noise in (
            ("Absolute regression", absolute_noise),
            ("Exemplar only", exemplar_noise),
        ):
            prediction = target + rng.normal(0.0, noise, count)
            for recording_index in range(count):
                rows.append(
                    {
                        "Task": task,
                        "Recording": f"demo_{task_index}_{recording_index:03d}",
                        "Target": target[recording_index],
                        "Prediction": prediction[recording_index],
                        "AbsoluteError": abs(
                            target[recording_index] - prediction[recording_index]
                        ),
                        "Method": method,
                        "SeedCount": 3,
                    }
                )
    return pd.DataFrame(rows)


def make_demo_figure3_data(seed: int = 2027) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for task, count in (
        ("Balloon Resection", 51),
        ("Peg Transfer", 52),
        ("Suture & Knot", 50),
    ):
        target = np.linspace(-2.7, 2.0, count) + rng.normal(0, 0.18, count)
        if task == "Balloon Resection":
            duration = np.clip(250 - 24 * target + rng.normal(0, 75, count), 75, 430)
            slope, intercept = np.polyfit(duration, target, 1)
            duration_only = intercept + slope * duration
            final = 0.89 * target + rng.normal(0, 0.46, count)
        elif task == "Peg Transfer":
            duration = np.clip(275 - 49 * target + rng.normal(0, 38, count), 80, 480)
            slope, intercept = np.polyfit(duration, target, 1)
            duration_only = intercept + slope * duration
            final = 0.90 * target + rng.normal(0, 0.38, count)
        else:
            duration = np.clip(330 - 62 * target + rng.normal(0, 18, count), 105, 520)
            slope, intercept = np.polyfit(duration, target, 1)
            duration_only = intercept + slope * duration
            final = duration_only + rng.normal(0, 0.08, count)
        for index in range(count):
            rows.append(
                {
                    "Task": task,
                    "Recording": f"demo_{_key(task)}_{index:03d}",
                    "Target": target[index],
                    "DurationOnlyPrediction": duration_only[index],
                    "ResidualFinalPrediction": final[index],
                    "Duration": duration[index],
                    "SeedCount": 3,
                }
            )
    return pd.DataFrame(rows)


def make_demo_figure4_data(seed: int = 2028) -> pd.DataFrame:
    """Synthetic per-seed runs pushed through :func:`build_figure4_data`."""
    rng = np.random.default_rng(seed)
    absolute_rows: list[dict[str, object]] = []
    exemplar_rows: list[dict[str, object]] = []
    profiles = (
        ("Balloon Resection", 0.64, 0.53, 0.04, -0.22),
        ("Peg Transfer", 0.55, 0.48, -0.06, 0.31),
        ("Suture & Knot", 0.72, 0.56, 0.11, -0.35),
        ("Circle Cutting", 0.76, 0.67, 0.02, 0.44),
    )
    for task_index, (task, absolute_noise, exemplar_noise, absolute_bias, exemplar_bias) in enumerate(
        profiles
    ):
        count = 46 + task_index
        target = rng.normal(0.0, 1.0, count)
        for run_seed in (0, 1, 2):
            absolute_prediction = (
                target + absolute_bias + rng.normal(0.0, absolute_noise, count)
            )
            exemplar_prediction = (
                0.92 * target + exemplar_bias + rng.normal(0.0, exemplar_noise, count)
            )
            for recording_index in range(count):
                recording = f"demo_{task_index}_{recording_index:03d}"
                absolute_rows.append(
                    {
                        "Task": task,
                        "Recording": recording,
                        "Target": float(target[recording_index]),
                        "Prediction": float(absolute_prediction[recording_index]),
                        "Seed": run_seed,
                        "Method": "Absolute regression",
                    }
                )
                exemplar_rows.append(
                    {
                        "Task": task,
                        "Recording": recording,
                        "Target": float(target[recording_index]),
                        "Prediction": float(exemplar_prediction[recording_index]),
                        "Seed": run_seed,
                        "Method": "Exemplar only",
                    }
                )
    return build_figure4_data(pd.DataFrame(absolute_rows), pd.DataFrame(exemplar_rows))


def _required_path_summary(catalogue: pd.DataFrame, roles: Sequence[str]) -> list[str]:
    missing = []
    for role in roles:
        rows = catalogue[catalogue["input_role"] == role]
        for _, row in rows.iterrows():
            if not str(row.get("predictions_file", "")).strip() and not str(
                row.get("run_directory", "")
            ).strip():
                missing.append(f"{role}: {row['task']} / seed {row['seed']}")
    return missing


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue-csv", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("LASANA_Paper_Figures"))
    parser.add_argument(
        "--figure4-row-headings",
        choices=("horizontal", "vertical"),
        default=None,
        help="Figure 4 method headings: horizontal above each row (default, "
        "FIG4_ROW_HEADING) or vertical at the left of each row.",
    )
    parser.add_argument(
        "--figure2-tasks",
        nargs="+",
        default=list(TASK_ORDER),
        help="Task groups retained in Figures 2 and 4, in display order.",
    )
    parser.add_argument(
        "--figure3-tasks",
        nargs=3,
        default=list(FIGURE3_TASKS),
        metavar=("TASK_1", "TASK_2", "TASK_3"),
        help="Three task columns for Figure 3, in display order.",
    )
    parser.add_argument(
        "--score-label",
        default="Annotated GRS",
        help="Axis label for the target score scale, e.g. 'Standardized annotated GRS'.",
    )
    parser.add_argument("--skip-figure2", action="store_true")
    parser.add_argument("--skip-figure3", action="store_true")
    parser.add_argument("--skip-figure4", action="store_true")
    parser.add_argument(
        "--no-figure3-baseline-annotation",
        action="store_true",
        help="Drop the duration-versus-GRS Spearman annotation from Figure 3 row 1.",
    )
    parser.add_argument("--skip-bootstrap", action="store_true")
    parser.add_argument("--skip-duration-control", action="store_true")
    parser.add_argument(
        "--duration-control-comparisons",
        nargs="*",
        default=list(DURATION_CONTROL_COMPARISONS),
        help=(
            "Paired comparisons as reference_role:comparison_role. Deltas are "
            "comparison minus reference."
        ),
    )
    parser.add_argument(
        "--pooled-exclude-tasks",
        nargs="*",
        default=list(POOLED_EXCLUDED_TASKS),
        help=(
            "Tasks dropped from the pooled row of the duration comparisons only; "
            "their per-task rows are still reported. Pass with no values to keep all."
        ),
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=BOOTSTRAP_RESAMPLES,
        help="Paired bootstrap resamples for the Figure 2 CCC comparison.",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=BOOTSTRAP_SEED,
        help="Seed for the Figure 2 paired bootstrap.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail when any expected task/seed path for the selected figures is empty.",
    )
    parser.add_argument("--demo", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    apply_journal_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.demo:
        figure2_data = make_demo_figure2_data()
        figure3_data = make_demo_figure3_data()
        figure2_data.to_csv(
            args.output_dir / "Figure2_recording_absolute_errors_DEMO.csv", index=False
        )
        figure2_summary(figure2_data).to_csv(
            args.output_dir / "Figure2_recording_error_summary_DEMO.csv", index=False
        )
        if not args.skip_bootstrap:
                run_figure2_bootstrap(
                        figure2_data,
                        args.output_dir / "Figure2_paired_bootstrap.xlsx",
                        resamples=args.bootstrap_resamples,
                        seed=args.bootstrap_seed,
                        pooled_exclusions=args.pooled_exclude_tasks,
                    )
        figure3_data.to_csv(args.output_dir / "Figure3_duration_residual_predictions_DEMO.csv", index=False)
        figure4_data = make_demo_figure4_data()
        figure4_data.to_csv(
            args.output_dir / "Figure4_agreement_records_DEMO.csv", index=False
        )
        figure4_summary(figure4_data).to_csv(
            args.output_dir / "Figure4_agreement_summary_DEMO.csv", index=False
        )
        if not args.skip_figure2:
            plot_figure2(
                figure2_data,
                args.output_dir / "Figure2_Absolute_vs_Exemplar_Error_Distributions_DEMO",
                tasks=args.figure2_tasks,
                demo=True,
            )
        if not args.skip_figure3:
            plot_figure3(
                figure3_data,
                args.output_dir / "Figure3_Duration_Residual_Comparison_DEMO",
                tasks=args.figure3_tasks,
                score_label=args.score_label,
                annotate_baseline=not args.no_figure3_baseline_annotation,
                demo=True,
            )
        if not args.skip_figure4:
            plot_figure4(
                figure4_data,
                args.output_dir / "Figure4_BlandAltman_DEMO",
                tasks=args.figure2_tasks,
                score_label=args.score_label,
                demo=True,
                row_heading=args.figure4_row_headings,
            )
        print(f"Created journal-style demo outputs in {args.output_dir.resolve()}")
        return

    if args.catalogue_csv is None:
        raise ValueError("--catalogue-csv is required unless --demo is used.")
    if not args.catalogue_csv.is_file():
        raise FileNotFoundError(args.catalogue_csv)
    catalogue = read_catalogue(args.catalogue_csv)
    figure2_task_set = {canonical_task(task) for task in args.figure2_tasks}
    figure3_task_set = {canonical_task(task) for task in args.figure3_tasks}
    figure2_catalogue = catalogue[catalogue["task"].isin(figure2_task_set)].copy()
    figure3_catalogue = catalogue[catalogue["task"].isin(figure3_task_set)].copy()

    if args.strict:
        missing_paths: list[str] = []
        if not args.skip_figure2 or not args.skip_figure4:
            missing_paths.extend(
                _required_path_summary(
                    figure2_catalogue,
                    [
                        "absolute_full",
                        "exemplar_full",
                    ],
                )
            )
        if not args.skip_figure3:
            missing_paths.extend(
                _required_path_summary(
                    figure3_catalogue,
                    ["duration_residual_absolute"],
                )
            )
        if missing_paths:
            preview = "\n  - ".join(missing_paths[:20])
            raise ValueError(
                "The reviewed catalogue still has empty paths:\n  - "
                f"{preview}\nFill these rows or run without --strict for partial discovery."
            )

    failures: list[str] = []
    if not args.skip_figure2:
        try:
            absolute, missing_absolute = load_run_role(
                figure2_catalogue, args.catalogue_csv, "absolute_full"
            )
            exemplar, missing_exemplar = load_run_role(
                figure2_catalogue, args.catalogue_csv, "exemplar_full"
            )
            if missing_absolute:
                warnings.warn(
                    f"Figure 2 missing absolute inputs: {', '.join(missing_absolute)}"
                )
            if missing_exemplar:
                warnings.warn(
                    f"Figure 2 missing exemplar inputs: {', '.join(missing_exemplar)}"
                )
            figure2_data = build_figure2_data(absolute, exemplar)
            figure2_data.to_csv(
                args.output_dir / "Figure2_recording_absolute_errors.csv", index=False
            )
            figure2_summary(figure2_data).to_csv(
                args.output_dir / "Figure2_recording_error_summary.csv", index=False
            )
            plot_figure2(
                figure2_data,
                args.output_dir / "Figure2_Absolute_vs_Exemplar_Error_Distributions",
                tasks=args.figure2_tasks,
            )
            if not args.skip_bootstrap:
                try:
                    run_figure2_bootstrap(
                        figure2_data,
                        args.output_dir / "Figure2_paired_bootstrap.xlsx",
                        catalogue=figure2_catalogue,
                        catalogue_path=args.catalogue_csv,
                        resamples=args.bootstrap_resamples,
                        seed=args.bootstrap_seed,
                        pooled_exclusions=args.pooled_exclude_tasks,
                    )
                except Exception as error:
                    failures.append(f"Figure 2 paired bootstrap: {error}")
        except Exception as error:
            failures.append(f"Figure 2: {error}")

    if not args.skip_figure3:
        try:
            residual, missing_residual = load_run_role(
                figure3_catalogue, args.catalogue_csv, "duration_residual_absolute"
            )
            if missing_residual:
                warnings.warn(f"Figure 3 missing residual inputs: {', '.join(missing_residual)}")
            external = load_external_duration_baselines(
                figure3_catalogue, args.catalogue_csv
            )
            figure3_data = build_figure3_data(residual, external)
            figure3_data.to_csv(
                args.output_dir / "Figure3_duration_residual_predictions.csv", index=False
            )
            plot_figure3(
                figure3_data,
                args.output_dir / "Figure3_Duration_Residual_Comparison",
                tasks=args.figure3_tasks,
                score_label=args.score_label,
                annotate_baseline=not args.no_figure3_baseline_annotation,
            )
        except Exception as error:
            failures.append(f"Figure 3: {error}")

    if not args.skip_figure4:
        try:
            absolute_agreement, missing_absolute_agreement = load_run_role(
                figure2_catalogue, args.catalogue_csv, "absolute_full"
            )
            exemplar_agreement, missing_exemplar_agreement = load_run_role(
                figure2_catalogue, args.catalogue_csv, "exemplar_full"
            )
            if missing_absolute_agreement:
                warnings.warn(
                    "Figure 4 missing absolute inputs: "
                    f"{', '.join(missing_absolute_agreement)}"
                )
            if missing_exemplar_agreement:
                warnings.warn(
                    "Figure 4 missing exemplar inputs: "
                    f"{', '.join(missing_exemplar_agreement)}"
                )
            figure4_data = build_figure4_data(absolute_agreement, exemplar_agreement)
            figure4_data.to_csv(
                args.output_dir / "Figure4_agreement_records.csv", index=False
            )
            figure4_summary(figure4_data).to_csv(
                args.output_dir / "Figure4_agreement_summary.csv", index=False
            )
            plot_figure4(
                figure4_data,
                args.output_dir / "Figure4_BlandAltman",
                tasks=args.figure2_tasks,
                score_label=args.score_label,
                row_heading=args.figure4_row_headings,
            )
        except Exception as error:
            failures.append(f"Figure 4: {error}")

    if not args.skip_duration_control:
        try:
            run_duration_control_bootstrap(
                catalogue,
                args.catalogue_csv,
                args.output_dir / "DurationControl_paired_bootstrap.xlsx",
                comparisons=args.duration_control_comparisons,
                resamples=args.bootstrap_resamples,
                seed=args.bootstrap_seed,
                pooled_exclusions=args.pooled_exclude_tasks,
            )
        except Exception as error:
            failures.append(f"Duration-control bootstrap: {error}")

    if failures:
        joined = "\n".join(f"- {failure}" for failure in failures)
        raise RuntimeError(
            "Some figures could not be created. Review the catalogue paths:\n" + joined
        )
    print(f"Created Figures 2 to 4 in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
