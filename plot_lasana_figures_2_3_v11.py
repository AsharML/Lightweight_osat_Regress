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
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Manuscript visual system
# ---------------------------------------------------------------------------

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
    "Exemplar only": "#E69F00",
    "Mean fusion + consistency": "#009E73",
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
POOLED_EXCLUDED_TASKS = ("Circle Cutting",)

DURATION_CONTROL_COMPARISONS = (
    "absolute_full:absolute_control",
    "exemplar_full:exemplar_control",
    "absolute_control:exemplar_control",
    "duration_only_external:duration_residual_absolute",
)


def apply_journal_style() -> None:
    """Match the restrained typography and export system used by Blueprint."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": FIGURE_SERIF_FONTS,
            "mathtext.fontset": "stix",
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


def panel_label(ax: plt.Axes, label: str, x: float = -0.13, y: float = 1.055) -> None:
    shown = label if label.startswith("(") else f"({label})"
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


def save_figure(fig: plt.Figure, output_base: Path) -> None:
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
            bbox_inches="tight",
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
    if direct_prediction is not None:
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

                if baseline.empty:
                    raise ValueError("No external duration-baseline predictions were loaded.")
                if "Target" not in baseline.columns:
                    raise ValueError("External baseline predictions must include target GRS.")

                # Prevent different baseline types from being combined within a task.
                if "BaselineType" in baseline.columns:
                    types_per_task = baseline.groupby("Task")["BaselineType"].nunique()
                    if (types_per_task > 1).any():
                        raise ValueError("Use one external baseline type per task in each run.")

                # Allow identical repeated rows, but reject conflicting predictions or targets.
                values_per_recording = baseline.groupby(["Task", "Recording"])[
                    ["DurationPrediction", "Target"]
                ].nunique(dropna=False)

                if (values_per_recording > 1).any().any():
                    raise ValueError("Conflicting external baseline rows for the same recording.")

                baseline = baseline.drop_duplicates(["Task", "Recording"])

                paired = build_paired_comparison(
                    reference=baseline.rename(columns={"DurationPrediction": "Prediction"}),
                    comparison=residual,
                    reference_label="Duration only",
                    comparison_label=comparison_label,
                )
                # baseline = load_external_duration_baselines(catalogue, catalogue_path)
                # paired = build_figure3_comparison(
                #     build_figure3_data(residual, baseline)
                # )
                # comparison_label = "Duration + video residual (absolute)"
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
                # sections[f"{reference_role}_vs_{comparison_role}"[:31]] = table
                sections[f"{len(sections) + 1:02d}_{reference_role}_vs_{comparison_role}"[:31]
                ] = table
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
        # sections[f"{reference_role}_vs_{comparison_role}"[:31]] = table
        sections[f"{len(sections) + 1:02d}_{reference_role}_vs_{comparison_role}"[:31]
        ] = table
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
    tasks: Sequence[str] = (
        "Balloon Resection",
        "Peg Transfer",
        "Suture & Knot",
        "Circle Cutting",
    ),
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


def plot_figure3(
    data: pd.DataFrame,
    output_base: Path,
    *,
    tasks: Sequence[str] = (
        "Balloon Resection",
        "Peg Transfer",
        "Suture & Knot",
    ),
    score_label: str = "Annotated GRS",
    annotate_baseline: bool = True,
    demo: bool = False,
) -> None:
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

    fig = plt.figure(figsize=(11.25, 12.20))
    
    # A 7-row grid explicitly separates plots, text labels, and spacing
    grid = fig.add_gridspec(
        7,
        4,
        width_ratios=[0.22, 1.0, 1.0, 1.0],
        # Rows: Plot 1, Label 1, Plot 2, Spacer, Plot 3, Label 2, Colorbars
        height_ratios=[1.0, 0.18, 1.0, 0.18, 1.0, 0.11, 0.05],
        left=0.08,   # Increased to give labels A,B,C more room
        right=0.98,
        bottom=0.045,
        top=0.94,
        hspace=0.20,
        wspace=0.18,
    )
    
    axes = np.empty((3, 3), dtype=object)
    row_labels = [
        "Observed\nrelationship",
        "Duration-only\nprediction",
        "Duration + video\nresidual",
    ]

    plot_grid_rows = [0, 2, 4]
    for grid_row, label in zip(plot_grid_rows, row_labels):
        label_axis = fig.add_subplot(grid[grid_row, 0])
        label_axis.axis("off")
        label_axis.text(
            0.40,
            0.5,
            label,
            transform=label_axis.transAxes,
            ha="right",
            va="center",
            fontsize=FONT_LABEL,
            fontweight="bold",
            color=COLORS["Text"],
            linespacing=1.15,
        )

    for column, task in enumerate(selected_tasks):
        task_rows = work[work["Task"] == task]
        duration_min = float(task_rows["Duration"].min())
        duration_max = float(task_rows["Duration"].max())
        if np.isclose(duration_min, duration_max):
            duration_max = duration_min + 1.0
        normalization = mpl_colors.Normalize(vmin=duration_min, vmax=duration_max)
        colormap = plt.get_cmap("viridis")
        task_color = TASK_COLORS.get(task, COLORS["Absolute regression"])

        # Row 1 (Grid 0): observed score-duration relationship
        observed_axis = fig.add_subplot(grid[0, column + 1])
        axes[0, column] = observed_axis
        observed_axis.scatter(
            task_rows["Duration"],
            task_rows["Target"],
            s=35,
            color=task_color,
            alpha=0.66,
            edgecolors="#222222",
            linewidths=0.38,
            zorder=3,
        )
        ordered = task_rows.sort_values("Duration")
        observed_axis.plot(
            ordered["Duration"],
            ordered["DurationOnlyPrediction"],
            color="#555555",
            linewidth=1.35,
            zorder=2,
        )
        
        observed_axis.set_ylim(*score_limits)
        observed_axis.set_box_aspect(1.0)
        observed_axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
        observed_axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        if annotate_baseline:
            duration_score_rho = spearman_correlation(
                task_rows["Duration"], task_rows["Target"]
            )
            observed_axis.text(
                0.955,
                0.955,
                f"$\\rho$ = {duration_score_rho:.2f}\n$n$ = {len(task_rows)}",
                transform=observed_axis.transAxes,
                ha="right",
                va="top",
                fontsize=FONT_SMALL,
                color=COLORS["Text"],
            )
        observed_axis.set_title(task, fontweight="bold", pad=15)
        if column == 0:
            observed_axis.set_ylabel(score_label, labelpad=7)
        style_axes(observed_axis)
        
        panel_label(observed_axis, chr(ord("A") + column), x=-0.15, y=1.12)

        # Rows 2 and 3 (Grid 2 and 4)
        prediction_rows = [
            ("DurationOnlyPrediction", 2, 1),
            ("ResidualFinalPrediction", 4, 2),
        ]
        for prediction_column, grid_row, logical_row in prediction_rows:
            ax = fig.add_subplot(grid[grid_row, column + 1])
            axes[logical_row, column] = ax
            ax.scatter(
                task_rows["Target"],
                task_rows[prediction_column],
                c=task_rows["Duration"],
                cmap=colormap,
                norm=normalization,
                s=37,
                alpha=0.88,
                edgecolors="#222222",
                linewidths=0.42,
                zorder=3,
            )
            ax.plot(
                score_limits,
                score_limits,
                color="#777777",
                linestyle=(0, (3.0, 2.4)),
                linewidth=1.0,
                zorder=1,
            )
            
            ax.set_xlim(*score_limits)
            ax.set_ylim(*score_limits)
            ax.set_aspect("equal", adjustable="box")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))

            if logical_row == 1:
                ax.tick_params(labelbottom=False)
            if column == 0:
                ax.set_ylabel("Predicted GRS", labelpad=7)
            style_axes(ax)
            
            panel_index = logical_row * len(selected_tasks) + column
            panel_label(ax, chr(ord("A") + panel_index), x=-0.15, y=1.12)

        color_axis = fig.add_subplot(grid[6, column + 1])
        scalar = plt.cm.ScalarMappable(norm=normalization, cmap=colormap)
        colorbar = fig.colorbar(scalar, cax=color_axis, orientation="horizontal")
        colorbar.set_ticks([duration_min, (duration_min + duration_max) / 2.0, duration_max])
        colorbar.ax.xaxis.set_major_formatter(plt.FormatStrFormatter("%.0f"))
        if column == 1:
            colorbar.set_label("Recording duration (s)", fontsize=FONT_LABEL, labelpad=4)
        colorbar.ax.tick_params(labelsize=FONT_TICK, length=2.5, width=0.7)
        colorbar.outline.set_edgecolor(COLORS["Structure"])
        colorbar.outline.set_linewidth(0.7)

    duration_label_axis = fig.add_subplot(grid[1, 1:])
    duration_label_axis.axis("off")
    duration_label_axis.text(
        0.5,
        0.25, # Lowered to pull text away from Plot 1 x-axis ticks
        "Recording duration (s)",
        ha="center",
        va="center",
        fontsize=FONT_LABEL,
        color=COLORS["Text"],
    )
    
    score_label_axis = fig.add_subplot(grid[5, 1:])
    score_label_axis.axis("off")
    score_label_axis.text(
        0.5,
        0.10, # Lowered to avoid Plot 3 x-ticks and bring closer to colorbars
        score_label,
        ha="center",
        va="center",
        fontsize=FONT_LABEL,
        color=COLORS["Text"],
    )
    
    # Blank axes to fill out the grid matrix
    for grid_row in (1, 3, 5, 6):
        blank_axis = fig.add_subplot(grid[grid_row, 0])
        blank_axis.axis("off")
        
    if demo:
        fig.text(
            0.985,
            0.018,
            "DEMO DATA",
            ha="right",
            va="bottom",
            fontsize=FONT_SMALL,
            fontweight="bold",
            color="#A00000",
        )
    save_figure(fig, output_base)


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


def plot_figure4(
    data: pd.DataFrame,
    output_base: Path,
    *,
    tasks: Sequence[str] = (
        "Balloon Resection",
        "Peg Transfer",
        "Suture & Knot",
        "Circle Cutting",
    ),
    score_label: str = "Annotated GRS",
    demo: bool = False,
) -> None:
    """Bland-Altman grid; rows are methods and columns are tasks."""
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
    per_seed = data[
        (data["Aggregation"] == "per_seed") & (data["Task"].isin(selected_tasks))
    ].copy()

    panel_statistics: dict[tuple[str, str], dict[str, float]] = {}
    for method in methods:
        for task in selected_tasks:
            subset = ensemble[(ensemble["Method"] == method) & (ensemble["Task"] == task)]
            if subset.empty:
                continue
            panel_statistics[(method, task)] = bland_altman_stats(
                subset["Target"], subset["Prediction"]
            )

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
    difference_limits = (-1.16 * reach, 1.50 * reach)

    column_count = len(selected_tasks)
    fig = plt.figure(figsize=(0.95 + 3.20 * column_count, 3.85 * len(methods) + 1.05))
    grid = fig.add_gridspec(
        len(methods) + 1,
        column_count + 1,
        width_ratios=[0.16] + [1.0] * column_count,
        height_ratios=[1.0] * len(methods) + [0.12],
        left=0.105,
        right=0.985,
        bottom=0.075,
        top=0.895,
        hspace=0.42,
        wspace=0.17,
    )

    row_anchors: list[plt.Axes] = []
    for row_index, method in enumerate(methods):
        label_axis = fig.add_subplot(grid[row_index, 0])
        label_axis.axis("off")
        for column_index, task in enumerate(selected_tasks):
            ax = fig.add_subplot(grid[row_index, column_index + 1])
            subset = ensemble[(ensemble["Method"] == method) & (ensemble["Task"] == task)]
            color = COLORS[method]
            ax.axhline(0.0, color="#777777", linestyle=(0, (1.4, 2.4)), linewidth=0.9, zorder=1)
            if not subset.empty:
                ax.scatter(
                    subset["Mean"].to_numpy(dtype=float),
                    subset["Difference"].to_numpy(dtype=float),
                    s=31,
                    marker="o",
                    facecolor=color,
                    edgecolor="#333333",
                    linewidth=0.35,
                    alpha=0.52,
                    zorder=4,
                )
            agreement = panel_statistics.get((method, task))
            if agreement is not None:
                for field in ("LoA_lower", "LoA_upper"):
                    if np.isfinite(agreement[field]):
                        ax.axhline(
                            agreement[field],
                            color="#555555",
                            linestyle=(0, (3.0, 2.4)),
                            linewidth=1.1,
                            zorder=5,
                        )
                if np.isfinite(agreement["Bias"]):
                    ax.axhline(agreement["Bias"], color=color, linewidth=1.7, zorder=6)
                annotation_lines = [f"bias = {agreement['Bias']:+.2f}"]
                for field, label in (
                    ("LoA_lower", "lower LoA"),
                    ("LoA_upper", "upper LoA"),
                ):
                    if np.isfinite(agreement[field]):
                        annotation_lines.append(f"{label} = {agreement[field]:+.2f}")
                annotation_lines.append(f"$n$ = {int(agreement['N'])}")
                annotation = "\n".join(annotation_lines)
                ax.text(
                    0.035,
                    0.965,
                    annotation,
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=FONT_SMALL - 3,
                    color=COLORS["Text"],
                    linespacing=1.25,
                )
            ax.set_xlim(*mean_limits)
            ax.set_ylim(*difference_limits)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            if row_index == 0:
                ax.set_title(task, fontweight="bold", pad=15)
            if row_index < len(methods) - 1:
                ax.tick_params(labelbottom=False)
            if column_index == 0:
                ax.set_ylabel(f"Predicted \u2212 {score_label}", labelpad=7)
                row_anchors.append(ax)
            else:
                ax.tick_params(labelleft=False)
            style_axes(ax)
            panel_label(
                ax,
                chr(ord("A") + row_index * column_count + column_index),
                x=-0.15,
                y=1.12,
            )

    for method, anchor in zip(methods, row_anchors):
        position = anchor.get_position()
        fig.text(
            0.014,
            0.5 * (position.y0 + position.y1),
            method.replace(" ", "\n", 1),
            ha="left",
            va="center",
            fontsize=FONT_LABEL,
            fontweight="bold",
            color=COLORS["Text"],
            linespacing=1.15,
        )

    blank_axis = fig.add_subplot(grid[len(methods), 0])
    blank_axis.axis("off")
    mean_label_axis = fig.add_subplot(grid[len(methods), 1:])
    mean_label_axis.axis("off")
    mean_label_axis.text(
        0.5,
        0.20,
        f"Mean of {score_label} and prediction",
        ha="center",
        va="center",
        fontsize=FONT_LABEL,
        color=COLORS["Text"],
    )

    handles = [
        Line2D([0], [0], color=COLORS["Text"], linewidth=1.7, label="Bias"),
        Line2D(
            [0],
            [0],
            color="#555555",
            linestyle=(0, (3.0, 2.4)),
            linewidth=1.1,
            label="95% limits of agreement",
        ),
        Line2D(
            [0],
            [0],
            color="#777777",
            linestyle=(0, (1.4, 2.4)),
            linewidth=0.9,
            label="Zero difference",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.985),
        ncol=3,
        columnspacing=1.9,
        handletextpad=0.5,
        frameon=False,
        fontsize=FONT_LEGEND,
    )
    if not per_seed.empty:
        fig.text(
            0.105,
            0.012,
            "Points are seed-averaged recording predictions; per-seed metrics are "
            "tabulated in Figure4_agreement_summary.csv.",
            ha="left",
            va="bottom",
            fontsize=FONT_SMALL - 3,
            color=COLORS["Muted"],
        )
    if demo:
        fig.text(
            0.985,
            0.012,
            "DEMO DATA",
            ha="right",
            va="bottom",
            fontsize=FONT_SMALL,
            fontweight="bold",
            color="#A00000",
        )
    save_figure(fig, output_base)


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
        "--figure2-tasks",
        nargs="+",
        default=[
            "Balloon Resection",
            "Peg Transfer",
            "Suture & Knot",
            "Circle Cutting",
        ],
        help="Task groups retained in Figure 2, in display order.",
    )
    parser.add_argument(
        "--figure3-tasks",
        nargs=3,
        default=["Balloon Resection", "Peg Transfer", "Suture & Knot"],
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
