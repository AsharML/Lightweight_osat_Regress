"""Discover and catalogue the inputs required for LASANA Figures 2 and 3.

This script deliberately does *not* draw figures.  It scans a merged results
archive, classifies completed experiment folders, and writes an editable CSV
catalogue.  Every expected task/method/seed combination is retained.  Missing
or ambiguous combinations therefore remain visible instead of disappearing
from the plotting pipeline.

Typical use on Windows
----------------------

    python discover_lasana_figure_inputs.py ^
        --results-root "D:/Ashar/LASANA_CSVs_Only" ^
        --output-dir "D:/Ashar/LASANA_Figure_Inputs"

The default primary seeds are 139, 358, and 605.  Override them when needed:

    --seeds 17 29 43

Primary output
--------------

``lasana_figure_input_catalogue.csv`` contains one row for every expected
input.  For a missing or ambiguous row, paste the correct folder or file into
``run_directory`` or ``predictions_file``.  The separate plotting script reads
this reviewed catalogue and never searches the archive itself.

``lasana_discovery_candidates.csv`` is an audit trail containing every run or
duration-baseline file that was recognized during discovery.
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

import pandas as pd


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

# Figure 2 compares absolute and exemplar-only assessment under three controls:
# full video, fixed-count sampling, and duration-residual prediction.  Figure 3
# uses the absolute residual output, which should normally contain both
# ``prediction`` and ``duration_only_prediction`` for the same recordings.
EXPECTED_RUN_ROLES = [
    {
        "figure": "Figure 2",
        "input_role": "absolute_full",
        "expected_method": "Absolute regression",
        "expected_sampling": "Full video",
        "required": True,
    },
    {
        "figure": "Figure 2",
        "input_role": "exemplar_full",
        "expected_method": "Exemplar only",
        "expected_sampling": "Full video",
        "required": True,
    },
    {
        "figure": "Figure 2",
        "input_role": "absolute_fixed_count",
        "expected_method": "Absolute regression",
        "expected_sampling": "Fixed count",
        "required": True,
    },
    {
        "figure": "Figure 2",
        "input_role": "exemplar_fixed_count",
        "expected_method": "Exemplar only",
        "expected_sampling": "Fixed count",
        "required": True,
    },
    {
        "figure": "Figures 2 and 3",
        "input_role": "duration_residual_absolute",
        "expected_method": "Duration + video residual (absolute)",
        "expected_sampling": "Fixed count residual",
        "required": True,
    },
    {
        "figure": "Figure 2",
        "input_role": "duration_residual_exemplar",
        "expected_method": "Duration + video residual (exemplar only)",
        "expected_sampling": "Fixed count residual",
        "required": True,
    },
]

EXTERNAL_BASELINE_ROLE = {
    "figure": "Figure 3",
    "input_role": "duration_only_external",
    "expected_method": "Duration-only baseline",
    "expected_sampling": "Tabular baseline",
    "required": False,
}

PREDICTION_FILENAMES = (
    "predictions_test.csv",
    "predictions.csv",
    "test_predictions.csv",
)


def _key(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def canonical_task(value: object) -> Optional[str]:
    text_key = _key(value)
    for alias, task in sorted(TASK_ALIASES.items(), key=lambda item: len(item[0]), reverse=True):
        if alias in text_key:
            return task
    return None


def extract_seed(*values: object) -> Optional[int]:
    for value in values:
        if value is None:
            continue
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            return int(value)
        text = str(value)
        match = re.search(r"(?:seed|(?<![a-z])s)[_-]?(\d+)", text, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
        if text.strip().isdigit():
            return int(text.strip())
    return None


def baseline_type_from_text(value: object) -> str:
    key = _key(value)
    if "ridgecv" in key:
        return "RidgeCV"
    if "ridge" in key:
        return "Ridge"
    if "ols" in key or "linearregression" in key:
        return "OLS"
    return "Unknown"


def _prediction_file(run_directory: Path) -> Optional[Path]:
    for filename in PREDICTION_FILENAMES:
        path = run_directory / filename
        if path.is_file():
            return path
    return None


def _mapping(value: object) -> Mapping[str, object]:
    return value if isinstance(value, Mapping) else {}


def _prediction_mode(payload: Mapping[str, object], source_text: str) -> str:
    architecture = _mapping(payload.get("architecture"))
    config = _mapping(payload.get("config"))
    mode = str(
        architecture.get("prediction_mode", config.get("prediction_mode", ""))
    ).strip().lower()
    if mode:
        return mode

    key = _key(source_text)
    if any(token in key for token in ("predabsolute", "absoluteonly", "absonly")):
        return "absolute_only"
    if any(token in key for token in ("predexemplar", "exemplaronly", "refonly")):
        return "exemplar_only"
    if any(token in key for token in ("predfused", "meanfusion", "fusemean")):
        return "fused"
    return "unknown"


def _is_residual(payload: Mapping[str, object], source_text: str) -> bool:
    architecture = _mapping(payload.get("architecture"))
    config = _mapping(payload.get("config"))
    neural_target = str(
        architecture.get("neural_target", config.get("neural_target", ""))
    ).strip().lower()
    key = _key(source_text)
    return (
        neural_target == "visual_residual"
        or "duration_baseline" in payload
        or "visualresidual" in key
        or "durationresidual" in key
    )


def _is_fixed_count(payload: Mapping[str, object], source_text: str) -> bool:
    sampling = _mapping(payload.get("sampling"))
    key = _key(source_text)
    return bool(sampling.get("duration_controlled", False)) or any(
        token in key
        for token in (
            "durationcontrol",
            "fixedcount",
            "fixedk",
            "resample",
            "fullspan",
        )
    )


def classify_role(payload: Mapping[str, object], source_text: str) -> Optional[str]:
    mode = _prediction_mode(payload, source_text)
    residual = _is_residual(payload, source_text)
    fixed_count = _is_fixed_count(payload, source_text)
    architecture = _mapping(payload.get("architecture"))
    config = _mapping(payload.get("config"))
    fusion_mode = str(
        architecture.get("fusion_mode", config.get("fusion_mode", ""))
    ).strip().lower()
    consistency = float(config.get("consistency_loss_weight", 0.0) or 0.0)
    source_key = _key(source_text)

    if residual:
        if mode == "absolute_only" or any(
            token in source_key for token in ("predabsolute", "absoluteonly", "absonly")
        ):
            return "duration_residual_absolute"
        if mode == "exemplar_only" or any(
            token in source_key for token in ("predexemplar", "exemplaronly", "refonly")
        ):
            return "duration_residual_exemplar"
        return None

    if fixed_count:
        if mode == "absolute_only":
            return "absolute_fixed_count"
        if mode == "exemplar_only":
            return "exemplar_fixed_count"
        return None
    if mode == "absolute_only":
        return "absolute_full"
    if mode == "exemplar_only":
        return "exemplar_full"
    if mode == "fused":
        mean_fusion = fusion_mode == "mean" or "fusemean" in source_key or "meanfusion" in source_key
        has_consistency = consistency > 0 or "cons" in source_key
        if mean_fusion and has_consistency:
            return "fusion_consistency_full"
    return None


@dataclass(frozen=True)
class Candidate:
    input_role: str
    task: str
    seed: object
    run_directory: str
    predictions_file: str
    config_file: str
    discovered_folder_name: str
    baseline_type: str
    discovery_basis: str
    classification_confidence: str


def candidate_from_config(config_file: Path) -> Optional[Candidate]:
    try:
        payload = json.loads(config_file.read_text(encoding="utf-8"))
    except Exception as error:
        warnings.warn(f"Could not read {config_file}: {error}")
        return None
    if not isinstance(payload, Mapping):
        return None

    run_directory = config_file.parent
    source_text = f"{run_directory} {payload.get('method_name', '')}"
    role = classify_role(payload, source_text)
    task = canonical_task(payload.get("task")) or canonical_task(source_text)
    config = _mapping(payload.get("config"))
    seed = extract_seed(config.get("seed"), payload.get("seed"), run_directory.name)
    predictions = _prediction_file(run_directory)
    if role is None or task is None or seed is None or predictions is None:
        return None

    duration_baseline = _mapping(payload.get("duration_baseline"))
    baseline_type = str(duration_baseline.get("type", "")).strip()
    if not baseline_type:
        baseline_type = baseline_type_from_text(source_text)
    return Candidate(
        input_role=role,
        task=task,
        seed=seed,
        run_directory=str(run_directory.resolve()),
        predictions_file=str(predictions.resolve()),
        config_file=str(config_file.resolve()),
        discovered_folder_name=run_directory.name,
        baseline_type=baseline_type or "Unknown",
        discovery_basis="config_and_metrics.json",
        classification_confidence="high",
    )


def candidate_from_prediction_file(predictions_file: Path) -> Optional[Candidate]:
    run_directory = predictions_file.parent
    source_text = str(run_directory)
    role = classify_role({}, source_text)
    task = canonical_task(source_text)
    seed = extract_seed(source_text)
    if role is None or task is None or seed is None:
        return None
    return Candidate(
        input_role=role,
        task=task,
        seed=seed,
        run_directory=str(run_directory.resolve()),
        predictions_file=str(predictions_file.resolve()),
        config_file="",
        discovered_folder_name=run_directory.name,
        baseline_type=baseline_type_from_text(source_text),
        discovery_basis="folder-name fallback",
        classification_confidence="medium",
    )


def _duration_baseline_files(results_root: Path) -> Iterable[Path]:
    supported = {".csv", ".tsv", ".xlsx", ".xls"}
    for path in results_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in supported:
            continue
        key = _key(path.name)
        if "duration" not in key:
            continue
        if not any(token in key for token in ("ols", "ridge", "ridgecv", "baseline")):
            continue
        if path.name.lower().startswith("predictions"):
            continue
        yield path


def candidates_from_external_baseline(path: Path) -> list[Candidate]:
    tasks: list[str] = []
    filename_task = canonical_task(path.name)
    if filename_task is not None:
        tasks = [filename_task]
    elif path.suffix.lower() in {".xlsx", ".xls"}:
        try:
            sheet_names = pd.ExcelFile(path).sheet_names
            tasks = [task for name in sheet_names if (task := canonical_task(name))]
        except Exception:
            tasks = []
    else:
        try:
            sample = pd.read_csv(path, nrows=100)
            task_column = next(
                (column for column in sample.columns if _key(column) in {"task", "taskname"}),
                None,
            )
            if task_column is not None:
                tasks = [
                    task
                    for value in sample[task_column].dropna().unique()
                    if (task := canonical_task(value))
                ]
        except Exception:
            tasks = []

    baseline_type = baseline_type_from_text(path)
    return [
        Candidate(
            input_role="duration_only_external",
            task=task,
            seed="all_in_file",
            run_directory=str(path.parent.resolve()),
            predictions_file=str(path.resolve()),
            config_file="",
            discovered_folder_name=path.name,
            baseline_type=baseline_type,
            discovery_basis="duration-baseline filename",
            classification_confidence="high" if filename_task else "medium",
        )
        for task in dict.fromkeys(tasks)
    ]


def discover_candidates(results_root: Path) -> pd.DataFrame:
    candidates: list[Candidate] = []
    seen_run_directories: set[str] = set()

    for config_file in sorted(results_root.rglob("config_and_metrics.json")):
        candidate = candidate_from_config(config_file)
        if candidate is not None:
            candidates.append(candidate)
            seen_run_directories.add(candidate.run_directory)

    # Preserve older/moved runs for which only predictions survived.
    prediction_paths: list[Path] = []
    for filename in PREDICTION_FILENAMES:
        prediction_paths.extend(results_root.rglob(filename))
    for predictions_file in sorted(set(prediction_paths)):
        if str(predictions_file.parent.resolve()) in seen_run_directories:
            continue
        candidate = candidate_from_prediction_file(predictions_file)
        if candidate is not None:
            candidates.append(candidate)

    for path in sorted(_duration_baseline_files(results_root)):
        candidates.extend(candidates_from_external_baseline(path))

    if not candidates:
        return pd.DataFrame(columns=[field for field in Candidate.__dataclass_fields__])

    frame = pd.DataFrame(asdict(candidate) for candidate in candidates)
    # A merged archive may contain both predictions.csv and predictions_test.csv
    # from the same run.  Keep one auditable candidate per run/role/task/seed.
    frame["_seed_sort"] = frame["seed"].astype(str)
    frame = frame.sort_values(
        ["input_role", "task", "_seed_sort", "classification_confidence", "predictions_file"],
        kind="stable",
    ).drop(columns="_seed_sort")
    frame = frame.drop_duplicates(
        ["input_role", "task", "seed", "run_directory"], keep="first"
    )
    return frame.reset_index(drop=True)


def _catalogue_rows(seeds: Sequence[int]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for specification in EXPECTED_RUN_ROLES:
        for task in TASK_ORDER:
            for seed in seeds:
                rows.append(
                    {
                        **specification,
                        "task": task,
                        "seed": int(seed),
                    }
                )
    for task in TASK_ORDER:
        rows.append(
            {
                **EXTERNAL_BASELINE_ROLE,
                "task": task,
                "seed": "all_in_file",
            }
        )
    return rows


def build_catalogue(candidates: pd.DataFrame, seeds: Sequence[int]) -> pd.DataFrame:
    output_rows: list[dict[str, object]] = []
    for expected in _catalogue_rows(seeds):
        if candidates.empty:
            matches = candidates
        else:
            seed_match = candidates["seed"].astype(str) == str(expected["seed"])
            matches = candidates[
                (candidates["input_role"] == expected["input_role"])
                & (candidates["task"] == expected["task"])
                & seed_match
            ]

        row = {
            **expected,
            "status": "missing",
            "run_directory": "",
            "predictions_file": "",
            "config_file": "",
            "discovered_folder_name": "",
            "baseline_type": "",
            "discovery_basis": "",
            "classification_confidence": "",
            "candidate_count": int(len(matches)),
            "alternative_candidates": "",
            "notes": "Paste the reviewed run directory or prediction-file path here.",
        }
        if len(matches) == 1:
            match = matches.iloc[0]
            for column in (
                "run_directory",
                "predictions_file",
                "config_file",
                "discovered_folder_name",
                "baseline_type",
                "discovery_basis",
                "classification_confidence",
            ):
                row[column] = match.get(column, "")
            row["status"] = "found"
            row["notes"] = ""
        elif len(matches) > 1:
            row["status"] = "ambiguous"
            row["alternative_candidates"] = " | ".join(matches["run_directory"].astype(str))
            row["notes"] = "Choose one candidate and paste it into run_directory or predictions_file."
        output_rows.append(row)

    columns = [
        "figure",
        "input_role",
        "task",
        "seed",
        "expected_method",
        "expected_sampling",
        "required",
        "status",
        "run_directory",
        "predictions_file",
        "config_file",
        "discovered_folder_name",
        "baseline_type",
        "discovery_basis",
        "classification_confidence",
        "candidate_count",
        "alternative_candidates",
        "notes",
    ]
    return pd.DataFrame(output_rows, columns=columns)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        type=Path,
        required=True,
        help="Merged root containing JSON, CSV, Excel, and result subfolders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("LASANA_Figure_Input_Catalogue"),
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[139, 358, 605],
        help="Expected primary-model seeds. Missing seed rows are retained.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.results_root.is_dir():
        raise FileNotFoundError(f"Results root does not exist: {args.results_root}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    candidates = discover_candidates(args.results_root)
    catalogue = build_catalogue(candidates, args.seeds)

    candidate_path = args.output_dir / "lasana_discovery_candidates.csv"
    catalogue_path = args.output_dir / "lasana_figure_input_catalogue.csv"
    candidates.to_csv(candidate_path, index=False)
    catalogue.to_csv(catalogue_path, index=False)

    status_counts = catalogue["status"].value_counts().to_dict()
    print(f"Scanned: {args.results_root.resolve()}")
    print(f"Recognized candidates: {len(candidates)}")
    print(f"Catalogue rows: {len(catalogue)} | status: {status_counts}")
    print(f"Review/edit: {catalogue_path.resolve()}")
    print(f"Discovery audit: {candidate_path.resolve()}")


if __name__ == "__main__":
    main()
