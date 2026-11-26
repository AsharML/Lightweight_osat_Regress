"""Shared references code used by the LASANA trainers."""

from __future__ import annotations

from typing import List
from typing import Optional
from typing import Sequence
import numpy as np
from lasana_osat.core import LasanaRecord


def choose_train_reference_bank(
    records: Sequence[LasanaRecord],
    num_references: int,
    strategy: str = "top",
    explicit_ids: Optional[Sequence[str]] = None,
) -> List[LasanaRecord]:
    """Choose a deterministic bank from TRAIN records only.

    Supported strategies
    --------------------
    top:
        Highest-scoring records, matching the usual expert-exemplar setup.
    quantile:
        Records nearest evenly spaced score quantiles, giving low/mid/high
        anchors. This is useful as a later reference-selection ablation.
    explicit:
        Use ``explicit_ids`` exactly.
    """
    records = list(records)
    if not records:
        raise ValueError("Training records are empty; cannot build a reference bank.")

    count = max(1, min(int(num_references), len(records)))
    strategy = str(strategy).strip().lower()
    by_id = {str(record.recording_id): record for record in records}

    if explicit_ids:
        chosen: List[LasanaRecord] = []
        missing: List[str] = []
        for recording_id in explicit_ids:
            key = str(recording_id)
            if key in by_id:
                chosen.append(by_id[key])
            else:
                missing.append(key)
        if missing:
            raise KeyError(
                "Saved/explicit reference IDs are not present in the LASANA "
                f"training split: {missing}"
            )
        if not chosen:
            raise ValueError("The explicit reference bank is empty.")
        return chosen

    ranked = sorted(records, key=lambda r: (float(r.score), str(r.recording_id)))

    if strategy in {"top", "highest", "expert"}:
        chosen = list(reversed(ranked))[:count]

    elif strategy in {"quantile", "quantiles", "spread", "score_spread"}:
        scores = np.asarray([float(r.score) for r in ranked], dtype=np.float64)
        quantiles = np.linspace(0.20, 0.80, count)
        targets = np.quantile(scores, quantiles)
        chosen = []
        used: set[str] = set()
        for target in targets:
            candidates = sorted(
                ranked,
                key=lambda r: (
                    abs(float(r.score) - float(target)),
                    str(r.recording_id),
                ),
            )
            selected = next(
                (r for r in candidates if str(r.recording_id) not in used),
                None,
            )
            if selected is not None:
                chosen.append(selected)
                used.add(str(selected.recording_id))
        if len(chosen) < count:
            for record in ranked:
                if str(record.recording_id) not in used:
                    chosen.append(record)
                    used.add(str(record.recording_id))
                if len(chosen) == count:
                    break
    else:
        raise ValueError(
            "reference_selection must be 'top' or 'quantile' "
            "(or provide explicit reference IDs)."
        )

    print("\n--- LASANA TRAIN-only reference bank ---")
    for index, record in enumerate(chosen, 1):
        print(
            f"Reference {index}: task={record.task} | "
            f"GRS={record.score:.4f} | id={record.recording_id}"
        )
    return chosen
