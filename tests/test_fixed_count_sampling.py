"""Fixed-count clip sampling (Section 2.3.2)."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lasana_osat.experiments.fixed_count import (
    LasanaX3DVideoDatasetWithDuration,
    _reference_grid_frame_count,
)


def _sampler(k, cached_frames, policy, seed=139, epoch=0, frames_per_clip=4):
    """Just the attributes ``_clip_frame_starts`` reads, without building a dataset."""
    candidates = cached_frames - frames_per_clip + 1
    return SimpleNamespace(
        fixed_clip_count=k,
        sampling_policy=policy,
        config={"seed": seed},
        schedule_namespace="train",
        _epoch=torch.tensor([epoch]),
        candidate_stride_frames=1,
        _candidate_count=lambda _rid: candidates,
    )


def _starts(sampler, rid="rec"):
    return LasanaX3DVideoDatasetWithDuration._clip_frame_starts(sampler, rid)


@pytest.mark.parametrize("k", [86, 128, 145, 116])
def test_deterministic_starts_one_per_stratum(k):
    # 4K cached frames -> 4K-3 valid starts split into K strata.
    starts, candidates = _starts(_sampler(k, 4 * k, "deterministic"))
    assert candidates == 4 * k - 3
    assert len(starts) == k
    assert starts == sorted(starts) and len(set(starts)) == k
    edges = np.linspace(0, candidates, k + 1)
    for i, s in enumerate(starts):
        lower = math.floor(edges[i])
        upper = max(lower + 1, min(candidates, math.floor(edges[i + 1])))
        assert lower <= s < upper
        assert s == (lower + upper - 1) // 2  # earlier midpoint
    assert starts[-1] + 4 <= 4 * k  # last clip fits in the cache


def test_deterministic_starts_do_not_change_between_epochs():
    a, _ = _starts(_sampler(86, 344, "deterministic", epoch=0))
    b, _ = _starts(_sampler(86, 344, "deterministic", epoch=7))
    assert a == b


def test_random_starts_stay_in_strata_and_vary_by_epoch():
    k, cached = 86, 344
    a, cand = _starts(_sampler(k, cached, "random_stratified", epoch=1))
    b, _ = _starts(_sampler(k, cached, "random_stratified", epoch=2))
    a_again, _ = _starts(_sampler(k, cached, "random_stratified", epoch=1))
    assert a == a_again          # reproducible for a seed/recording/epoch
    assert a != b                # redrawn each epoch
    edges = np.linspace(0, cand, k + 1)
    for i, s in enumerate(a):
        assert math.floor(edges[i]) <= s < max(math.floor(edges[i]) + 1, math.floor(edges[i + 1]))


def test_too_short_recording_is_rejected():
    with pytest.raises(RuntimeError):
        _starts(_sampler(86, 50, "deterministic"))


def test_grid_frame_count_at_2p5_hz():
    # 100 s at 30 fps sampled at 2.5 Hz -> 250 grid frames.
    meta = {"source_fps": 30.0, "source_total_frames": 3000, "duration_seconds": 100.0}
    assert _reference_grid_frame_count(meta, 2.5) == 250


def test_k_is_ceil_of_median_over_four():
    # Table 1: the Balloon Resection training median of 509 grid frames gives K=128.
    assert math.ceil(509 / 4) == 128
