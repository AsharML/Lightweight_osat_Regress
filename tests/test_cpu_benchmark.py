"""The CPU benchmark finds both current and earlier run-folder names."""

import pytest

from lasana_osat.cpu_benchmark import resolve_run_dir


def _config(root, **extra):
    return {"output_root": str(root), "task_name": "PegTransfer", "seed": 358, **extra}


def test_finds_current_run_name(tmp_path):
    run = tmp_path / "FullVideo_PegTransfer_fused_seed358"
    run.mkdir()
    assert resolve_run_dir(_config(tmp_path)) == run


def test_finds_earlier_run_name(tmp_path):
    run = tmp_path / "ExAQA_PegTransfer_regression_only_DURoff_P2048_PREDfused_FUSEmean_seed358"
    run.mkdir()
    assert resolve_run_dir(_config(tmp_path)) == run


def test_explicit_run_dir_wins(tmp_path):
    assert resolve_run_dir(_config(tmp_path, run_dir=str(tmp_path / "x"))) == tmp_path / "x"


def test_missing_run_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_run_dir(_config(tmp_path))
