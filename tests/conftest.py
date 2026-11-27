import os
import sys
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# Tests marked ``lasana`` read the dataset at $LASANA_ROOT; skipped when unset.
LASANA_ROOT = Path(os.environ.get("LASANA_ROOT", ""))


def pytest_configure(config):
    config.addinivalue_line("markers", "lasana: needs the LASANA dataset (set LASANA_ROOT)")


@pytest.fixture
def lasana_root():
    if not os.environ.get("LASANA_ROOT") or not (LASANA_ROOT / "Annotation").is_dir():
        pytest.skip("set LASANA_ROOT to the LASANA dataset folder to run this test")
    return LASANA_ROOT
