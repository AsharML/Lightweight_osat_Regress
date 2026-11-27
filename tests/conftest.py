import os
import sys
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# Tests marked ``lasana`` read the real dataset; they are skipped when it is absent.
LASANA_ROOT = Path(os.environ.get("LASANA_ROOT", r"D:\Ashar\Majep\LASANA"))


def pytest_configure(config):
    config.addinivalue_line("markers", "lasana: needs the LASANA dataset (set LASANA_ROOT)")


@pytest.fixture
def lasana_root():
    if not (LASANA_ROOT / "Annotation").is_dir():
        pytest.skip(f"LASANA dataset not found at {LASANA_ROOT}")
    return LASANA_ROOT
