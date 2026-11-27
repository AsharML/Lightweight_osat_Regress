"""Run Paper 2 duration-only GRS baselines (Section 2.6.1). See README.md."""

import argparse
import sys
from pathlib import Path

# Allow running from a checkout without ``pip install -e .``.
_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

TASKS = ("BalloonResection", "PegTransfer", "SutureAndKnot", "CircleCutting")


def main() -> None:
    from lasana_osat.duration_baselines import METHODS, run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lasana-root", type=Path, required=True, help="LASANA dataset root.")
    parser.add_argument("--output-root", type=Path, required=True, help="Results root; output goes to <root>/<method>/.")
    parser.add_argument("--method", choices=sorted(METHODS), default="ols", help="Duration-only model (default: ols).")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS), help="Tasks (default: all four).")
    args = parser.parse_args()

    run(args.method, args.lasana_root.expanduser(), args.tasks, args.output_root.expanduser())


if __name__ == "__main__":
    main()
