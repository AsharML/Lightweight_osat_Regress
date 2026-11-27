"""Compile every finished run under the given results roots into one Excel workbook.

Example:
    python scripts/compile_results.py D:/LASANA/FixedCount_UnifiedTrainer D:/LASANA/DurationOnly_Unified --out results.xlsx
"""

import argparse
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def main() -> None:
    from lasana_osat.results import collect_runs, summarize, test_ccc_grid, write_workbook

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", nargs="+", type=Path, help="Results roots to search (recursively).")
    parser.add_argument("--out", type=Path, default=Path("compiled_results.xlsx"), help="Workbook to write.")
    args = parser.parse_args()

    runs = collect_runs(args.roots)
    if runs.empty:
        sys.exit("No config_and_metrics.json or duration metrics.json found.")
    print(f"Found {len(runs)} runs")
    with __import__("pandas").option_context("display.width", 200, "display.max_columns", 20):
        print(test_ccc_grid(summarize(runs)).round(3).to_string())
    print(f"Wrote {write_workbook(runs, args.out)}")


if __name__ == "__main__":
    main()
