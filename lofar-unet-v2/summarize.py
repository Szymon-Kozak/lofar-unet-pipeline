#!/usr/bin/env python
"""Tabulate finished runs: mean and spread over seeds for each configuration.

Runs that differ only by seed are grouped. The table is printed and written
to summary.csv and summary.md in the runs directory.

Example:
    python train.py --mode high_time --seeds 0 1 2
    python summarize.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    import lofar_unet  # noqa: F401
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from lofar_unet.config import load_config
from lofar_unet.summary import summarize_runs, to_markdown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--runs", type=str, default=None, help="Runs directory (default: paths.training_runs).")
    args = parser.parse_args()

    runs_root = Path(args.runs or load_config(args.config).paths.training_runs)
    table = summarize_runs(runs_root)
    if table.empty:
        raise SystemExit(f"No metrics.json found under {runs_root}")

    table.to_csv(runs_root / "summary.csv", index=False)
    markdown = to_markdown(table)
    (runs_root / "summary.md").write_text(markdown + "\n")
    print(markdown)
    print(f"\nWritten to {runs_root / 'summary.csv'} and {runs_root / 'summary.md'}")


if __name__ == "__main__":
    main()
