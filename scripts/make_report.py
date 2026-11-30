"""Build a single results table from one run folder's test-split metrics --
one row per model, one column per metric. Point ``--runs`` at a single
dataset+window's run folder (e.g. ``runs/pems08/w12_h12``), not the whole
``runs/`` tree -- that's how scripts/run_all.sh calls it, once per dataset
right after that dataset's own models finish.

Usage
-----
    python scripts/make_report.py --runs runs/pems08/w12_h12 --out runs/pems08/w12_h12/report.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from st_numeric_baselines.metrics.reporting import collect_test_metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=str, required=True,
                   help="run folder to scan for metrics.json (recursively) -- one dataset+window "
                   "folder, e.g. runs/pems08/w12_h12")
    p.add_argument("--out", type=str, required=True, help="output CSV path, e.g. runs/pems08/w12_h12/report.csv")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_root = Path(args.runs)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = collect_test_metrics(run_root)
    if df.empty:
        raise SystemExit(f"No runs with test metrics found under {run_root}")

    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} model(s) -> {out_path}")


if __name__ == "__main__":
    main()
