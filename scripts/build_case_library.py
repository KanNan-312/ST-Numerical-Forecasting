"""Build a lean per-instance prediction library from a set of already-trained
runs, plus a small per-(model, split) error leaderboard.

For each model listed, reload its checkpoint and score every (region,
lookback/forecast window) instance across the val+test span in raw target
units (train is excluded -- those instances were in-context during
fitting). ``--models`` defaults to ensemble_st's own 8-model ``sub_models``
list (configs/models/ensemble_st.yaml) -- there is no "scan every run
found" fallback on purpose: pass --models explicitly to override.

Two files are written to --out-dir:
  - case_library.parquet (or .csv with --format csv) -- the actual library:
    one row per (model, instance), columns model/split/region_id/
    lookback_start/forecast_start/y_pred_raw only. mse/mae/rmse/y_true_raw/
    model_category/forecast_end are computed internally (needed to build
    the leaderboard below) then dropped from this file on purpose -- it's
    meant to be a lean prediction store, not a scoring table.
  - case_library_analysis.csv -- one row per (model, split): mean mae,
    mean-mse-derived rmse, and instance count, sorted by mae within each
    split -- the first row per split is the leading expert. Always csv
    (it's tiny, meant to be opened directly).

All runs must share the same dataset, window shape, and split boundaries --
scores from different window configs (e.g. w12_h12 vs w6_h6) aren't
comparable instance-for-instance, so mixing them is refused rather than
silently producing a nonsensical table (see `_validate_run_consistency`).
`scripts/run_one.py` writes runs to `<out_root>/<dataset>/<window>/<model>__<task>/`
precisely so a dataset's run folder is never an ambiguous mix of window
configs -- pass --dataset/--window (e.g. w12_h12) below to point at one such
folder directly, instead of spelling out --runs-root by hand.

Usage
-----
    python scripts/build_case_library.py \\
      --dataset pems08 --window w12_h12 \\
      --out-dir runs/pems08/w12_h12/case_library

    # override the default 8-model list:
    python scripts/build_case_library.py \\
      --dataset dc_house --window w12_h12 \\
      --models dlinear patchtst gcn_tcn stgformer \\
      --out-dir runs/dc_house/w12_h12/case_library
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from st_numeric_baselines.case_library import build_case_library
from st_numeric_baselines.experiments.run_discovery import add_runs_root_args, discover_run_dirs, resolve_runs_root
from st_numeric_baselines.utils.config import load_yaml

# Same 8 sub-models ensemble_st/xgb_stack average/stack over by default --
# read directly from configs/models/ensemble_st.yaml so this can't silently
# drift out of sync with it.
_ensemble_st_cfg = load_yaml(REPO_ROOT / "configs" / "models" / "ensemble_st.yaml")
DEFAULT_MODELS = list(_ensemble_st_cfg["model"]["hparams"]["sub_models"])

LIBRARY_COLUMNS = ["model", "split", "region_id", "lookback_start", "forecast_start", "y_pred_raw"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_runs_root_args(p, default_out_root=str(REPO_ROOT / "runs"))
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                   help=f"model names to include (matches config.yaml's model.name); "
                   f"default: ensemble_st's own sub_models list {DEFAULT_MODELS}")
    p.add_argument("--device", type=str, default=None, help="e.g. cuda, cpu (default: each run's own config)")
    p.add_argument("--max-eval-batches", type=int, default=None, help="cap batches per split per run (debugging)")
    p.add_argument("--format", type=str, default="parquet", choices=["parquet", "csv"],
                   help="file format for case_library.<format> (default: parquet -- far smaller and faster "
                   "to read back than csv at this row count; case_library_analysis.csv is always csv)")
    p.add_argument("--out-dir", type=str, required=True, help="output folder")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    runs_root = resolve_runs_root(args)
    if not runs_root.is_dir():
        raise SystemExit(f"runs-root not found or not a directory: {runs_root}")

    run_dirs = discover_run_dirs(runs_root, args.models)
    print(f"Found {len(run_dirs)} run(s) under {runs_root}:")
    for r in run_dirs:
        print(f"  {r}")

    device = torch.device(args.device) if args.device else None
    _case_library_df, detail_df = build_case_library(
        run_dirs, device=device, max_batches=args.max_eval_batches, verbose=True
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Analysis file -- aggregate mae/rmse per (model, split) while those
    # per-instance fields are still around, before the library file below
    # drops them. rmse is aggregated as sqrt(mean(mse)), the same
    # convention metrics/evaluator.py uses, not mean-of-per-instance-rmse.
    leaderboard = (
        detail_df.groupby(["model", "split"])
        .agg(mae=("mae", "mean"), mse=("mse", "mean"), n_instances=("mse", "size"))
        .reset_index()
    )
    leaderboard["rmse"] = np.sqrt(leaderboard["mse"])
    leaderboard = (
        leaderboard[["split", "model", "mae", "rmse", "n_instances"]]
        .sort_values(["split", "mae"])
        .reset_index(drop=True)
    )
    analysis_path = out_dir / "case_library_analysis.csv"
    leaderboard.to_csv(analysis_path, index=False)
    print(f"Saved leaderboard ({len(leaderboard)} model x split rows, lowest mae per split leads) -> {analysis_path}")
    print(leaderboard.to_string(index=False))

    # Library file -- the lean prediction store: everything the leaderboard
    # above already captured (mse/mae/rmse/y_true_raw/model_category/
    # forecast_end) is dropped here on purpose.
    library_df = detail_df[LIBRARY_COLUMNS]
    out_path = out_dir / f"case_library.{args.format}"
    if args.format == "csv":
        library_df.to_csv(out_path, index=False)
    else:
        library_df.to_parquet(out_path, index=False)
    print(f"Saved case library ({len(library_df)} rows: one per model per instance) -> {out_path}")


if __name__ == "__main__":
    main()
