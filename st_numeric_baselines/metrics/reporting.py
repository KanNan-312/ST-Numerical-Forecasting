from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

METRICS = ("rmse", "mae", "log_rmse", "log_mae", "mape")


def load_metrics_json(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def collect_test_metrics(run_root: str | Path) -> pd.DataFrame:
    """One row per model's test-split metrics, scanning every metrics.json
    under ``run_root``.

    Meant to be pointed at a single dataset+window's run folder (e.g.
    ``runs/<dataset>/<window>/``), where each model appears exactly once --
    if ``run_root`` spans more than one dataset/window, models will
    collide (last one found under the same name wins).
    """
    root = Path(run_root)
    rows: List[Dict[str, Any]] = []
    for metrics_path in root.rglob("metrics.json"):
        try:
            m = load_metrics_json(metrics_path)
        except Exception:
            continue
        test = m.get("test") or {}
        if not test:
            continue
        row: Dict[str, Any] = {"model": m.get("model")}
        for metric in METRICS:
            row[metric] = test.get(metric)
        rows.append(row)

    df = pd.DataFrame(rows, columns=["model", *METRICS])
    return df.sort_values("model").reset_index(drop=True)
