"""Phase 3: rolling-origin (expanding-window) validation. Never shuffled; the last 28 days are a held-out test."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_folds(dates, cfg: dict) -> tuple[list[dict], dict]:
    """Returns (cv_folds oldest->newest, final_test). Dates are deterministic functions of the config."""
    h = cfg["horizon"]
    last = pd.Timestamp(pd.Series(dates).max())
    test_start = last - pd.Timedelta(days=h - 1)
    final_cut = test_start - pd.Timedelta(days=1)
    final = {"name": "final_test", "cut": final_cut, "val_start": test_start, "val_end": last}
    folds = []
    for i in range(cfg["cv"]["n_folds"]):
        val_end = final_cut - pd.Timedelta(days=i * cfg["cv"]["stride_days"])
        val_start = val_end - pd.Timedelta(days=h - 1)
        folds.append({"name": f"fold{cfg['cv']['n_folds'] - i}", "cut": val_start - pd.Timedelta(days=1),
                      "val_start": val_start, "val_end": val_end})
    return folds[::-1], final


def fold_table(folds: list[dict], final: dict) -> pd.DataFrame:
    t = pd.DataFrame(folds + [final])
    for c in ["cut", "val_start", "val_end"]:
        t[c] = pd.to_datetime(t[c]).dt.date
    return t


def split_masks(df: pd.DataFrame, fold: dict) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks (train, val). train: date <= cut. val: the 28 days after cut."""
    d = df["date"]
    train = (d <= fold["cut"]).to_numpy()
    val = ((d >= fold["val_start"]) & (d <= fold["val_end"])).to_numpy()
    return train, val
