"""Small helpers shared across modules."""
from __future__ import annotations

import hashlib
import random
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def file_hash(path: str | Path, n_bytes: int = 50_000_000) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(n_bytes))
    return h.hexdigest()[:16]


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def check_grid(df: pd.DataFrame) -> None:
    """The long table must be a complete (id x date) grid sorted by id then date."""
    n_dates = df["date"].nunique()
    n_ids = df["id"].nunique()
    if len(df) != n_dates * n_ids:
        raise ValueError("Long table is not a complete id x date grid")
    ids = df["id"].to_numpy().reshape(n_ids, n_dates)
    if not (ids == ids[:, [0]]).all():
        raise ValueError("Long table must be sorted by id, then date")


def to_wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Reshape one column of the sorted long grid into a (date x id) matrix."""
    n_dates = df["date"].nunique()
    ids = pd.Index(df["id"].astype(str).drop_duplicates().to_numpy())
    arr = df[col].to_numpy().reshape(len(ids), n_dates).T
    dates = pd.DatetimeIndex(df["date"].iloc[:n_dates].to_numpy())
    return pd.DataFrame(arr, index=dates, columns=ids)


def wide_to_long_values(w: pd.DataFrame) -> np.ndarray:
    """Inverse of to_wide for values: id-major flattening."""
    return w.to_numpy().T.ravel()
