"""Phase 2: baselines every model must beat. All use only data up to the cut date."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import to_wide


def baseline_forecasts(df: pd.DataFrame, cut, horizon: int = 28) -> pd.DataFrame:
    """Returns id, date, naive, snaive, ma28 for dates cut+1..cut+horizon (id-major order)."""
    S = to_wide(df, "sales").astype(float)
    ci = S.index.searchsorted(pd.Timestamp(cut), side="right") - 1   # position of the cut date
    hist = S.iloc[: ci + 1].to_numpy()
    ids = S.columns
    k = np.arange(1, horizon + 1)
    naive = np.repeat(hist[-1:, :], horizon, axis=0)
    src = ci + k - 7 * np.ceil(k / 7).astype(int)                     # same weekday, most recent week
    snaive = S.to_numpy()[src, :]
    ma28 = np.repeat(hist[-28:, :].mean(axis=0, keepdims=True), horizon, axis=0)
    dates = S.index[ci + 1: ci + 1 + horizon]
    out = pd.DataFrame({
        "id": np.repeat(ids.to_numpy(), len(dates)), "date": np.tile(dates.to_numpy(), len(ids)),
        "naive": naive.T.ravel(), "snaive": snaive.T.ravel(), "ma28": ma28.T.ravel()})
    return out


BASELINES = ["naive", "snaive", "ma28"]
