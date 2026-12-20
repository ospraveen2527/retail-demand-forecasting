"""Phase 2: metrics. RMSSE / WRMSSE-style scaled error, MAE, bias, interval coverage, pinball loss."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import to_wide


# ---------- scalar metrics (unit-tested against hand-computed values) ----------
def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def bias(y, p) -> float:
    """Mean forecast error, positive = over-forecasting."""
    return float(np.mean(np.asarray(p, float) - np.asarray(y, float)))


def naive_scale(y_train) -> float:
    """Mean squared one-step naive error on the in-sample history (RMSSE denominator)."""
    d = np.diff(np.asarray(y_train, float))
    return float(np.mean(d ** 2)) if len(d) else float("nan")


def rmsse(y_true, y_pred, y_train) -> float:
    s = naive_scale(y_train)
    if not np.isfinite(s) or s == 0:
        return float("nan")
    return float(np.sqrt(np.mean((np.asarray(y_true, float) - np.asarray(y_pred, float)) ** 2) / s))


def interval_coverage(y, lo, hi) -> float:
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi)))


def interval_width(lo, hi) -> float:
    return float(np.mean(np.asarray(hi, float) - np.asarray(lo, float)))


def pinball(y, q, alpha: float) -> float:
    y, q = np.asarray(y, float), np.asarray(q, float)
    d = y - q
    return float(np.mean(np.maximum(alpha * d, (alpha - 1) * d)))


# ---------- series-level statistics at a forecast origin ----------
def series_stats(df: pd.DataFrame, cut, window: int = 28) -> pd.DataFrame:
    """Per-series stats using ONLY data up to `cut`: RMSSE scale, revenue weight, zero share, mean, age."""
    S = to_wide(df, "sales").astype(float)
    A = to_wide(df, "is_active").astype(bool)
    P = to_wide(df, "sell_price").astype(float)
    ci = S.index.searchsorted(pd.Timestamp(cut), side="right")
    S, A, P = S.iloc[:ci], A.iloc[:ci], P.iloc[:ci]
    Sa = S.where(A)
    scale = (Sa.diff() ** 2).mean()
    scale = scale.where(scale > 0)
    rev = (S * P.fillna(0)).iloc[-window:].sum()
    weight = rev / rev.sum() if rev.sum() > 0 else rev * 0
    zero_share = (Sa == 0).astype(float).where(Sa.notna()).mean()
    return pd.DataFrame({"scale": scale, "weight": weight, "zero_share": zero_share,
                         "mean_sales": Sa.mean(), "age_days": A.sum()})


def per_series_rmsse(val: pd.DataFrame, pred_col: str, stats: pd.DataFrame) -> pd.Series:
    mse = ((val["sales"] - val[pred_col]) ** 2).groupby(val["id"].astype(str)).mean()
    return np.sqrt(mse / stats["scale"].reindex(mse.index))


def score(val: pd.DataFrame, pred_col: str, stats: pd.DataFrame) -> dict:
    """Aggregate fold score: WRMSSE-style (revenue-weighted mean RMSSE), mean RMSSE, MAE, bias."""
    r = per_series_rmsse(val, pred_col, stats).dropna()
    w = stats["weight"].reindex(r.index).fillna(0)
    wr = float((r * w).sum() / w.sum()) if w.sum() > 0 else float(r.mean())
    return {"wrmsse": wr, "mean_rmsse": float(r.mean()), "mae": mae(val["sales"], val[pred_col]),
            "bias": bias(val["sales"], val[pred_col]), "n_series_scored": int(len(r))}


def segment_rmsse(preds: pd.DataFrame, pred_col: str, seg_col: str) -> pd.Series:
    """Mean per-series RMSSE per segment, averaged over folds. `preds` carries fold, id, scale columns."""
    g = preds.assign(se=(preds["sales"] - preds[pred_col]) ** 2).groupby(["fold", "id", seg_col], observed=True)
    t = g.agg(mse=("se", "mean"), scale=("scale", "first")).reset_index()
    t["rmsse"] = np.sqrt(t["mse"] / t["scale"])
    return t.dropna(subset=["rmsse"]).groupby(seg_col, observed=True)["rmsse"].mean()
