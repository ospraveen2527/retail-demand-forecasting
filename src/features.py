"""Phase 4: leak-free feature engineering.

LEAKAGE RULE
    A feature for date t may only use sales observed on or before the forecast origin o = t - k, k in 1..28.
    Every sales-derived feature is therefore built from the sales series shifted by `features.shift`
    (= horizon = 28) days, so one feature table serves every horizon day (direct strategy, 28-day lags).
    Calendar, event, SNAP and price-list columns are legitimately known in advance and are not shifted.
    The pre-launch mask uses a *causal* "has the item sold yet?" cumulative flag, never the true launch date.

`build_features` is the single code path used for training, CV *and* inference (predict.py masks sales after
the origin and calls the same function), so training and serving cannot drift apart.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import check_grid, to_wide, wide_to_long_values

CAT_FEATURES = ["item_id", "dept_id", "cat_id", "store_id", "state_id", "event_name_1", "event_type_1"]
META_COLS = ["id", "date", "sales", "is_active", "is_stockout"]
GROUP_KEYS = {
    "store": ["store_id"], "dept": ["dept_id"], "cat": ["cat_id"],
    "item": ["item_id"], "store_dept": ["store_id", "dept_id"], "store_cat": ["store_id", "cat_id"],
}


def feature_registry(cfg: dict) -> list[dict]:
    """[NEW] Every feature with its group, definition and leakage note."""
    f = cfg["features"]
    H = f["shift"]
    reg: list[dict] = []

    def add(name, group, definition, leak):
        reg.append({"name": name, "group": group, "definition": definition, "leakage_note": leak})

    for l in f["lags"]:
        add(f"lag_{l}", "lag", f"sales {l} days earlier", f"lag >= horizon ({H}); uses only data <= origin")
    for w in f["rolling_windows"]:
        add(f"roll_mean_{w}", "rolling", f"mean of sales over {w} days, series shifted by {H}", "shifted by horizon")
        add(f"roll_std_{w}", "rolling", f"std of sales over {w} days, series shifted by {H}", "shifted by horizon")
    for g in GROUP_KEYS:
        for w in f["group_windows"]:
            add(f"gmean_{g}_{w}", "grouped", f"mean sales of the {g} group, {w}-day rolling, shifted by {H}",
                "group aggregate of shifted sales")
    add("zero_share", "intermittency", f"share of zero-sales days in last {f['zero_share_window']} days (shifted)", "shifted")
    add("days_since_sale", "intermittency", "days since last sale, measured at the origin", "shifted")
    add("age_days", "age", "days since first observed sale, measured at the origin", "causal cumulative flag, shifted")
    add("price", "price", "current selling price", "price list known in advance")
    add("price_rel_expmean", "price", "price / expanding mean of own past prices", "uses only past+current prices")
    add("price_to_expmax", "price", "price / expanding max of own prices", "uses only past+current prices")
    add("price_wow", "price", "week-over-week price change", "past prices only")
    add("price_mom", "price", "price / 28-day mean price", "past prices only")
    for n, d in [("dow", "day of week"), ("dom", "day of month"), ("month", "month"), ("weekofyear", "ISO week"),
                 ("is_weekend", "weekend flag")]:
        add(n, "calendar", d, "calendar is known in advance")
    add("event_name_1", "event", "event name (categorical)", "calendar is known in advance")
    add("event_type_1", "event", "event type (categorical)", "calendar is known in advance")
    add("days_to_next_event", "event", "days until next event", "calendar is known in advance")
    add("snap", "snap", "SNAP benefit day for the store's state", "calendar is known in advance")
    for c in CAT_FEATURES[:5]:
        add(c, "id", f"{c} as native LightGBM categorical", "static attribute")
    return reg


def feature_names(cfg: dict, exclude_groups: tuple[str, ...] = ()) -> list[str]:
    return [r["name"] for r in feature_registry(cfg) if r["group"] not in exclude_groups]


def feature_groups(cfg: dict) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for r in feature_registry(cfg):
        out.setdefault(r["group"], []).append(r["name"])
    return out


def _roll(w: pd.DataFrame, n: int, how: str) -> pd.DataFrame:
    r = w.rolling(n, min_periods=1 if how == "mean" else 2)
    return r.mean() if how == "mean" else r.std()


def build_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """df: sorted complete long grid (see data.py). `sales` may be NaN for dates after a forecast origin."""
    check_grid(df)
    f = cfg["features"]
    H = f["shift"]
    S = to_wide(df, "sales").astype(float)
    dates, ids = S.index, S.columns
    seen = S.fillna(0).cumsum() > 0           # causal: has the series sold anything up to this date?
    Sm = S.where(seen)                        # NaN before first observed sale (and after origin)
    feats: dict[str, np.ndarray] = {}

    def put(name: str, w: pd.DataFrame) -> None:
        feats[name] = wide_to_long_values(w).astype("float32")

    for l in f["lags"]:
        put(f"lag_{l}", Sm.shift(l))
    base = Sm.shift(H)
    for w in f["rolling_windows"]:
        put(f"roll_mean_{w}", _roll(base, w, "mean"))
        put(f"roll_std_{w}", _roll(base, w, "std"))

    # grouped statistics (mean across series in the group, then shifted rolling mean)
    meta = df.drop_duplicates("id").set_index(df.drop_duplicates("id")["id"].astype(str))
    for gname, keys in GROUP_KEYS.items():
        labels = meta.loc[ids, keys].astype(str).agg("|".join, axis=1).to_numpy()
        gm = Sm.T.groupby(labels).mean().T
        for w in f["group_windows"]:
            gr = gm.shift(H).rolling(w, min_periods=1).mean()
            put(f"gmean_{gname}_{w}", gr[labels].set_axis(ids, axis=1))

    zw = f["zero_share_window"]
    z = (Sm == 0).astype(float).where(Sm.notna())
    put("zero_share", z.shift(H).rolling(zw, min_periods=1).mean())
    sold = (Sm > 0).to_numpy()
    idx = np.arange(len(dates))[:, None]
    last = np.maximum.accumulate(np.where(sold, idx, -1), axis=0)
    dss = pd.DataFrame(np.where(last >= 0, idx - last, np.nan), index=dates, columns=ids)
    put("days_since_sale", dss.shift(H))
    put("age_days", seen.cumsum().astype(float).shift(H))

    # price (known in advance; only past prices are used for derived features)
    P = to_wide(df, "sell_price").astype(float)
    put("price", P)
    put("price_rel_expmean", P / P.expanding(min_periods=1).mean())
    put("price_to_expmax", P / P.expanding(min_periods=1).max())
    put("price_wow", P / P.shift(7) - 1)
    put("price_mom", P / P.rolling(28, min_periods=1).mean())

    out = df[META_COLS].reset_index(drop=True).copy()
    for k, v in feats.items():
        out[k] = v

    # calendar / events (row-wise, known in advance)
    d = df["date"].reset_index(drop=True)
    out["dow"] = d.dt.dayofweek.astype("int8")
    out["dom"] = d.dt.day.astype("int8")
    out["month"] = d.dt.month.astype("int8")
    out["weekofyear"] = d.dt.isocalendar().week.astype("int8")
    out["is_weekend"] = (out["dow"] >= 5).astype("int8")
    out["snap"] = df["snap"].to_numpy()
    for c in ["event_name_1", "event_type_1"] + CAT_FEATURES[:5]:
        out[c] = df[c].reset_index(drop=True)
    ev_dates = pd.Series(dates, index=dates).where(
        df.loc[df["id"] == df["id"].iloc[0], "event_name_1"].astype(str).ne("none").to_numpy())
    nxt = ev_dates.bfill()
    dte = (nxt - pd.Series(dates, index=dates)).dt.days.astype("float32")
    out["days_to_next_event"] = np.tile(dte.to_numpy(), len(ids))
    return out


def save_registry_markdown(cfg: dict, path: str) -> None:
    lines = ["# Feature registry", "", "| Feature | Group | Definition | Leakage note |", "|---|---|---|---|"]
    for r in feature_registry(cfg):
        lines.append(f"| `{r['name']}` | {r['group']} | {r['definition']} | {r['leakage_note']} |")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def run(cfg: dict | None = None) -> pd.DataFrame:
    from .config import load_config, resolve
    from .data import load_long
    cfg = cfg or load_config()
    df = load_long(cfg)
    out = build_features(df, cfg)
    out.to_parquet(resolve(cfg, "processed") / "features.parquet", index=False)
    from pathlib import Path
    docs = Path(cfg["_root"]) / "docs"
    if docs.exists():
        save_registry_markdown(cfg, str(docs / "FEATURE_REGISTRY.md"))
    print(f"[features] {out.shape[0]:,} rows x {len(feature_names(cfg))} features -> features.parquet")
    return out
