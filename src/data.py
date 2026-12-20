"""Phase 1: raw M5 files -> clean, memory-efficient long Parquet table.

Output columns: id, item_id, dept_id, cat_id, store_id, state_id, date, sales, sell_price, wm_yr_wk,
event_name_1, event_type_1, snap, is_active (date >= first sale), is_stockout (flagged zero runs).
The table is a complete (id x date) grid sorted by id, date.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config, resolve
from .synth import generate
from .utils import check_grid

CAT_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "event_name_1", "event_type_1"]


def long_path(cfg: dict) -> Path:
    return resolve(cfg, "processed") / "long.parquet"


def load_raw(cfg: dict):
    raw = resolve(cfg, "raw")
    if cfg["data"]["source"] == "synthetic" and not (raw / "sales_train_evaluation.csv").exists():
        s = cfg["data"]["synthetic"]
        generate(raw, s["n_items"], s["n_days"], tuple(s["stores"]), s["seed"])
    need = ["calendar.csv", "sales_train_evaluation.csv", "sell_prices.csv"]
    missing = [n for n in need if not (raw / n).exists()]
    if missing:
        raise FileNotFoundError(f"Missing {missing} in {raw}. Download M5 from Kaggle (see README).")
    cal = pd.read_csv(raw / "calendar.csv", parse_dates=["date"])
    sales = pd.read_csv(raw / "sales_train_evaluation.csv")
    prices = pd.read_csv(raw / "sell_prices.csv")
    return cal, sales, prices


def scale_down(sales: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    d = cfg["data"]
    if d.get("states"):
        sales = sales[sales["state_id"].isin(d["states"])]
    if d.get("stores"):
        sales = sales[sales["store_id"].isin(d["stores"])]
    if d.get("max_items_per_store"):
        rng = np.random.default_rng(cfg["seed"])
        keep = rng.permutation(sales["item_id"].unique())[: d["max_items_per_store"]]
        sales = sales[sales["item_id"].isin(keep)]
    return sales.reset_index(drop=True)


def build_long(cfg: dict) -> pd.DataFrame:
    cal, sales, prices = load_raw(cfg)
    sales = scale_down(sales, cfg)
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    long = sales.melt(id_vars=id_cols, value_vars=day_cols, var_name="d", value_name="sales")
    cal_cols = ["d", "date", "wm_yr_wk", "event_name_1", "event_type_1", "snap_CA", "snap_TX", "snap_WI"]
    long = long.merge(cal[cal_cols], on="d", how="left")
    long = long.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    long["snap"] = np.select(
        [long["state_id"] == "CA", long["state_id"] == "TX", long["state_id"] == "WI"],
        [long["snap_CA"], long["snap_TX"], long["snap_WI"]], default=0).astype("int8")
    long = long.drop(columns=["d", "snap_CA", "snap_TX", "snap_WI"])
    long["event_name_1"] = long["event_name_1"].fillna("none")
    long["event_type_1"] = long["event_type_1"].fillna("none")
    long = long.sort_values(["id", "date"]).reset_index(drop=True)
    long = flag_launch_and_stockouts(long, cfg)
    # downcast
    long["sales"] = long["sales"].astype("int16")
    long["sell_price"] = long["sell_price"].astype("float32")
    long["wm_yr_wk"] = long["wm_yr_wk"].astype("int32")
    for c in CAT_COLS:
        long[c] = long[c].astype("category")
    check_grid(long)
    return long


def flag_launch_and_stockouts(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """[NEW] Leading zeros and stock-outs.

    * first_sale_date = first day with sales > 0. Rows before it are NOT scored or trained on (is_active False).
    * a zero run >= stockout_min_zero_run days inside an item that sells >= stockout_min_mean/day is flagged
      is_stockout. Flagged rows are masked from TRAINING targets (config) but kept in scoring: the model is
      judged against what the business actually observed.
    """
    c = cfg["cleaning"]
    first = df["date"].where(df["sales"] > 0).groupby(df["id"], observed=True).transform("min")
    df["first_sale_date"] = first
    df["is_active"] = (df["date"] >= first) & first.notna()
    z = (df["sales"] == 0) & df["is_active"]
    new_run = (z != z.shift()) | (df["id"] != df["id"].shift())
    run = new_run.cumsum()
    run_len = z.groupby(run).transform("sum")
    active_mean = df["sales"].where(df["is_active"]).groupby(df["id"], observed=True).transform("mean")
    df["is_stockout"] = z & (run_len >= c["stockout_min_zero_run"]) & (active_mean >= c["stockout_min_mean"])
    return df


def validate(df: pd.DataFrame) -> dict[str, bool]:
    """[NEW] Data-validation checks; each value True = passed."""
    n_ids, n_dates = df["id"].nunique(), df["date"].nunique()
    d = np.sort(df["date"].unique())
    active = df[df["is_active"]]
    checks = {
        "row_count_is_full_grid": len(df) == n_ids * n_dates,
        "dates_are_continuous": bool((np.diff(d).astype("timedelta64[D]").astype(int) == 1).all()),
        "no_null_sales": int(df["sales"].isna().sum()) == 0,
        "no_negative_sales": bool((df["sales"] >= 0).all()),
        "ids_unique_per_date": not df.duplicated(["id", "date"]).any(),
        "price_coverage_active_rows>=95%": float(active["sell_price"].notna().mean()) >= 0.95,
        "no_sales_before_first_sale": bool((df.loc[~df["is_active"], "sales"] == 0).all()),
        "has_active_series": int(df.loc[df["is_active"], "id"].nunique()) > 0,
    }
    return checks


def run(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    df = build_long(cfg)
    checks = validate(df)
    bad = [k for k, v in checks.items() if not v]
    if bad:
        raise ValueError(f"Data validation failed: {bad}")
    df.to_parquet(long_path(cfg), index=False)
    print(f"[data] {len(df):,} rows, {df['id'].nunique()} series, "
          f"{df['date'].min().date()} -> {df['date'].max().date()} | "
          f"stock-out rows flagged: {int(df['is_stockout'].sum()):,} | validation OK")
    return df


def load_long(cfg: dict) -> pd.DataFrame:
    return pd.read_parquet(long_path(cfg))


if __name__ == "__main__":
    run()
