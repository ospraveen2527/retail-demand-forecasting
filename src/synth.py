"""Synthetic generator that writes files in the exact M5 schema.

Lets the whole pipeline (and the test-suite / CI / Docker image) run without a Kaggle login.
It deliberately contains the things the real data has: weekly + yearly seasonality, events, SNAP days,
price promotions, intermittent items, items launched late (leading zeros, missing prices),
and stock-out zero runs. Swap in real data by setting data.source: m5.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

EVENTS = {  # month-day -> (name, type)
    "01-01": ("NewYear", "National"), "02-14": ("ValentinesDay", "Cultural"),
    "03-17": ("StPatricksDay", "Cultural"), "07-04": ("IndependenceDay", "National"),
    "10-31": ("Halloween", "Cultural"), "11-24": ("Thanksgiving", "National"),
    "12-25": ("Christmas", "National"),
}
DEPTS = ["FOODS_1", "FOODS_2", "HOBBIES_1", "HOUSEHOLD_1"]
STATE_OF = {"CA": "CA", "TX": "TX", "WI": "WI"}


def generate(out_dir: str | Path, n_items: int = 36, n_days: int = 760,
             stores=("CA_1", "CA_2", "CA_3"), seed: int = 7, start: str = "2011-01-29") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n_days, freq="D")
    t = np.arange(n_days)

    # ---- calendar (M5 schema) ----
    md = dates.strftime("%m-%d")
    ev_name = [EVENTS.get(m, (None, None))[0] for m in md]
    ev_type = [EVENTS.get(m, (None, None))[1] for m in md]
    wm = 11101 + (t // 7)
    dom = dates.day.to_numpy()
    cal = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"), "wm_yr_wk": wm, "weekday": dates.day_name(),
        "wday": ((dates.dayofweek + 2) % 7) + 1, "month": dates.month, "year": dates.year,
        "d": [f"d_{i + 1}" for i in t], "event_name_1": ev_name, "event_type_1": ev_type,
        "event_name_2": None, "event_type_2": None,
        "snap_CA": (dom <= 10).astype(int), "snap_TX": ((dom >= 5) & (dom % 2 == 1)).astype(int),
        "snap_WI": ((dom >= 2) & (dom <= 11)).astype(int),
    })
    cal.to_csv(out / "calendar.csv", index=False)

    ev_mult_by_type = {"National": 1.25, "Cultural": 1.1}
    ev_mult = np.array([ev_mult_by_type.get(e, 1.0) for e in ev_type])
    weekly = np.array([1.25, 1.35, 0.95, 0.9, 0.9, 0.95, 1.05])  # indexed by dayofweek (Mon=0)
    dow = dates.dayofweek.to_numpy()

    rows, price_rows = [], []
    for i in range(n_items):
        dept = DEPTS[i % len(DEPTS)]
        cat = dept.split("_")[0]
        item_id = f"{dept}_{i:03d}"
        base = float(np.clip(np.exp(rng.normal(0.5, 1.0)), 0.08, 18.0))
        if rng.random() < 0.3:
            base *= 0.2  # slow / intermittent mover
        base_price = float(rng.uniform(1.0, 12.0))
        elasticity = float(rng.uniform(0.8, 2.5))
        season_phase = rng.uniform(0, 2 * np.pi)
        trend = rng.normal(0.0002, 0.0003)
        launch_item = 0 if rng.random() < 0.72 else int(rng.integers(n_days - 300, n_days - 25))
        for store in stores:
            state = store.split("_")[0]
            store_factor = float(rng.uniform(0.7, 1.4))
            launch = launch_item + (int(rng.integers(0, 10)) if launch_item else 0)
            # weekly price path with promotions
            n_weeks = t.max() // 7 + 1
            promo = rng.random(n_weeks) < 0.12
            weekly_price = base_price * np.where(promo, rng.uniform(0.7, 0.85, n_weeks), 1.0)
            price_d = weekly_price[t // 7]
            lam = (base * store_factor * weekly[dow] * (1 + 0.15 * np.sin(2 * np.pi * t / 365.25 + season_phase))
                   * (1 + trend * t) * (price_d / base_price) ** (-elasticity) * ev_mult)
            if cat == "FOODS":
                lam = lam * np.where(cal[f"snap_{state}"].to_numpy() == 1, 1.12, 1.0)
            y = rng.poisson(np.clip(lam, 0, None)).astype(int)
            # stock-outs: zero runs for fast movers
            if base * store_factor > 3:
                k = 0
                while k < n_days:
                    if rng.random() < 0.004:
                        L = int(rng.integers(14, 24))
                        y[k:k + L] = 0
                        k += L
                    k += 1
            y[:launch] = 0
            rows.append([f"{item_id}_{store}_evaluation", item_id, dept, cat, store, state, *y.tolist()])
            first_week = launch // 7
            for w in range(first_week, n_weeks):
                price_rows.append((store, item_id, 11101 + w, round(float(weekly_price[w]), 2)))

    cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"] + [f"d_{i + 1}" for i in t]
    pd.DataFrame(rows, columns=cols).to_csv(out / "sales_train_evaluation.csv", index=False)
    pd.DataFrame(price_rows, columns=["store_id", "item_id", "wm_yr_wk", "sell_price"]).to_csv(
        out / "sell_prices.csv", index=False)


if __name__ == "__main__":
    from .config import load_config, resolve
    cfg = load_config()
    s = cfg["data"]["synthetic"]
    generate(resolve(cfg, "raw"), s["n_items"], s["n_days"], tuple(s["stores"]), s["seed"])
    print("synthetic M5-format files written")
