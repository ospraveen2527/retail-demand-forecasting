"""Phase 9: leakage-safe inference. Features are built at prediction time with the SAME code as training,
after blanking every sale later than the forecast origin."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from .config import load_config
from .data import load_long
from .features import build_features
from .modeling import bundle_path


class Forecaster:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self.bundle = joblib.load(bundle_path(self.cfg))
        self.long = load_long(self.cfg)
        self.long["id"] = self.long["id"].astype("category")
        self.last_date = pd.Timestamp(self.long["date"].max())
        self.default_origin = pd.Timestamp(self.bundle["train_end"])
        self._cache: dict[pd.Timestamp, pd.DataFrame] = {}
        meta = self.long.drop_duplicates("id")[["id", "store_id", "item_id"]].astype(str)
        self.catalog = meta.set_index(["store_id", "item_id"])["id"].to_dict()

    def stores(self) -> list[str]:
        return sorted({s for s, _ in self.catalog})

    def items(self, store_id: str | None = None) -> list[str]:
        return sorted({i for s, i in self.catalog if store_id in (None, s)})

    def _features_at(self, origin: pd.Timestamp) -> pd.DataFrame:
        if origin not in self._cache:
            d = self.long.copy()
            d.loc[d["date"] > origin, "sales"] = np.nan            # nothing after the origin is visible
            self._cache = {origin: build_features(d, self.cfg)}   # keep one origin in memory
        return self._cache[origin]

    def forecast_frame(self, origin=None, horizon: int = 28, ids: list[str] | None = None,
                       conformal: bool = True) -> pd.DataFrame:
        origin = pd.Timestamp(origin) if origin is not None else self.default_origin
        if not 1 <= horizon <= self.bundle["horizon"]:
            raise ValueError(f"horizon must be between 1 and {self.bundle['horizon']}")
        end = origin + pd.Timedelta(days=horizon)
        if origin < self.long["date"].min() or end > self.last_date:
            raise ValueError(f"origin+horizon must lie within the data ({self.long['date'].min().date()} .. "
                             f"{self.last_date.date()}); calendar and prices must be known for the forecast window")
        F = self._features_at(origin)
        m = ((F["date"] > origin) & (F["date"] <= end)).to_numpy()
        if ids is not None:
            m = m & F["id"].astype(str).isin(ids).to_numpy()
        X = F[m]
        feats = self.bundle["features"]
        out = X[["id", "date"]].copy()
        out["id"] = out["id"].astype(str)
        out["mean"] = np.clip(self.bundle["point"].predict(X[feats]), 0, None)
        qs = sorted(self.bundle["quantiles"])
        P = np.sort(np.column_stack([np.clip(self.bundle["quantiles"][a].predict(X[feats]), 0, None) for a in qs]), axis=1)
        q = self.bundle["conformal_q"] if conformal else 0.0
        out["p10"] = np.clip(P[:, 0] - q, 0, None)
        out["p50"] = P[:, len(qs) // 2]
        out["p90"] = P[:, -1] + q
        return out.reset_index(drop=True)

    def forecast(self, store_id: str, item_id: str, origin=None, horizon: int = 28) -> pd.DataFrame:
        sid = self.catalog.get((store_id, item_id))
        if sid is None:
            raise KeyError(f"unknown series store_id={store_id} item_id={item_id}")
        origin = pd.Timestamp(origin) if origin is not None else self.default_origin
        hist = self.long[(self.long["id"].astype(str) == sid) & (self.long["date"] <= origin)]
        if not (hist["sales"] > 0).any():
            raise ValueError("series has no sales history at the requested origin")
        return self.forecast_frame(origin, horizon, [sid]).drop(columns="id")
