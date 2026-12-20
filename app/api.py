"""FastAPI service.  GET /forecast?store_id=&item_id=&horizon=28[&origin=YYYY-MM-DD]"""
from __future__ import annotations

from datetime import date
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel

from src.predict import Forecaster

app = FastAPI(title="Retail demand forecaster", version="1.0.0",
              description="28-day daily unit-sales forecasts with P10/P50/P90 intervals.")


class ForecastPoint(BaseModel):
    date: date
    p10: float
    p50: float
    p90: float
    mean: float


class ForecastResponse(BaseModel):
    store_id: str
    item_id: str
    origin: date
    horizon: int
    points: list[ForecastPoint]


@lru_cache(maxsize=1)
def get_forecaster() -> Forecaster:
    return Forecaster()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/series")
def series(fc: Forecaster = Depends(get_forecaster)):
    return {"stores": fc.stores(), "n_items": len(fc.items()), "default_origin": fc.default_origin.date(),
            "last_data_date": fc.last_date.date()}


@app.get("/forecast", response_model=ForecastResponse)
def forecast(store_id: str, item_id: str, horizon: int = Query(28, ge=1, le=28),
             origin: date | None = None, fc: Forecaster = Depends(get_forecaster)):
    if store_id not in fc.stores():
        raise HTTPException(404, f"unknown store_id '{store_id}'. Known: {fc.stores()}")
    if (store_id, item_id) not in fc.catalog:
        raise HTTPException(404, f"unknown item_id '{item_id}' for store '{store_id}'")
    try:
        f = fc.forecast(store_id, item_id, origin, horizon)
    except ValueError as e:
        raise HTTPException(422, str(e))
    o = origin or fc.default_origin.date()
    pts = [ForecastPoint(date=r.date.date(), p10=round(r.p10, 4), p50=round(r.p50, 4), p90=round(r.p90, 4),
                         mean=round(r.mean, 4)) for r in f.itertuples()]
    return ForecastResponse(store_id=store_id, item_id=item_id, origin=o, horizon=horizon, points=pts)
