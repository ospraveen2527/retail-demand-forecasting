import pytest
from fastapi.testclient import TestClient

from app.api import app, get_forecaster
from src.predict import Forecaster


@pytest.fixture(scope="module")
def client(env):
    fc = Forecaster(env["cfg"])
    app.dependency_overrides[get_forecaster] = lambda: fc
    yield TestClient(app), fc
    app.dependency_overrides.clear()


def _first(fc):
    store = fc.stores()[0]
    for item in fc.items(store):
        try:
            fc.forecast(store, item, horizon=1)
            return store, item
        except ValueError:
            continue
    raise AssertionError("no forecastable series")


def test_schema_and_quantile_order(client):
    c, fc = client
    s, i = _first(fc)
    r = c.get("/forecast", params={"store_id": s, "item_id": i, "horizon": 28})
    assert r.status_code == 200
    j = r.json()
    assert set(j) == {"store_id", "item_id", "origin", "horizon", "points"} and len(j["points"]) == 28
    for p in j["points"]:
        assert set(p) == {"date", "p10", "p50", "p90", "mean"}
        assert 0 <= p["p10"] <= p["p50"] <= p["p90"]


def test_unknown_ids_return_404(client):
    c, fc = client
    s, i = _first(fc)
    assert c.get("/forecast", params={"store_id": "ZZ_9", "item_id": i}).status_code == 404
    assert c.get("/forecast", params={"store_id": s, "item_id": "NOPE"}).status_code == 404


def test_input_validation(client):
    c, fc = client
    s, i = _first(fc)
    assert c.get("/forecast", params={"store_id": s, "item_id": i, "horizon": 0}).status_code == 422
    assert c.get("/forecast", params={"store_id": s, "item_id": i, "horizon": 29}).status_code == 422
    assert c.get("/forecast", params={"store_id": s}).status_code == 422                       # missing item_id
    assert c.get("/forecast", params={"store_id": s, "item_id": i, "origin": "2999-01-01"}).status_code == 422


def test_health(client):
    assert client[0].get("/health").json() == {"status": "ok"}
