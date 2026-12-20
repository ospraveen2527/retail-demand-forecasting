"""The most important tests in the project: features for date t never use sales after the forecast origin."""
import numpy as np
import pandas as pd

from src.features import build_features, feature_names
from src.predict import Forecaster


def test_future_sales_do_not_change_earlier_features(env):
    cfg, long = env["cfg"], env["long"]
    H = cfg["features"]["shift"]
    cut = long["date"].max() - pd.Timedelta(days=90)
    alt = long.copy()
    m = alt["date"] > cut
    rng = np.random.default_rng(0)
    alt.loc[m, "sales"] = rng.integers(0, 200, m.sum()).astype("int16")      # wildly different future
    a, b = env["feats"], build_features(alt, cfg)
    sel = (a["date"] <= cut + pd.Timedelta(days=H)).to_numpy()              # any horizon day whose origin <= cut
    for c in feature_names(cfg):
        x, y = a.loc[sel, c], b.loc[sel, c]
        if str(x.dtype) == "category":
            assert (x.astype(str).values == y.astype(str).values).all(), c
        else:
            np.testing.assert_allclose(x.astype(float), y.astype(float), equal_nan=True, err_msg=c)


def test_registry_matches_feature_columns(env):
    cols = set(env["feats"].columns) - {"id", "date", "sales", "is_active", "is_stockout"}
    assert cols == set(feature_names(env["cfg"]))


def test_features_are_deterministic(env):
    again = build_features(env["long"], env["cfg"])
    pd.testing.assert_frame_equal(env["feats"], again)


def test_inference_matches_offline_features_and_predictions(env, monkeypatch):
    """predict.py (sales blanked after the origin) must equal predictions from the offline feature table."""
    cfg, bundle = env["cfg"], env["bundle"]
    fc = Forecaster(cfg)
    origin = fc.default_origin - pd.Timedelta(days=30)
    out = fc.forecast_frame(origin, 28, conformal=False)
    off = env["feats"].copy()
    off["id"] = off["id"].astype(str)
    m = (off["date"] > origin) & (off["date"] <= origin + pd.Timedelta(days=28))
    off = off[m].reset_index(drop=True)
    off["mean_offline"] = np.clip(bundle["point"].predict(off[bundle["features"]]), 0, None)
    j = out.merge(off[["id", "date", "mean_offline"]], on=["id", "date"])
    assert len(j) == len(out) > 0
    np.testing.assert_allclose(j["mean"], j["mean_offline"], rtol=1e-6, atol=1e-6)


def test_leakage_test_has_teeth(env):
    """Sanity check of the test itself: a deliberately leaky config (shift 7 < horizon 28) must be detected."""
    import copy

    from src.utils import set_seed  # noqa: F401
    cfg = copy.deepcopy(env["cfg"])
    cfg["features"]["shift"] = 7
    long = env["long"]
    cut = long["date"].max() - pd.Timedelta(days=90)
    alt = long.copy()
    m = alt["date"] > cut
    alt.loc[m, "sales"] = 150
    a, b = build_features(long, cfg), build_features(alt, cfg)
    sel = (a["date"] <= cut + pd.Timedelta(days=28)).to_numpy()
    assert not np.allclose(a.loc[sel, "roll_mean_7"].astype(float), b.loc[sel, "roll_mean_7"].astype(float), equal_nan=True)
