import pandas as pd

from src.baselines import baseline_forecasts
from src.cv import make_folds


def test_baselines_use_only_history(env):
    long, cfg = env["long"], env["cfg"]
    folds, _ = make_folds(long["date"], cfg)
    cut = folds[0]["cut"]
    b = baseline_forecasts(long, cut, 28)
    assert b["date"].min() == cut + pd.Timedelta(days=1)
    sid = b["id"].iloc[0]
    s = long[long["id"].astype(str) == sid].set_index("date")["sales"]
    first = b[b["id"] == sid].sort_values("date")
    assert first["naive"].iloc[0] == s[cut]
    assert first["snaive"].iloc[0] == s[cut - pd.Timedelta(days=6)]          # same weekday last week
    assert abs(first["ma28"].iloc[0] - s[:cut].tail(28).mean()) < 1e-9
