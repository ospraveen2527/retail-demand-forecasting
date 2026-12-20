"""Phase 5 research question: do price / event / grouped features help, and for which item types?"""
from __future__ import annotations

import pandas as pd

from .config import load_config, resolve
from .data import load_long
from .experiment_log import log_run
from .features import feature_names
from .metrics import segment_rmsse
from .modeling import load_features, run_cv, summarize
from .quantile import bucket

QUESTION = "Do price and event features improve forecasts, and for which item types?"
ABLATIONS = {"all_features": (), "no_price": ("price",), "no_event": ("event", "snap"),
             "no_grouped": ("grouped",), "no_lags_rolling": ("lag", "rolling")}


def run_ablation(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    df, long = load_features(cfg), load_long(cfg)
    from .cv import make_folds
    from .metrics import series_stats
    folds, _ = make_folds(df["date"], cfg)
    zs = {f["name"]: series_stats(long, f["cut"])["zero_share"].fillna(1.0) for f in folds}
    rows = []
    for name, groups in ABLATIONS.items():
        feats = feature_names(cfg, exclude_groups=groups)
        res, preds = run_cv(cfg, feats, with_baselines=False, df=df, long=long)
        s = summarize(res).iloc[0]
        row = {"variant": name, "n_features": len(feats), "wrmsse_mean": s.wrmsse_mean, "wrmsse_std": s.wrmsse_std,
               "mae_mean": s.mae_mean}
        preds["bucket"] = [bucket(zs[f], cfg["uncertainty"]["zero_share_bins"])[i] for f, i in zip(preds["fold"], preds["id"])]
        preds["cat_id"] = preds["id"].str.split("_").str[0]
        for seg in ["cat_id", "bucket"]:
            for k, v in segment_rmsse(preds, "lgbm", seg).items():
                row[f"rmsse_{k}"] = v
        rows.append(row)
        print(f"[ablation] {name}: wrmsse={s.wrmsse_mean:.4f}")
    t = pd.DataFrame(rows)
    ref = t.loc[t.variant == "all_features", "wrmsse_mean"].iloc[0]
    t["delta_vs_all_pct"] = 100 * (t["wrmsse_mean"] / ref - 1)   # positive = worse without the group
    t.to_csv(resolve(cfg, "results") / "ablation.csv", index=False)
    log_run(cfg, "ablation", len(feature_names(cfg)), {"ablation_worst_delta_pct": t["delta_vs_all_pct"].max()},
            notes=QUESTION)
    return t
