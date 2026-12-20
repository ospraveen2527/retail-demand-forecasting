"""Phase 7: quantile intervals, conformal calibration by segment, business-cost simulation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import load_config, resolve
from .cv import make_folds, split_masks
from .data import load_long
from .experiment_log import log_run
from .features import feature_names
from .metrics import interval_coverage, interval_width, series_stats
from .modeling import cost_alpha, cqr_quantile, fit_point, fit_quantile, inner_split, load_features
from .utils import set_seed


def bucket(zero_share: pd.Series, bins: list[float]) -> pd.Series:
    labels = ["fast", "medium", "intermittent"]
    return pd.cut(zero_share, [-1, bins[0], bins[1], 2], labels=labels).astype(str)


def run_uncertainty(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    set_seed(cfg["seed"])
    df, long = load_features(cfg), load_long(cfg)
    feats = feature_names(cfg)
    h = cfg["horizon"]
    qs = sorted(set(cfg["uncertainty"]["quantiles"]))
    a_cost = cost_alpha(cfg)
    folds, _ = make_folds(df["date"], cfg)
    alpha = cfg["uncertainty"]["conformal_alpha"]
    rows = []
    for fold in folds:
        tr, es = inner_split(df, fold["cut"], h, cfg)
        _, vm = split_masks(df, fold)
        val = df[vm & df["is_active"].to_numpy()].copy()
        cal = df[es]
        stats = series_stats(long, fold["cut"])
        models = {a: fit_quantile(df[tr], df.loc[tr, "sales"], cfg, feats, a) for a in qs + [a_cost]}
        point = fit_point(df[tr], df.loc[tr, "sales"], df[es], df.loc[es, "sales"], cfg, feats)

        def pq(X, a):
            return np.clip(models[a].predict(X[feats]), 0, None)

        Pv = np.sort(np.column_stack([pq(val, a) for a in qs]), axis=1)   # non-crossing
        Pc = np.sort(np.column_stack([pq(cal, a) for a in qs]), axis=1)
        val["p10"], val["p50"], val["p90"] = Pv[:, 0], Pv[:, len(qs) // 2], Pv[:, -1]
        val["p_cost"] = np.maximum(pq(val, a_cost), 0)
        val["mean_pred"] = np.clip(point.predict(val[feats], num_iteration=point.best_iteration), 0, None)
        val["id"] = val["id"].astype(str)
        cal = cal.assign(id=cal["id"].astype(str))
        # conformal adjustments: global, and Mondrian (per intermittency bucket)
        bins = cfg["uncertainty"]["zero_share_bins"]
        val["bucket"] = val["id"].map(bucket(stats["zero_share"].fillna(1.0), bins))
        cal["bucket"] = cal["id"].map(bucket(stats["zero_share"].fillna(1.0), bins))
        q_glob = cqr_quantile(cal["sales"].to_numpy(float), Pc[:, 0], Pc[:, -1], alpha)
        val["lo_raw"], val["hi_raw"] = val["p10"], val["p90"]
        val["lo_conf"], val["hi_conf"] = np.clip(val["p10"] - q_glob, 0, None), val["p90"] + q_glob
        val["lo_mond"], val["hi_mond"] = val["lo_raw"], val["hi_raw"]
        for b in cal["bucket"].unique():
            mc = (cal["bucket"] == b).to_numpy()
            if mc.sum() < 30:
                qb = q_glob
            else:
                qb = cqr_quantile(cal.loc[mc, "sales"].to_numpy(float), Pc[mc, 0], Pc[mc, -1], alpha)
            mv = (val["bucket"] == b).to_numpy()
            val.loc[mv, "lo_mond"] = np.clip(val.loc[mv, "p10"] - qb, 0, None)
            val.loc[mv, "hi_mond"] = val.loc[mv, "p90"] + qb
        val["fold"] = fold["name"]
        rows.append(val[["fold", "id", "date", "sales", "store_id", "cat_id", "bucket", "p10", "p50", "p90", "p_cost",
                         "mean_pred", "lo_raw", "hi_raw", "lo_conf", "hi_conf", "lo_mond", "hi_mond"]])
    P = pd.concat(rows, ignore_index=True)
    for c in ["store_id", "cat_id"]:
        P[c] = P[c].astype(str)
    out = resolve(cfg, "results")
    P.to_parquet(out / "interval_predictions.parquet", index=False)

    # ---- coverage tables ----
    methods = {"raw_quantile": ("lo_raw", "hi_raw"), "conformal_global": ("lo_conf", "hi_conf"),
               "conformal_by_bucket": ("lo_mond", "hi_mond")}
    cov = []
    for seg in [None, "bucket", "store_id", "cat_id"]:
        groups = [("all", P)] if seg is None else list(P.groupby(seg))
        for name, g in groups:
            for m, (lo, hi) in methods.items():
                cov.append({"segment_type": seg or "overall", "segment": name, "method": m, "n": len(g),
                            "coverage": interval_coverage(g["sales"], g[lo], g[hi]),
                            "target": 1 - alpha, "avg_width": interval_width(g[lo], g[hi])})
    cov = pd.DataFrame(cov)
    cov[cov.segment_type == "overall"].to_csv(out / "coverage.csv", index=False)
    cov[cov.segment_type != "overall"].to_csv(out / "calibration_by_segment.csv", index=False)

    # ---- business-cost simulation ----
    cu, co = cfg["cost"]["stockout_per_unit"], cfg["cost"]["overstock_per_unit"]
    policies = {"mean (Tweedie point)": "mean_pred", "median (P50)": "p50", "P90": "p90",
                f"cost-optimal (P{int(round(a_cost * 100))})": "p_cost"}
    y = P["sales"].to_numpy(float)
    cost_rows = []
    for name, col in policies.items():
        q = np.rint(P[col].to_numpy(float))
        under, over = np.maximum(y - q, 0), np.maximum(q - y, 0)
        cost_rows.append({"policy": name, "total_cost": float((cu * under + co * over).sum()),
                          "stockout_cost": float((cu * under).sum()), "overstock_cost": float((co * over).sum()),
                          "cost_per_unit_demand": float((cu * under + co * over).sum() / y.sum()),
                          "service_level": float((q >= y).mean()), "avg_order_qty": float(q.mean())})
    cost = pd.DataFrame(cost_rows).sort_values("total_cost")
    cost.to_csv(out / "business_cost.csv", index=False)
    ov = cov[(cov.segment_type == "overall")].set_index("method")
    log_run(cfg, "uncertainty", len(feats), {"cov80_raw": ov.loc["raw_quantile", "coverage"],
            "cov80_conformal": ov.loc["conformal_global", "coverage"], "best_policy": cost.iloc[0]["policy"]})
    print(cov[cov.segment_type == "overall"].to_string(index=False))
    print(cost.to_string(index=False))
    return {"coverage": cov, "cost": cost}
