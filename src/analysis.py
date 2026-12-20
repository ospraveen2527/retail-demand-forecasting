"""Phase 6: error analysis, SHAP / importance, cold start, segment fairness, aggregate-level (hierarchy) check."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import load_config, resolve
from .cv import make_folds
from .data import load_long
from .features import feature_names
from .metrics import series_stats
from .modeling import fit_point, inner_split, load_features
from .quantile import bucket


def _attach_segments(preds: pd.DataFrame, long: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    folds, _ = make_folds(long["date"], cfg)
    meta = long.drop_duplicates("id")[["id", "store_id", "cat_id", "dept_id", "item_id"]].astype(str).set_index("id")
    price = long.groupby(long["id"].astype(str))["sell_price"].mean()
    pband = pd.qcut(price, 3, labels=["low_price", "mid_price", "high_price"]).astype(str)
    parts = []
    for f in folds:
        st = series_stats(long, f["cut"])
        p = preds[preds["fold"] == f["name"]].copy()
        p = p.join(meta, on="id")
        p["bucket"] = p["id"].map(bucket(st["zero_share"].fillna(1.0), cfg["uncertainty"]["zero_share_bins"]))
        p["age_at_cut"] = p["id"].map(st["age_days"])
        vol = st["mean_sales"]
        p["volume_tercile"] = p["id"].map(pd.qcut(vol.rank(method="first"), 3, labels=["low_volume", "mid_volume", "high_volume"]).astype(str))
        p["price_band"] = p["id"].map(pband)
        p["cold_start"] = np.where(p["age_at_cut"] < cfg["analysis"]["cold_start_days"], "cold_start(<90d)", "established")
        parts.append(p)
    return pd.concat(parts, ignore_index=True)


def _seg_table(p: pd.DataFrame, seg: str, models=("lgbm", "snaive")) -> pd.DataFrame:
    rows = []
    for key, g in p.groupby(seg):
        row = {seg: key, "n_rows": len(g), "n_series": g["id"].nunique()}
        for m in models:
            se = ((g["sales"] - g[m]) ** 2).groupby([g["fold"], g["id"]]).mean()
            sc = g.groupby(["fold", "id"])["scale"].first()
            r = np.sqrt(se / sc).replace([np.inf], np.nan).dropna()
            row[f"rmsse_{m}"] = r.mean()
            row[f"mae_{m}"] = (g["sales"] - g[m]).abs().mean()
        row["improvement_vs_snaive_pct"] = 100 * (1 - row["rmsse_lgbm"] / row["rmsse_snaive"])
        row["bias_lgbm"] = (g["lgbm"] - g["sales"]).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def run_analysis(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    out = resolve(cfg, "results")
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    long = load_long(cfg)
    preds = pd.read_parquet(out / "cv_predictions.parquet")
    p = _attach_segments(preds, long, cfg)
    tabs = {}
    for seg in ["cat_id", "dept_id", "store_id", "price_band", "bucket", "volume_tercile", "cold_start"]:
        tabs[seg] = _seg_table(p, seg)
        tabs[seg].to_csv(out / f"error_by_{seg}.csv", index=False)

    # worst 20 series
    se = ((p["sales"] - p["lgbm"]) ** 2).groupby([p["fold"], p["id"]]).mean()
    sc = p.groupby(["fold", "id"])["scale"].first()
    rm = np.sqrt(se / sc).replace([np.inf], np.nan).dropna().groupby("id").mean().sort_values(ascending=False)
    worst = rm.head(20).rename("rmsse").reset_index().merge(
        p.groupby("id").agg(age_at_cut=("age_at_cut", "min"), bucket=("bucket", "first")).reset_index(), on="id")
    worst.to_csv(out / "worst_20_series.csv", index=False)

    # aggregate-level (hierarchy) check: sum item forecasts upward, score against summed actuals
    agg_rows = []
    for lvl, keys in {"total": [], "store": ["store_id"], "category": ["cat_id"]}.items():
        g = p.groupby(["fold", "date"] + keys).agg(y=("sales", "sum"), lgbm=("lgbm", "sum"), snaive=("snaive", "sum")).reset_index()
        for m in ["lgbm", "snaive"]:
            wape = (g["y"] - g[m]).abs().sum() / g["y"].sum()
            agg_rows.append({"level": lvl, "model": m, "WAPE": wape, "bias_pct": 100 * (g[m].sum() / g["y"].sum() - 1)})
    pd.DataFrame(agg_rows).to_csv(out / "error_by_hierarchy_level.csv", index=False)

    # importance: gain + TreeSHAP (LightGBM pred_contrib) from a model fitted on the last CV fold's training window
    df = load_features(cfg)
    feats = feature_names(cfg)
    folds, _ = make_folds(df["date"], cfg)
    f = folds[-1]
    tr, es = inner_split(df, f["cut"], cfg["horizon"], cfg)
    model = fit_point(df[tr], df.loc[tr, "sales"], df[es], df.loc[es, "sales"], cfg, feats)
    gain = pd.Series(model.feature_importance("gain"), index=feats).sort_values()
    gain.tail(20).plot.barh(figsize=(7, 6), title="Global feature importance (gain)")
    plt.tight_layout(); plt.savefig(fig_dir / "feature_importance_gain.png", dpi=110); plt.close()
    sample = df[es].sample(min(4000, int(es.sum())), random_state=cfg["seed"])
    contrib = model.predict(sample[feats], pred_contrib=True, num_iteration=model.best_iteration)[:, :-1]
    shap_imp = pd.Series(np.abs(contrib).mean(0), index=feats).sort_values()
    shap_imp.to_csv(out / "shap_mean_abs.csv", header=["mean_abs_shap"])
    try:
        import shap
        shap.summary_plot(contrib, sample[feats], show=False, max_display=15)
        plt.tight_layout(); plt.savefig(fig_dir / "shap_summary.png", dpi=110, bbox_inches="tight"); plt.close()
    except Exception:
        shap_imp.tail(15).plot.barh(figsize=(7, 5), title="Mean |SHAP| (TreeSHAP)")
        plt.tight_layout(); plt.savefig(fig_dir / "shap_summary.png", dpi=110); plt.close()

    # figures: error by category / intermittency, forecast sample
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for a, seg in zip(ax, ["cat_id", "bucket", "volume_tercile"]):
        t = tabs[seg].set_index(seg)[["rmsse_lgbm", "rmsse_snaive"]]
        t.plot.bar(ax=a, rot=20, title=f"RMSSE by {seg}")
    plt.tight_layout(); plt.savefig(fig_dir / "error_by_segment.png", dpi=110); plt.close()
    ex = p[p["id"] == rm.index[len(rm) // 2]].sort_values("date")
    ex.plot(x="date", y=["sales", "lgbm", "snaive"], figsize=(9, 3.5), title=f"Median-difficulty series: {ex['id'].iloc[0]}")
    plt.tight_layout(); plt.savefig(fig_dir / "example_forecast.png", dpi=110); plt.close()

    write_findings(tabs, worst, shap_imp, out)
    return tabs


def write_findings(tabs: dict, worst: pd.DataFrame, shap_imp: pd.Series, out) -> None:
    b, cs, vt = tabs["bucket"].set_index("bucket"), tabs["cold_start"].set_index("cold_start"), tabs["volume_tercile"].set_index("volume_tercile")
    w_bucket = b["rmsse_lgbm"].idxmax()
    lines = ["# Error-analysis findings (auto-generated from results tables)", "",
             "> Numbers below come from the current run. When you switch to real M5 data, re-run and re-read them:",
             "> the *structure* (evidence -> fix) stays, the conclusions may change.", ""]
    fix1 = ("add a two-stage / hurdle model (P(sale>0) x size) or sweep the Tweedie variance power for that bucket"
            if w_bucket == "intermittent" else
            "inspect the worst series in that bucket for stock-outs, promotions and price changes, then add the missing driver or tighten stock-out masking")
    lines += [f"## 1. Hardest intermittency bucket: {w_bucket}",
              f"- Evidence: `results/error_by_bucket.csv`, `figures/error_by_segment.png`. Highest RMSSE bucket: **{w_bucket}** "
              f"({b.loc[w_bucket, 'rmsse_lgbm']:.2f} vs {b['rmsse_lgbm'].min():.2f} for the best bucket); improvement over seasonal naive there is "
              f"{b.loc[w_bucket, 'improvement_vs_snaive_pct']:.1f}%.",
              f"- Testable fix: {fix1}; accept if bucket RMSSE falls on >= 2 of 3 folds.", ""]
    if "cold_start(<90d)" in cs.index and "established" in cs.index:
        gap = 100 * (cs.loc["cold_start(<90d)", "rmsse_lgbm"] / cs.loc["established", "rmsse_lgbm"] - 1)
        lines += ["## 2. Cold-start items (<90 days of history)",
                  f"- Evidence: `results/error_by_cold_start.csv`. Cold-start RMSSE is {cs.loc['cold_start(<90d)', 'rmsse_lgbm']:.2f} vs "
                  f"{cs.loc['established', 'rmsse_lgbm']:.2f} for established items ({gap:+.0f}%), over {int(cs.loc['cold_start(<90d)', 'n_series'])} series.",
                  "- Testable fix: back off to department/store-level means with a learned shrinkage weight by item age (`age_days` feature + `gmean_*` features); accept if cold-start RMSSE improves without hurting established items.", ""]
    lo, hi = vt["improvement_vs_snaive_pct"].idxmin(), vt["improvement_vs_snaive_pct"].idxmax()
    lines += ["## 3. Accuracy is not uniform across volume (fairness check)",
              f"- Evidence: `results/error_by_volume_tercile.csv`. Gain over seasonal naive ranges from {vt.loc[lo, 'improvement_vs_snaive_pct']:.1f}% ({lo}) "
              f"to {vt.loc[hi, 'improvement_vs_snaive_pct']:.1f}% ({hi}).",
              "- Testable fix: train with volume-aware sample weights (or per-volume-tercile models) and check the weakest tercile's gain rises while WRMSSE does not worsen.", "",
              "## Drivers (TreeSHAP)", "Top 5 features by mean |SHAP|: " + ", ".join(f"`{k}`" for k in shap_imp.tail(5).index[::-1]) + ".",
              "", "## Worst series", "See `results/worst_20_series.csv` (often new items, stock-outs and price promotions)."]
    (out / "findings.md").write_text("\n".join(lines) + "\n")
