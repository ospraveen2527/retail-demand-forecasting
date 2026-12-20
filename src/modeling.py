"""Phase 5: global LightGBM (Tweedie), rolling-origin CV vs baselines, serving bundle and one-shot final test."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from .baselines import BASELINES, baseline_forecasts
from .config import config_hash, load_config, resolve
from .cv import fold_table, make_folds, split_masks
from .data import load_long, long_path
from .experiment_log import log_run
from .features import CAT_FEATURES, feature_names
from .metrics import score, series_stats
from .utils import file_hash, set_seed

FEATURES_FILE = "features.parquet"


def load_features(cfg: dict) -> pd.DataFrame:
    return pd.read_parquet(resolve(cfg, "processed") / FEATURES_FILE)


def cat_feats(feats: list[str]) -> list[str]:
    return [c for c in CAT_FEATURES if c in feats]


def train_mask(df: pd.DataFrame, cfg: dict) -> np.ndarray:
    m = df["is_active"].to_numpy() & df["sales"].notna().to_numpy()
    if cfg["cleaning"]["mask_stockouts_in_training"]:
        m &= ~df["is_stockout"].to_numpy()
    return m


def lgb_params(cfg: dict, **over) -> dict:
    p = dict(cfg["model"]["params"])
    p["seed"] = cfg["seed"]
    p.update(over)
    return p


def fit_point(X_tr, y_tr, X_es, y_es, cfg: dict, feats: list[str], rounds: int | None = None, params=None):
    """Tweedie model. With X_es given: early stopping; with rounds given: fixed number of trees."""
    p = params or lgb_params(cfg)
    ds = lgb.Dataset(X_tr[feats], y_tr, categorical_feature=cat_feats(feats), free_raw_data=False)
    if rounds is not None:
        return lgb.train(p, ds, num_boost_round=rounds)
    dv = lgb.Dataset(X_es[feats], y_es, reference=ds)
    return lgb.train(p, ds, num_boost_round=cfg["model"]["n_estimators"], valid_sets=[dv],
                     callbacks=[lgb.early_stopping(cfg["model"]["early_stopping_rounds"], verbose=False)])


def fit_quantile(X_tr, y_tr, cfg: dict, feats: list[str], alpha: float):
    p = lgb_params(cfg, objective="quantile", alpha=alpha, metric="quantile")
    ds = lgb.Dataset(X_tr[feats], y_tr, categorical_feature=cat_feats(feats))
    return lgb.train(p, ds, num_boost_round=cfg["uncertainty"]["n_estimators"])


def inner_split(df: pd.DataFrame, cut, h: int, cfg: dict):
    """Training rows <= cut-h, early-stopping/calibration window = the last h days before the cut."""
    es_start = pd.Timestamp(cut) - pd.Timedelta(days=h - 1)
    ok = train_mask(df, cfg)
    d = df["date"]
    tr = ok & (d < es_start).to_numpy()
    es = ok & ((d >= es_start) & (d <= cut)).to_numpy()
    return tr, es


def run_cv(cfg: dict, feats: list[str] | None = None, with_baselines: bool = True, df: pd.DataFrame | None = None,
           long: pd.DataFrame | None = None, tag: str = "lgbm"):
    """Evaluate the global model (and baselines) on every rolling-origin fold. Returns (results, preds)."""
    set_seed(cfg["seed"])
    feats = feats or feature_names(cfg)
    df = df if df is not None else load_features(cfg)
    long = long if long is not None else load_long(cfg)
    h = cfg["horizon"]
    folds, _ = make_folds(df["date"], cfg)
    res, preds = [], []
    for fold in folds:
        _, val_m = split_masks(df, fold)
        val = df[val_m & df["is_active"].to_numpy()].copy()
        stats = series_stats(long, fold["cut"])
        tr, es = inner_split(df, fold["cut"], h, cfg)
        model = fit_point(df[tr], df.loc[tr, "sales"], df[es], df.loc[es, "sales"], cfg, feats)
        val[tag] = np.clip(model.predict(val[feats], num_iteration=model.best_iteration), 0, None)
        if with_baselines:
            b = baseline_forecasts(long, fold["cut"], h)
            val = val.merge(b, on=["id", "date"], how="left")
        val["id"] = val["id"].astype(str)
        for m in ([tag] + (BASELINES if with_baselines else [])):
            r = score(val, m, stats)
            r.update({"model": m, "fold": fold["name"], "best_iter": model.best_iteration if m == tag else np.nan})
            res.append(r)
        val["fold"] = fold["name"]
        val["scale"] = val["id"].map(stats["scale"])
        val["weight"] = val["id"].map(stats["weight"])
        keep = ["fold", "id", "date", "sales", "scale", "weight", tag] + (BASELINES if with_baselines else [])
        preds.append(val[keep])
    res = pd.DataFrame(res)
    base = res[res.model == "snaive"].set_index("fold")["wrmsse"] if with_baselines else None
    if base is not None:
        res["improvement_vs_snaive_pct"] = [100 * (1 - r.wrmsse / base[r.fold]) for r in res.itertuples()]
    return res, pd.concat(preds, ignore_index=True)


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ["wrmsse", "mean_rmsse", "mae", "bias", "improvement_vs_snaive_pct"] if c in res.columns]
    g = res.groupby("model")[cols].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    return g.reset_index().sort_values("wrmsse_mean")


def cv_main(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    out = resolve(cfg, "results")
    feats = feature_names(cfg)
    res, preds = run_cv(cfg, feats)
    summ = summarize(res)
    res.to_csv(out / "cv_results_by_fold.csv", index=False)
    summ.to_csv(out / "cv_summary.csv", index=False)
    preds.to_parquet(out / "cv_predictions.parquet", index=False)
    df = pd.read_parquet(resolve(cfg, "processed") / FEATURES_FILE, columns=["date"])
    folds, final = make_folds(df["date"], cfg)
    fold_table(folds, final).to_csv(out / "fold_definitions.csv", index=False)
    row = summ[summ.model == "lgbm"].iloc[0]
    log_run(cfg, "cv_global_lgbm", len(feats), {"cv_wrmsse_mean": row.wrmsse_mean, "cv_wrmsse_std": row.wrmsse_std,
            "cv_mae_mean": row.mae_mean}, data_version=file_hash(long_path(cfg)))
    print(summ.to_string(index=False))
    return summ


# ----------------------------- serving bundle & final test -----------------------------
def bundle_path(cfg: dict) -> Path:
    return resolve(cfg, "models") / "bundle.joblib"


def cqr_quantile(y, lo, hi, alpha: float) -> float:
    """Conformalised quantile regression adjustment (Romano et al. 2019)."""
    s = np.maximum(lo - y, y - hi)
    n = len(s)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(s, level))


def cost_alpha(cfg: dict) -> float:
    cu, co = cfg["cost"]["stockout_per_unit"], cfg["cost"]["overstock_per_unit"]
    return cu / (cu + co)


def train_bundle(cfg: dict | None = None, df: pd.DataFrame | None = None) -> dict:
    """Train point + quantile models on all data <= final cut. Never reads the final test window's targets."""
    cfg = cfg or load_config()
    set_seed(cfg["seed"])
    df = df if df is not None else load_features(cfg)
    feats = feature_names(cfg)
    h = cfg["horizon"]
    _, final = make_folds(df["date"], cfg)
    cut = final["cut"]
    tr, es = inner_split(df, cut, h, cfg)
    point_es = fit_point(df[tr], df.loc[tr, "sales"], df[es], df.loc[es, "sales"], cfg, feats)
    best = int(point_es.best_iteration or cfg["model"]["n_estimators"])
    full = train_mask(df, cfg) & (df["date"] <= cut).to_numpy()
    point = fit_point(df[full], df.loc[full, "sales"], None, None, cfg, feats, rounds=best)
    qs = sorted(set(cfg["uncertainty"]["quantiles"]))
    quant = {}
    for a in qs:                                   # quantile models: calibrate on inner split, refit on all
        m_in = fit_quantile(df[tr], df.loc[tr, "sales"], cfg, feats, a)
        quant[a] = (m_in, fit_quantile(df[full], df.loc[full, "sales"], cfg, feats, a))
    lo_a, hi_a = qs[0], qs[-1]
    cal = df[es]
    lo = np.clip(quant[lo_a][0].predict(cal[feats]), 0, None)
    hi = np.clip(quant[hi_a][0].predict(cal[feats]), 0, None)
    q = cqr_quantile(cal["sales"].to_numpy(float), lo, hi, cfg["uncertainty"]["conformal_alpha"])
    bundle = {"point": point, "quantiles": {a: m[1] for a, m in quant.items()}, "conformal_q": q,
              "features": feats, "train_end": pd.Timestamp(cut), "config_hash": config_hash(cfg),
              "data_version": file_hash(resolve(cfg, "processed") / FEATURES_FILE), "best_iter": best,
              "seed": cfg["seed"], "horizon": h}
    joblib.dump(bundle, bundle_path(cfg))
    meta = {k: (str(v) if not isinstance(v, (int, float, str, list)) else v) for k, v in bundle.items()
            if k not in ("point", "quantiles")}
    (resolve(cfg, "models") / "bundle_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[bundle] saved {bundle_path(cfg).name}; train_end={cut.date()}, best_iter={best}, conformal_q={q:.3f}")
    return bundle


def final_test(cfg: dict | None = None, force: bool = False) -> dict:
    """Evaluate ONCE on the untouched last 28 days. A lock file prevents accidental re-use."""
    cfg = cfg or load_config()
    out = resolve(cfg, "results")
    lock = out / ".final_test_done"
    if lock.exists() and not force:
        raise RuntimeError("Final test already evaluated once. Re-running it would turn the test set into a "
                           "validation set. Pass force=True only if you accept that.")
    from .metrics import interval_coverage, interval_width
    df, long = load_features(cfg), load_long(cfg)
    bundle = joblib.load(bundle_path(cfg))
    feats = bundle["features"]
    _, final = make_folds(df["date"], cfg)
    assert pd.Timestamp(bundle["train_end"]) == pd.Timestamp(final["cut"]), "bundle was not trained at the final cut"
    _, val_m = split_masks(df, final)
    val = df[val_m & df["is_active"].to_numpy()].copy()
    val["id"] = val["id"].astype(str)
    stats = series_stats(long, final["cut"])
    val["lgbm"] = np.clip(bundle["point"].predict(val[feats]), 0, None)
    val = val.merge(baseline_forecasts(long, final["cut"], cfg["horizon"]), on=["id", "date"], how="left")
    qs = sorted(bundle["quantiles"])
    P = np.sort(np.column_stack([np.clip(bundle["quantiles"][a].predict(val[feats]), 0, None) for a in qs]), axis=1)
    q = bundle["conformal_q"]
    lo, hi = np.clip(P[:, 0] - q, 0, None), P[:, -1] + q
    result = {"period": f"{final['val_start'].date()} to {final['val_end'].date()}"}
    for m in ["lgbm"] + BASELINES:
        result[m] = score(val, m, stats)
    base = result["snaive"]["wrmsse"]
    result["improvement_vs_snaive_pct"] = 100 * (1 - result["lgbm"]["wrmsse"] / base)
    result["coverage_80_raw"] = interval_coverage(val["sales"], P[:, 0], P[:, -1])
    result["coverage_80_conformal"] = interval_coverage(val["sales"], lo, hi)
    result["interval_width_conformal"] = interval_width(lo, hi)
    result["headline"] = (f"{result['improvement_vs_snaive_pct']:.1f}% lower WRMSSE than seasonal naive; "
                          f"80% interval covers {100 * result['coverage_80_conformal']:.1f}%")
    (out / "final_test.json").write_text(json.dumps(result, indent=2, default=float))
    lock.write_text(pd.Timestamp.now().isoformat())
    log_run(cfg, "final_test", len(feats), {"test_wrmsse": result["lgbm"]["wrmsse"],
            "test_improvement_vs_snaive_pct": result["improvement_vs_snaive_pct"],
            "test_cov80": result["coverage_80_conformal"]}, data_version=bundle["data_version"])
    print("[final test]", result["headline"])
    return result
