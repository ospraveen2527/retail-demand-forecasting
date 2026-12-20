"""Phase 10: weekly forecast-vs-actual log and a simple drift alert (backtested on held-out weeks)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import load_config, resolve


def weekly_error_log(preds: pd.DataFrame, model: str = "lgbm") -> pd.DataFrame:
    """Scaled absolute error per week: sum|y-p| / sum(y) (WAPE), one row per forecast week."""
    p = preds.copy()
    p["week"] = p["date"].dt.to_period("W").dt.start_time
    g = p.groupby("week").apply(lambda x: pd.Series({
        "actual": x["sales"].sum(), "forecast": x[model].sum(),
        "wape": (x["sales"] - x[model]).abs().sum() / max(x["sales"].sum(), 1e-9)}), include_groups=False)
    return g.reset_index().sort_values("week")


def add_drift_alert(log: pd.DataFrame, ref_mean: float, ref_std: float, rolling_weeks: int = 2, sigma: float = 2.0) -> pd.DataFrame:
    log = log.copy()
    log["rolling_wape"] = log["wape"].rolling(rolling_weeks, min_periods=1).mean()
    log["threshold"] = ref_mean + sigma * ref_std
    log["drift_alert"] = log["rolling_wape"] > log["threshold"]
    return log


def run_monitoring(cfg: dict | None = None, inject_drift: bool = False) -> pd.DataFrame:
    """Reference = weekly error of the earliest CV fold (mean, std). Monitored = every later week."""
    cfg = cfg or load_config()
    out = resolve(cfg, "results")
    preds = pd.read_parquet(out / "cv_predictions.parquet")
    preds["date"] = pd.to_datetime(preds["date"])
    ref_fold = preds["fold"].min()
    ref = weekly_error_log(preds[preds["fold"] == ref_fold])
    mon = weekly_error_log(preds[preds["fold"] != ref_fold])
    if inject_drift:  # demo: pretend demand shifted +60% in the last 2 weeks
        mon.loc[mon.index[-2:], "wape"] *= 1.6
    m = cfg["monitoring"]
    log = add_drift_alert(mon, ref["wape"].mean(), ref["wape"].std(ddof=0), m["rolling_weeks"], m["sigma"])
    log.to_csv(out / ("monitoring_log_drift_demo.csv" if inject_drift else "monitoring_log.csv"), index=False)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(log["week"], log["rolling_wape"], marker="o", label="rolling WAPE")
    ax.axhline(log["threshold"].iloc[0], color="r", ls="--", label=f"mean+{m['sigma']}sd of reference fold")
    ax.scatter(log.loc[log.drift_alert, "week"], log.loc[log.drift_alert, "rolling_wape"], color="r", zorder=3, label="alert")
    ax.legend(); ax.set_title("Weekly forecast error and drift alert"); fig.tight_layout()
    fig.savefig(out / "figures" / ("monitoring_drift_demo.png" if inject_drift else "monitoring.png"), dpi=110)
    plt.close(fig)
    print(f"[monitor] weeks={len(log)} alerts={int(log['drift_alert'].sum())} (inject_drift={inject_drift})")
    return log
