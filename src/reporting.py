"""Collect result tables into results/RESULTS.md."""
from __future__ import annotations

import json

import pandas as pd

from .config import load_config, resolve


def _md(path, floatfmt="{:.3f}") -> str:
    if not path.exists():
        return "_not run yet_\n"
    t = pd.read_csv(path)
    return t.to_markdown(index=False, floatfmt=".3f") if hasattr(t, "to_markdown") else t.to_string(index=False)


def write_results(cfg: dict | None = None) -> str:
    cfg = cfg or load_config()
    r = resolve(cfg, "results")
    parts = ["# Results", "", f"_Data source: **{cfg['data']['source']}**. Rolling-origin CV, horizon {cfg['horizon']} days._", ""]
    for title, f in [("Fold definitions", "fold_definitions.csv"), ("CV summary (mean/std across folds)", "cv_summary.csv"),
                     ("Ablation: do price / event / grouped features help?", "ablation.csv"),
                     ("Interval coverage (target 80%)", "coverage.csv"),
                     ("Calibration by segment", "calibration_by_segment.csv"),
                     ("Business-cost comparison of reorder policies", "business_cost.csv"),
                     ("Error by intermittency bucket", "error_by_bucket.csv"),
                     ("Cold start vs established", "error_by_cold_start.csv"),
                     ("Error by volume tercile (fairness)", "error_by_volume_tercile.csv"),
                     ("Aggregate-level (hierarchy) error", "error_by_hierarchy_level.csv")]:
        parts += [f"## {title}", _md(r / f), ""]
    ft = r / "final_test.json"
    if ft.exists():
        j = json.loads(ft.read_text())
        parts += ["## Final test (evaluated once)", f"Period {j['period']}. **{j['headline']}**", "",
                  f"- LightGBM WRMSSE {j['lgbm']['wrmsse']:.3f} | seasonal naive {j['snaive']['wrmsse']:.3f} | 28d MA {j['ma28']['wrmsse']:.3f} | naive {j['naive']['wrmsse']:.3f}",
                  f"- 80% interval coverage {j['coverage_80_conformal']:.3f} (raw {j['coverage_80_raw']:.3f}), mean width {j['interval_width_conformal']:.2f}", ""]
    text = "\n".join(parts)
    (r / "RESULTS.md").write_text(text)
    return text
