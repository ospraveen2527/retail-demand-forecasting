# Model card: global LightGBM demand forecaster

**Intended use.** 28-day-ahead daily unit-sales forecasts per item x store, with P10/P50/P90 intervals, for replenishment planning
(retail/grocery-style, high-frequency, price-and-calendar-driven demand).

**Not for.** Long-horizon (> 28 days) or intraday forecasting; new stores or countries without retraining; items with no sales history;
decisions where under-coverage in a segment is costly without checking `calibration_by_segment.csv`; anything involving individuals.

**Model.** One global LightGBM (Tweedie, variance power ~1.2, params in `configs/`) trained on all series; quantile LightGBM
(alpha 0.1/0.5/0.9) with conformalised quantile regression adjustment. Direct strategy: every sales feature shifted by 28 days.

**Training data.** M5 Walmart schema (`calendar.csv`, `sales_train_evaluation.csv`, `sell_prices.csv`). **The shipped run used synthetic M5-format data**;
regenerate this card's numbers on real M5 (`results/RESULTS.md`) before relying on it.

**Metrics (synthetic demo run; replace with M5 numbers).** CV WRMSSE 0.861 +/- 0.124 vs seasonal naive 1.141; final test 35.3% lower
WRMSSE than seasonal naive, 80% interval coverage 80.7%. By segment (`results/error_by_*.csv`): RMSSE by intermittency bucket
0.70-0.79; volume terciles gain 24-29% over seasonal naive; cold-start items RMSSE 1.00 vs 0.72 established.

**Known failure modes.**
* **New / cold-start items** (< 90 days history): markedly worse, under-forecast (bias -0.57 in the demo).
* **Stock-outs:** zero days that are supply failures look like zero demand; masked in training by a heuristic, but still hurt scoring.
* **Promotions not in the data:** only price, event and SNAP flags are known; unobserved promotions and weather are not modelled.
* **Fast sellers under-covered:** the 80% interval covered ~76% for fast movers in the demo even after per-bucket conformal adjustment.
* **Regime change** (supply shocks, new competitors): see drift monitoring; the model is not adaptive between retrainings.

**Fairness across segments.** Reported per category, store, price band, intermittency bucket and volume tercile. The goal is that accuracy
is not good only on high-volume items; check `error_by_volume_tercile.csv` after every retrain.

**Reproducibility.** Fixed seed, deterministic LightGBM, config hash + data hash + git commit in `results/experiment_log.csv`
and `models/bundle_meta.json`.
