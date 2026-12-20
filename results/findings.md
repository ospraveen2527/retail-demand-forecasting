# Error-analysis findings (auto-generated from results tables)

> Numbers below come from the current run. When you switch to real M5 data, re-run and re-read them:
> the *structure* (evidence -> fix) stays, the conclusions may change.

## 1. Hardest intermittency bucket: fast
- Evidence: `results/error_by_bucket.csv`, `figures/error_by_segment.png`. Highest RMSSE bucket: **fast** (0.79 vs 0.70 for the best bucket); improvement over seasonal naive there is 26.3%.
- Testable fix: inspect the worst series in that bucket for stock-outs, promotions and price changes, then add the missing driver or tighten stock-out masking; accept if bucket RMSSE falls on >= 2 of 3 folds.

## 2. Cold-start items (<90 days of history)
- Evidence: `results/error_by_cold_start.csv`. Cold-start RMSSE is 1.00 vs 0.72 for established items (+40%), over 30 series.
- Testable fix: back off to department/store-level means with a learned shrinkage weight by item age (`age_days` feature + `gmean_*` features); accept if cold-start RMSSE improves without hurting established items.

## 3. Accuracy is not uniform across volume (fairness check)
- Evidence: `results/error_by_volume_tercile.csv`. Gain over seasonal naive ranges from 24.0% (high_volume) to 28.7% (mid_volume).
- Testable fix: train with volume-aware sample weights (or per-volume-tercile models) and check the weakest tercile's gain rises while WRMSSE does not worsen.

## Drivers (TreeSHAP)
Top 5 features by mean |SHAP|: `item_id`, `dow`, `gmean_item_28`, `roll_mean_30`, `roll_mean_60`.

## Worst series
See `results/worst_20_series.csv` (often new items, stock-outs and price promotions).
