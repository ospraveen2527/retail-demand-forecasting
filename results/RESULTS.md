# Results

_Data source: **synthetic**. Rolling-origin CV, horizon 28 days._

## Fold definitions
| name       | cut        | val_start   | val_end    |
|:-----------|:-----------|:------------|:-----------|
| fold1      | 2012-09-11 | 2012-09-12  | 2012-10-09 |
| fold2      | 2012-11-06 | 2012-11-07  | 2012-12-04 |
| fold3      | 2013-01-01 | 2013-01-02  | 2013-01-29 |
| final_test | 2013-01-29 | 2013-01-30  | 2013-02-26 |

## CV summary (mean/std across folds)
| model   |   wrmsse_mean |   wrmsse_std |   mean_rmsse_mean |   mean_rmsse_std |   mae_mean |   mae_std |   bias_mean |   bias_std |   improvement_vs_snaive_pct_mean |   improvement_vs_snaive_pct_std |
|:--------|--------------:|-------------:|------------------:|-----------------:|-----------:|----------:|------------:|-----------:|---------------------------------:|--------------------------------:|
| lgbm    |         0.861 |        0.124 |             0.759 |            0.032 |      1.265 |     0.096 |      -0.052 |      0.391 |                           24.837 |                           7.284 |
| ma28    |         0.901 |        0.067 |             0.790 |            0.022 |      1.334 |     0.049 |      -0.077 |      0.289 |                           21.133 |                           1.792 |
| snaive  |         1.141 |        0.060 |             1.028 |            0.039 |      1.635 |     0.048 |       0.081 |      0.170 |                            0.000 |                           0.000 |
| naive   |         1.401 |        0.052 |             1.107 |            0.080 |      2.024 |     0.196 |       1.038 |      0.471 |                          -23.114 |                          10.697 |

## Ablation: do price / event / grouped features help?
| variant         |   n_features |   wrmsse_mean |   wrmsse_std |   mae_mean |   rmsse_FOODS |   rmsse_HOBBIES |   rmsse_HOUSEHOLD |   rmsse_fast |   rmsse_intermittent |   rmsse_medium |   delta_vs_all_pct |
|:----------------|-------------:|--------------:|-------------:|-----------:|--------------:|----------------:|------------------:|-------------:|---------------------:|---------------:|-------------------:|
| all_features    |           48 |         0.861 |        0.124 |      1.265 |         0.744 |           0.818 |             0.738 |        0.786 |                0.700 |          0.736 |              0.000 |
| no_price        |           43 |         0.936 |        0.159 |      1.340 |         0.781 |           0.822 |             0.747 |        0.821 |                0.710 |          0.738 |              8.796 |
| no_event        |           44 |         0.873 |        0.134 |      1.273 |         0.751 |           0.817 |             0.739 |        0.788 |                0.707 |          0.741 |              1.415 |
| no_grouped      |           36 |         0.859 |        0.124 |      1.271 |         0.746 |           0.815 |             0.735 |        0.784 |                0.703 |          0.737 |             -0.205 |
| no_lags_rolling |           34 |         0.871 |        0.126 |      1.277 |         0.749 |           0.832 |             0.743 |        0.794 |                0.703 |          0.745 |              1.255 |

## Interval coverage (target 80%)
| segment_type   | segment   | method              |    n |   coverage |   target |   avg_width |
|:---------------|:----------|:--------------------|-----:|-----------:|---------:|------------:|
| overall        | all       | raw_quantile        | 8650 |      0.780 |    0.800 |       3.276 |
| overall        | all       | conformal_global    | 8650 |      0.786 |    0.800 |       3.280 |
| overall        | all       | conformal_by_bucket | 8650 |      0.801 |    0.800 |       3.385 |

## Calibration by segment
| segment_type   | segment      | method              |    n |   coverage |   target |   avg_width |
|:---------------|:-------------|:--------------------|-----:|-----------:|---------:|------------:|
| bucket         | fast         | raw_quantile        | 5012 |      0.724 |    0.800 |       4.581 |
| bucket         | fast         | conformal_global    | 5012 |      0.727 |    0.800 |       4.585 |
| bucket         | fast         | conformal_by_bucket | 5012 |      0.759 |    0.800 |       4.769 |
| bucket         | intermittent | raw_quantile        | 1650 |      0.871 |    0.800 |       0.889 |
| bucket         | intermittent | conformal_global    | 1650 |      0.872 |    0.800 |       0.892 |
| bucket         | intermittent | conformal_by_bucket | 1650 |      0.871 |    0.800 |       0.889 |
| bucket         | medium       | raw_quantile        | 1988 |      0.847 |    0.800 |       1.968 |
| bucket         | medium       | conformal_global    | 1988 |      0.861 |    0.800 |       1.971 |
| bucket         | medium       | conformal_by_bucket | 1988 |      0.847 |    0.800 |       1.968 |
| store_id       | CA_1         | raw_quantile        | 2882 |      0.765 |    0.800 |       3.238 |
| store_id       | CA_1         | conformal_global    | 2882 |      0.773 |    0.800 |       3.242 |
| store_id       | CA_1         | conformal_by_bucket | 2882 |      0.787 |    0.800 |       3.346 |
| store_id       | CA_2         | raw_quantile        | 2883 |      0.801 |    0.800 |       3.272 |
| store_id       | CA_2         | conformal_global    | 2883 |      0.807 |    0.800 |       3.276 |
| store_id       | CA_2         | conformal_by_bucket | 2883 |      0.817 |    0.800 |       3.377 |
| store_id       | CA_3         | raw_quantile        | 2885 |      0.775 |    0.800 |       3.318 |
| store_id       | CA_3         | conformal_global    | 2885 |      0.777 |    0.800 |       3.322 |
| store_id       | CA_3         | conformal_by_bucket | 2885 |      0.798 |    0.800 |       3.432 |
| cat_id         | FOODS        | raw_quantile        | 4452 |      0.798 |    0.800 |       3.397 |
| cat_id         | FOODS        | conformal_global    | 4452 |      0.805 |    0.800 |       3.401 |
| cat_id         | FOODS        | conformal_by_bucket | 4452 |      0.813 |    0.800 |       3.499 |
| cat_id         | HOBBIES      | raw_quantile        | 1930 |      0.706 |    0.800 |       3.762 |
| cat_id         | HOBBIES      | conformal_global    | 1930 |      0.708 |    0.800 |       3.766 |
| cat_id         | HOBBIES      | conformal_by_bucket | 1930 |      0.733 |    0.800 |       3.902 |
| cat_id         | HOUSEHOLD    | raw_quantile        | 2268 |      0.810 |    0.800 |       2.625 |
| cat_id         | HOUSEHOLD    | conformal_global    | 2268 |      0.814 |    0.800 |       2.629 |
| cat_id         | HOUSEHOLD    | conformal_by_bucket | 2268 |      0.834 |    0.800 |       2.722 |

## Business-cost comparison of reorder policies
| policy               |   total_cost |   stockout_cost |   overstock_cost |   cost_per_unit_demand |   service_level |   avg_order_qty |
|:---------------------|-------------:|----------------:|-----------------:|-----------------------:|----------------:|----------------:|
| cost-optimal (P75)   |    19194.000 |        9621.000 |         9573.000 |                  0.971 |           0.824 |           3.021 |
| P90                  |    20509.000 |        5436.000 |        15073.000 |                  1.038 |           0.900 |           3.818 |
| mean (Tweedie point) |    21748.000 |       16638.000 |         5110.000 |                  1.100 |           0.697 |           2.235 |
| median (P50)         |    23137.000 |       18681.000 |         4456.000 |                  1.170 |           0.657 |           2.080 |

## Error by intermittency bucket
| bucket       |   n_rows |   n_series |   rmsse_lgbm |   mae_lgbm |   rmsse_snaive |   mae_snaive |   improvement_vs_snaive_pct |   bias_lgbm |
|:-------------|---------:|-----------:|-------------:|-----------:|---------------:|-------------:|----------------------------:|------------:|
| fast         |     5012 |         65 |        0.786 |      1.737 |          1.066 |        2.294 |                      26.270 |      -0.088 |
| intermittent |     1650 |         24 |        0.700 |      0.412 |          0.984 |        0.510 |                      28.803 |      -0.029 |
| medium       |     1988 |         28 |        0.736 |      0.773 |          0.969 |        0.905 |                      24.112 |       0.049 |

## Cold start vs established
| cold_start       |   n_rows |   n_series |   rmsse_lgbm |   mae_lgbm |   rmsse_snaive |   mae_snaive |   improvement_vs_snaive_pct |   bias_lgbm |
|:-----------------|---------:|-----------:|-------------:|-----------:|---------------:|-------------:|----------------------------:|------------:|
| cold_start(<90d) |     1258 |         30 |        1.004 |      2.286 |          1.178 |        2.611 |                      14.788 |      -0.566 |
| established      |     7392 |         99 |        0.718 |      1.088 |          1.004 |        1.469 |                      28.441 |       0.043 |

## Error by volume tercile (fairness)
| volume_tercile   |   n_rows |   n_series |   rmsse_lgbm |   mae_lgbm |   rmsse_snaive |   mae_snaive |   improvement_vs_snaive_pct |   bias_lgbm |
|:-----------------|---------:|-----------:|-------------:|-----------:|---------------:|-------------:|----------------------------:|------------:|
| high_volume      |     2884 |         37 |        0.848 |      2.212 |          1.116 |        2.863 |                      24.032 |      -0.140 |
| low_volume       |     2884 |         37 |        0.720 |      0.518 |          0.978 |        0.581 |                      26.393 |       0.007 |
| mid_volume       |     2828 |         38 |        0.706 |      1.045 |          0.990 |        1.427 |                      28.654 |       0.013 |

## Aggregate-level (hierarchy) error
| level    | model   |   WAPE |   bias_pct |
|:---------|:--------|-------:|-----------:|
| total    | lgbm    |  0.127 |     -1.982 |
| total    | snaive  |  0.115 |      3.587 |
| store    | lgbm    |  0.155 |     -1.982 |
| store    | snaive  |  0.186 |      3.587 |
| category | lgbm    |  0.162 |     -1.982 |
| category | snaive  |  0.162 |      3.587 |

## Final test (evaluated once)
Period 2013-01-30 to 2013-02-26. **35.3% lower WRMSSE than seasonal naive; 80% interval covers 80.7%**

- LightGBM WRMSSE 0.724 | seasonal naive 1.120 | 28d MA 0.796 | naive 1.168
- 80% interval coverage 0.807 (raw 0.807), mean width 3.32
