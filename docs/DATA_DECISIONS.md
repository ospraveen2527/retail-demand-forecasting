# Data-quality decisions

| Issue | Detection | Decision | Where |
|---|---|---|---|
| **Leading zeros** before launch (sales 0, price missing) | `first_sale_date` = first day with sales > 0 | Rows before it are `is_active=False`: excluded from training **and** scoring | `data.flag_launch_and_stockouts` |
| **Stock-outs** (zero runs in fast sellers) | zero run >= 14 days in an item averaging >= 2 units/day | Flagged `is_stockout`; **masked from training targets**, kept in scoring (the model is judged on what the business observed). Toggle: `cleaning.mask_stockouts_in_training` | same |
| **Missing prices** | NaN `sell_price` pre-launch | kept as NaN (LightGBM handles it); validation requires >= 95% price coverage on active rows | `data.validate` |
| **Series with no history at cut** | `scale` undefined | excluded from RMSSE (as in M5) but included in MAE/bias | `metrics.series_stats` |

Leading zeros are removed using the *true* first sale only for **row selection** (which rows to train/score). Features use a
*causal* "has sold yet" flag, so no future information leaks into any feature (tested).

Validation checks (`data.validate`, run as tests): full id x date grid, continuous dates, no null/negative sales, unique (id, date),
price coverage, no sales before first sale.
