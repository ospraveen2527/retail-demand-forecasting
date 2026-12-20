# Feature registry

| Feature | Group | Definition | Leakage note |
|---|---|---|---|
| `lag_28` | lag | sales 28 days earlier | lag >= horizon (28); uses only data <= origin |
| `lag_35` | lag | sales 35 days earlier | lag >= horizon (28); uses only data <= origin |
| `lag_42` | lag | sales 42 days earlier | lag >= horizon (28); uses only data <= origin |
| `lag_56` | lag | sales 56 days earlier | lag >= horizon (28); uses only data <= origin |
| `roll_mean_7` | rolling | mean of sales over 7 days, series shifted by 28 | shifted by horizon |
| `roll_std_7` | rolling | std of sales over 7 days, series shifted by 28 | shifted by horizon |
| `roll_mean_14` | rolling | mean of sales over 14 days, series shifted by 28 | shifted by horizon |
| `roll_std_14` | rolling | std of sales over 14 days, series shifted by 28 | shifted by horizon |
| `roll_mean_30` | rolling | mean of sales over 30 days, series shifted by 28 | shifted by horizon |
| `roll_std_30` | rolling | std of sales over 30 days, series shifted by 28 | shifted by horizon |
| `roll_mean_60` | rolling | mean of sales over 60 days, series shifted by 28 | shifted by horizon |
| `roll_std_60` | rolling | std of sales over 60 days, series shifted by 28 | shifted by horizon |
| `roll_mean_180` | rolling | mean of sales over 180 days, series shifted by 28 | shifted by horizon |
| `roll_std_180` | rolling | std of sales over 180 days, series shifted by 28 | shifted by horizon |
| `gmean_store_7` | grouped | mean sales of the store group, 7-day rolling, shifted by 28 | group aggregate of shifted sales |
| `gmean_store_28` | grouped | mean sales of the store group, 28-day rolling, shifted by 28 | group aggregate of shifted sales |
| `gmean_dept_7` | grouped | mean sales of the dept group, 7-day rolling, shifted by 28 | group aggregate of shifted sales |
| `gmean_dept_28` | grouped | mean sales of the dept group, 28-day rolling, shifted by 28 | group aggregate of shifted sales |
| `gmean_cat_7` | grouped | mean sales of the cat group, 7-day rolling, shifted by 28 | group aggregate of shifted sales |
| `gmean_cat_28` | grouped | mean sales of the cat group, 28-day rolling, shifted by 28 | group aggregate of shifted sales |
| `gmean_item_7` | grouped | mean sales of the item group, 7-day rolling, shifted by 28 | group aggregate of shifted sales |
| `gmean_item_28` | grouped | mean sales of the item group, 28-day rolling, shifted by 28 | group aggregate of shifted sales |
| `gmean_store_dept_7` | grouped | mean sales of the store_dept group, 7-day rolling, shifted by 28 | group aggregate of shifted sales |
| `gmean_store_dept_28` | grouped | mean sales of the store_dept group, 28-day rolling, shifted by 28 | group aggregate of shifted sales |
| `gmean_store_cat_7` | grouped | mean sales of the store_cat group, 7-day rolling, shifted by 28 | group aggregate of shifted sales |
| `gmean_store_cat_28` | grouped | mean sales of the store_cat group, 28-day rolling, shifted by 28 | group aggregate of shifted sales |
| `zero_share` | intermittency | share of zero-sales days in last 28 days (shifted) | shifted |
| `days_since_sale` | intermittency | days since last sale, measured at the origin | shifted |
| `age_days` | age | days since first observed sale, measured at the origin | causal cumulative flag, shifted |
| `price` | price | current selling price | price list known in advance |
| `price_rel_expmean` | price | price / expanding mean of own past prices | uses only past+current prices |
| `price_to_expmax` | price | price / expanding max of own prices | uses only past+current prices |
| `price_wow` | price | week-over-week price change | past prices only |
| `price_mom` | price | price / 28-day mean price | past prices only |
| `dow` | calendar | day of week | calendar is known in advance |
| `dom` | calendar | day of month | calendar is known in advance |
| `month` | calendar | month | calendar is known in advance |
| `weekofyear` | calendar | ISO week | calendar is known in advance |
| `is_weekend` | calendar | weekend flag | calendar is known in advance |
| `event_name_1` | event | event name (categorical) | calendar is known in advance |
| `event_type_1` | event | event type (categorical) | calendar is known in advance |
| `days_to_next_event` | event | days until next event | calendar is known in advance |
| `snap` | snap | SNAP benefit day for the store's state | calendar is known in advance |
| `item_id` | id | item_id as native LightGBM categorical | static attribute |
| `dept_id` | id | dept_id as native LightGBM categorical | static attribute |
| `cat_id` | id | cat_id as native LightGBM categorical | static attribute |
| `store_id` | id | store_id as native LightGBM categorical | static attribute |
| `state_id` | id | state_id as native LightGBM categorical | static attribute |
