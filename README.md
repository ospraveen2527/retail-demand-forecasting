# Retail Demand Forecasting System (M5-style, global LightGBM)

Forecast **daily unit sales for every item in every store for the next 28 days**, with **P10 / P50 / P90** intervals,
then serve them through a **FastAPI** endpoint and a **Streamlit** dashboard.

> **Research question:** *Do price and event features improve forecasts, and for which item types?*
> Answered by the ablation in `results/ablation.csv` (see [Results](#results)).

**Business use:** replenishment planning. Intervals feed a newsvendor-style reorder rule; the cost simulation
(`results/business_cost.csv`) shows which reorder policy minimises stock-out + overstock cost.


## Dashboard Screenshots

### 1. Forecast Overview
![Dashboard Overview](docs/dashboard_overview.png)

### 2. Daily Demand Forecast
![Daily Forecast](docs/daily_forecast.png)

### 3. Model Performance
![Model Performance](docs/model_performance.png)



## Important: what data this ships with

I could not download the Kaggle M5 data inside the build environment (no Kaggle login / network access), so the repo ships a
**synthetic generator that writes files in the exact M5 schema** (`calendar.csv`, `sales_train_evaluation.csv`, `sell_prices.csv`).
It includes weekly/yearly seasonality, events, SNAP days, promotions, intermittent items, late-launched items (leading zeros,
missing prices) and stock-out runs, so every pipeline stage, test and the Docker image work out of the box.
**All numbers in this README and `results/` are from the synthetic demo data, not M5.** To use real M5, see
[Use the real M5 data](#use-the-real-m5-data) - nothing else changes.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python scripts/run_pipeline.py all      # ~3 min on 1 CPU: data > features > tune > CV > ablation > intervals > analysis > bundle > final test > monitoring > report
pytest -q                               # 24 tests (leakage, metrics, CV, validation, API, dashboard)

uvicorn app.api:app --reload            # http://127.0.0.1:8000/docs
streamlit run app/dashboard.py          # dashboard
```

Single stages: `python scripts/run_pipeline.py {data|features|tune|cv|ablation|uncertainty|analysis|bundle|final|monitor|report}`.
`python scripts/run_pipeline.py serve` = data + features + model bundle only (fast; what Docker uses).

API example:

```
GET /forecast?store_id=CA_1&item_id=FOODS_1_000&horizon=28
-> {"store_id": "CA_1", "item_id": "FOODS_1_000", "origin": "2013-01-29", "horizon": 28,
    "points": [{"date": "2013-01-30", "p10": 0.0, "p50": 2.1, "p90": 5.3, "mean": 2.6}, ...]}
```

Docker: `docker build -t demand-forecaster . && docker run -p 8000:8000 demand-forecaster`
(first start builds the demo model bundle, ~1 min; mount `data/` and `models/` volumes for real data).

## Architecture

```mermaid
flowchart LR
  A[raw M5 CSVs] --> B[data.py: melt, merge, downcast, launch + stock-out flags, validation]
  B --> C[(long.parquet)]
  C --> D[features.py: leak-free lag / rolling / group / price / calendar]
  D --> E[(features.parquet)]
  E --> F[cv.py rolling-origin folds] --> G[modeling.py: Tweedie LightGBM vs baselines]
  E --> H[quantile.py: P10/P50/P90 + conformal + cost sim]
  G --> I[analysis.py: error, SHAP, cold start]
  G --> J[bundle.joblib]
  H --> J
  J --> K[predict.py: features rebuilt at forecast origin] --> L[FastAPI] & M[Streamlit]
  G --> N[monitoring.py: weekly log + drift alert]
```

## Repository layout

```
configs/config.yaml     all paths, seed, horizon, CV, feature, model, cost settings (best_params.yaml written by tuning)
src/                    synth, data, features, cv, metrics, baselines, modeling, quantile, ablation, tune,
                        analysis, predict, monitoring, reporting, experiment_log
app/                    api.py (FastAPI), dashboard.py (Streamlit)
scripts/run_pipeline.py stage runner
tests/                  pytest suite (also run by CI)
notebooks/01_eda.ipynb  executed EDA notebook with commentary
results/                CV tables, ablation, coverage, cost, error analysis, figures, experiment_log.csv, RESULTS.md
docs/                   MODEL_CARD.md, FEATURE_REGISTRY.md, DATA_DECISIONS.md, MONITORING.md
```

## Method (and why)

| Decision | Why |
|---|---|
| **Global** LightGBM over all series | thousands of related series share patterns; one model learns from all of them |
| **Tweedie** objective (power ~1.2) | sales are non-negative, skewed, zero-heavy |
| **Rolling-origin CV, never shuffled** | shuffled splits leak the future and inflate scores |
| **Direct strategy with 28-day shift** | every sales-derived feature is shifted by >= the horizon, so one feature table is valid for all 28 horizon days and nothing needs recursion |
| **Causal pre-launch mask** | "has this item sold yet?" is computed from past sales only, never from the true launch date |
| RMSSE / WRMSSE-style metric | scaled so series with different volumes are comparable; weighted by last-28-day revenue |
| Baselines first | naive, seasonal naive and 28-day MA must be beaten on the same folds |
| Intervals | inventory decisions depend on risk, not only the centre. Quantile LightGBM + conformalised quantile regression (CQR), also per intermittency bucket |

**Leakage defences (all tested):** features shifted by the horizon; test that rewrites all future sales and checks earlier
features are unchanged (plus a test that proves that test can fail); `predict.py` blanks every sale after the origin and must match
the offline feature table exactly; the last 28 days are evaluated **once** (a lock file stops accidental re-use).

## Results

Synthetic demo data (108 series, 3 stores, ~2 years). Full tables in `results/RESULTS.md`.

| CV (3 folds, mean +/- sd) | WRMSSE | MAE |
|---|---|---|
| **Global LightGBM** | **0.861 +/- 0.124** | **1.265** |
| 28-day moving average | 0.901 +/- 0.067 | 1.334 |
| Seasonal naive | 1.141 +/- 0.060 | 1.635 |
| Naive | 1.401 +/- 0.052 | 2.024 |

**Final test (evaluated once, 2013-01-30 to 2013-02-26): 35.3% lower WRMSSE than seasonal naive; 80% interval covers 80.7%.**

* **Ablation / research question:** removing price features worsens CV WRMSSE by **+8.8%**, event/SNAP features by +1.4%,
  lag+rolling by +1.3%; grouped statistics did not help here (-0.2%, i.e. no gain on this small dataset).
  Price matters because the generator has promotion elasticity, so this is a property of the demo data, not a claim about Walmart.
* **Intervals:** global conformal coverage 78.6%, per-bucket conformal 80.1% (target 80%). Fast sellers stay under-covered (75.9%),
  see `results/calibration_by_segment.csv`.
* **Business cost** (stock-out 3.0/unit, overstock 1.0/unit): ordering at the newsvendor quantile P75 costs 19,194 vs 21,748 for the
  mean forecast and 23,137 for the median; P90 costs 20,509 (over-stocks).
* **Cold start:** items with <90 days of history have RMSSE 1.00 vs 0.72 for established items.
* Findings with a proposed testable fix each: `results/findings.md` (auto-generated from the tables).

## Use the real M5 data

1. Accept the competition rules at Kaggle, then `kaggle competitions download -c m5-forecasting-accuracy`.
2. Put `calendar.csv`, `sales_train_evaluation.csv`, `sell_prices.csv` in `data/raw/`.
3. In `configs/config.yaml` set `data.source: m5`. **Scale-down rule:** with < 16 GB RAM set `data.states: [CA]` or
   `data.stores: [CA_1, CA_2, CA_3]` (and/or `max_items_per_store`) and keep it fixed.
4. `python scripts/run_pipeline.py all`. Then re-read `results/findings.md`, `docs/MODEL_CARD.md`, and re-do the EDA commentary.

For M5 consider more Optuna trials (`--trials 50`), and note memory: the full 47M-row long table needs the scale-down.

## Scope: what is and is not implemented

Implemented (**Must-have + Should-have tiers**): data pipeline, validation, baselines, leak-free features + registry + leakage test,
rolling-origin CV, global LightGBM, Optuna tuning, ablation, error analysis, SHAP, cold start + fairness checks, quantile intervals,
calibration by segment, conformal adjustment, business-cost simulation, leakage-safe inference, FastAPI, Streamlit, Docker,
pytest + CI, monitoring + drift alert, model card, experiment log, aggregate-level (bottom-up) error check.

**Not implemented (Stretch tier):** per-store / per-department models, ensemble, direct-vs-recursive comparison,
hierarchy *reconciliation* (only the bottom-up error report in `error_by_hierarchy_level.csv`), second dataset, automated alerting/retraining.
Also not done: the 3-minute demo video (screenshots are in `results/figures/`).

## Known limitations / honest caveats

* Synthetic data: absolute numbers say nothing about M5 performance. The Poisson noise floor limits any model's accuracy.
* Optuna tuning uses the first two CV folds, so the third fold is the cleanest estimate; CV scores of the tuned model are still slightly optimistic.
* Early stopping uses the 28 days before each cut (never the validation window).
* The drift rule (mean + 2 sd of a reference fold) is noisy with few reference weeks; it fires on some normal weeks in the demo
  (`results/monitoring_log.csv`) and on the injected shift (`monitoring_log_drift_demo.csv`). Tune `monitoring.sigma` on real history.
* The API serves from `origin` (default: end of the training window). Forecast window dates must exist in the data (calendar + prices known).
* Zero-sales days can be stock-outs rather than zero demand; the heuristic is documented in `docs/DATA_DECISIONS.md`.

Reference: M5 competition results papers, *International Journal of Forecasting*, 2022.
