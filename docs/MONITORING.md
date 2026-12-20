# Monitoring and retraining

* `src/monitoring.py` writes a weekly log (`results/monitoring_log.csv`): actual, forecast, WAPE per week, rolling WAPE,
  threshold and `drift_alert`. In production append one row per week from real forecast-vs-actual data
  (`weekly_error_log` + `add_drift_alert`). Here it is **backtested** on the held-out CV weeks because live data is unavailable.
* **Drift alert:** rolling (2-week) WAPE > mean + 2 sd of the reference fold's weekly WAPE (`monitoring.rolling_weeks`, `monitoring.sigma`).
  `results/monitoring_log_drift_demo.csv` injects a +60% shift in the last 2 weeks to show the alert firing.
* **Retraining trigger and cadence:** retrain **monthly**, **or immediately when the drift alert fires on 2 consecutive weeks**,
  or when a new batch of items (> 5% of series with < 90 days history) enters the catalogue. After retraining: rerun
  `scripts/run_pipeline.py cv bundle`, compare CV WRMSSE with the previous model, and only promote if it is not worse.
