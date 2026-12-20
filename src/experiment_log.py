"""[NEW] Append-only experiment log (CSV): one row per run with config hash, features, scores, data version."""
from __future__ import annotations

import csv
import datetime as dt
from pathlib import Path

from .config import config_hash, resolve
from .utils import git_commit


def log_run(cfg: dict, name: str, n_features: int, metrics: dict, data_version: str = "", notes: str = "") -> None:
    path = Path(resolve(cfg, "results")) / "experiment_log.csv"
    row = {"timestamp": dt.datetime.now().isoformat(timespec="seconds"), "run": name,
           "config_hash": config_hash(cfg), "git_commit": git_commit(), "seed": cfg["seed"],
           "data_version": data_version, "n_features": n_features, "notes": notes}
    row.update({k: round(float(v), 5) if isinstance(v, (int, float)) else v for k, v in metrics.items()})
    exists = path.exists()
    if exists:  # keep header consistent even if the metric keys differ between runs
        with open(path) as f:
            header = next(csv.reader(f))
        for k in row:
            if k not in header:
                header.append(k)
    else:
        header = list(row)
    rows = []
    if exists:
        with open(path) as f:
            rows = list(csv.DictReader(f))
    rows.append(row)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)
