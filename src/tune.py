"""Optuna tuning on a subset of CV folds; writes configs/best_params.yaml (merged by load_config)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import optuna
import yaml

from .config import load_config
from .cv import make_folds, split_masks
from .data import load_long
from .features import feature_names
from .metrics import score, series_stats
from .modeling import fit_point, inner_split, lgb_params, load_features


def tune(cfg: dict | None = None, n_trials: int | None = None) -> dict:
    cfg = cfg or load_config(use_tuned=False)
    df, long = load_features(cfg), load_long(cfg)
    feats = feature_names(cfg)
    folds, _ = make_folds(df["date"], cfg)
    folds = folds[: cfg["model"]["tuning"]["n_folds_used"]]   # earliest folds only: keeps later folds cleaner
    prepared = []
    for f in folds:
        tr, es = inner_split(df, f["cut"], cfg["horizon"], cfg)
        _, vm = split_masks(df, f)
        val = df[vm & df["is_active"].to_numpy()].copy()
        val["id"] = val["id"].astype(str)
        prepared.append((tr, es, val, series_stats(long, f["cut"])))

    def objective(trial):
        p = lgb_params(cfg, num_leaves=trial.suggest_int("num_leaves", 15, 127),
                       learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                       feature_fraction=trial.suggest_float("feature_fraction", 0.5, 1.0),
                       bagging_fraction=trial.suggest_float("bagging_fraction", 0.5, 1.0),
                       min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 10, 200),
                       lambda_l1=trial.suggest_float("lambda_l1", 1e-3, 10, log=True),
                       lambda_l2=trial.suggest_float("lambda_l2", 1e-3, 10, log=True),
                       tweedie_variance_power=trial.suggest_float("tweedie_variance_power", 1.1, 1.3))
        scores = []
        for tr, es, val, stats in prepared:
            m = fit_point(df[tr], df.loc[tr, "sales"], df[es], df.loc[es, "sales"], cfg, feats, params=p)
            val["p"] = np.clip(m.predict(val[feats], num_iteration=m.best_iteration), 0, None)
            scores.append(score(val, "p", stats)["wrmsse"])
        return float(np.mean(scores))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=cfg["seed"]))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials or cfg["model"]["tuning"]["n_trials"])
    best = {k: (float(v) if isinstance(v, float) else int(v)) for k, v in study.best_params.items()}
    Path(cfg["_root"], "configs", "best_params.yaml").write_text(yaml.safe_dump(best))
    print(f"[tune] best wrmsse={study.best_value:.4f} params={best}")
    return best
