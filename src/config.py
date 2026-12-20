"""Config loading. Merges configs/best_params.yaml (written by tuning) into model params."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"


def load_config(path: str | os.PathLike | None = None, use_tuned: bool = True) -> dict:
    path = Path(path or os.environ.get("CONFIG_PATH", DEFAULT_CONFIG))
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = str(path.resolve().parents[1]) if path.parent.name == "configs" else str(ROOT)
    best = Path(cfg["_root"]) / "configs" / "best_params.yaml"
    if use_tuned and best.exists():
        with open(best) as f:
            cfg["model"]["params"].update(yaml.safe_load(f) or {})
    return cfg


def resolve(cfg: dict, key: str) -> Path:
    """Absolute path for one of cfg['paths'] entries (created if missing)."""
    p = Path(cfg["paths"][key])
    if not p.is_absolute():
        p = Path(cfg["_root"]) / p
    p.mkdir(parents=True, exist_ok=True)
    return p


def config_hash(cfg: dict) -> str:
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    return hashlib.md5(json.dumps(clean, sort_keys=True, default=str).encode()).hexdigest()[:10]


def clone(cfg: dict) -> dict:
    return copy.deepcopy(cfg)
