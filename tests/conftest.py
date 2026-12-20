import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import data, features, modeling  # noqa: E402
from src.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def env(tmp_path_factory):
    """Tiny end-to-end environment on synthetic data: data -> features -> serving bundle."""
    root = tmp_path_factory.mktemp("proj")
    cfg = load_config(use_tuned=False)
    cfg["_root"] = str(root)
    cfg["data"]["synthetic"].update({"n_items": 8, "n_days": 430, "stores": ["CA_1", "CA_2"]})
    cfg["cv"]["n_folds"] = 2
    cfg["model"]["n_estimators"] = 40
    cfg["model"]["params"]["num_leaves"] = 15
    cfg["uncertainty"]["n_estimators"] = 20
    df = data.run(cfg)
    feats = features.run(cfg)
    bundle = modeling.train_bundle(cfg, df=feats)
    return {"cfg": cfg, "long": df, "feats": feats, "bundle": bundle}
