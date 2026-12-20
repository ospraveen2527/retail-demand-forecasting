"""Run the pipeline stage by stage:  python scripts/run_pipeline.py all   (or one stage name)."""
import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402

STAGES = ["data", "features", "tune", "cv", "ablation", "uncertainty", "analysis", "bundle", "final", "monitor", "report"]


def run(stage: str, cfg: dict, args) -> None:
    mod = importlib.import_module
    if stage == "data":
        mod("src.data").run(cfg)
    elif stage == "features":
        mod("src.features").run(cfg)
    elif stage == "tune":
        mod("src.tune").tune(load_config(args.config, use_tuned=False), args.trials)
    elif stage == "cv":
        mod("src.modeling").cv_main(cfg)
    elif stage == "ablation":
        mod("src.ablation").run_ablation(cfg)
    elif stage == "uncertainty":
        mod("src.quantile").run_uncertainty(cfg)
    elif stage == "analysis":
        mod("src.analysis").run_analysis(cfg)
    elif stage == "bundle":
        mod("src.modeling").train_bundle(cfg)
    elif stage == "final":
        mod("src.modeling").final_test(cfg, force=args.force_final)
    elif stage == "monitor":
        monitoring = mod("src.monitoring")
        monitoring.run_monitoring(cfg)
        monitoring.run_monitoring(cfg, inject_drift=True)
    elif stage == "report":
        mod("src.reporting").write_results(cfg)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=STAGES + ["all", "serve"], help="'serve' = data+features+bundle (fast, for Docker)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--trials", type=int, default=None)
    ap.add_argument("--skip-tune", action="store_true")
    ap.add_argument("--force-final", action="store_true", help="re-run the final test (breaks the 'evaluate once' rule)")
    a = ap.parse_args()
    stages = {"all": [s for s in STAGES if not (a.skip_tune and s == "tune")], "serve": ["data", "features", "bundle"]}.get(a.stage, [a.stage])
    for s in stages:
        print(f"\n===== stage: {s} =====")
        cfg = load_config(a.config, use_tuned=(s != "tune"))
        run(s, cfg, a)
