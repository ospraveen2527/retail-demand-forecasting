

def test_dashboard_runs(env, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    cfg_path = tmp_path / "configs"
    cfg_path.mkdir()
    import yaml
    c = {k: v for k, v in env["cfg"].items() if not k.startswith("_")}
    (cfg_path / "config.yaml").write_text(yaml.safe_dump(c))
    # reuse the artefacts built by the env fixture
    import shutil
    from pathlib import Path
    root = Path(env["cfg"]["_root"])
    for d in ["data", "models"]:
        shutil.copytree(root / d, tmp_path / d, dirs_exist_ok=True)
    (tmp_path / "results").mkdir(exist_ok=True)
    monkeypatch.setenv("CONFIG_PATH", str(cfg_path / "config.yaml"))
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py"), default_timeout=60).run()
    assert not at.exception, at.exception
    assert len(at.selectbox) == 2
