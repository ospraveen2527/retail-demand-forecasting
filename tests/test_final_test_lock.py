import pytest

from src import modeling


def test_final_test_can_only_run_once(env):
    cfg = env["cfg"]
    r = modeling.final_test(cfg)
    assert "headline" in r
    with pytest.raises(RuntimeError):
        modeling.final_test(cfg)
