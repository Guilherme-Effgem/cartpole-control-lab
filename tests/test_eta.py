"""Tempo estimado do treino e quanto falta."""
import time

from backend.trainer import Trainer

PLANT = {"cart_mass": 1.0, "pole_mass": 0.1, "pole_length": 1.0, "force_mag": 10.0, "gravity": 9.8}


def test_estimate_before_training_is_positive_and_scales(tmp_path):
    t = Trainer(tmp_path)
    small, big = t.estimate_seconds(100, "max"), t.estimate_seconds(1000, "max")
    assert 0 < small < big
    assert big == pytest_approx(small * 10)
    assert t.estimate_seconds(500, 1) > t.estimate_seconds(500, "max")  # tempo real é mais lento


def pytest_approx(value):
    import pytest
    return pytest.approx(value, rel=1e-6)


def test_status_reports_elapsed_and_remaining(tmp_path):
    t = Trainer(tmp_path)
    t.start(5000, PLANT, 2.2)
    try:
        time.sleep(1.5)
        st = t.status()
        assert st["elapsed"] >= 1.0
        assert st["remaining"] is not None and st["remaining"] > 0
        time.sleep(1.0)
        assert t.status()["elapsed"] > st["elapsed"]
    finally:
        t.cancel()
        t.wait(10)
    assert t.status()["remaining"] is None


def test_estimate_learns_from_last_training(tmp_path):
    t = Trainer(tmp_path)
    before = t.estimate_seconds(500, "max")
    t.start(64, PLANT, 2.2)
    t.wait(60)
    after = t.estimate_seconds(500, "max")
    assert after > 0 and after != before


def test_status_exposes_rates_for_the_screen(tmp_path):
    rates = Trainer(tmp_path).status()["rates"]
    assert set(rates) == {"max", "4", "1"} and all(v > 0 for v in rates.values())
