"""Correções pequenas pedidas depois da revisão final."""
import importlib

import pytest

from backend.trainer import Trainer

PLANT = {"cart_mass": 1.0, "pole_mass": 0.1, "pole_length": 1.0, "force_mag": 10.0, "gravity": 9.8}


def test_training_error_is_reported(tmp_path, monkeypatch):
    import backend.trainer as trainer_module

    def broken(*args, **kwargs):
        raise RuntimeError("falha de teste")

    t = Trainer(tmp_path)
    monkeypatch.setattr(trainer_module, "VecCartPole", broken)
    t.start(10, PLANT, 2.2)
    t.wait(10)
    assert "falha de teste" in t.status()["last_error"]
    monkeypatch.undo()
    t.start(10, PLANT, 2.2)
    t.wait(30)
    assert t.status()["last_error"] is None


def test_upload_rejects_large_content_length_before_reading(tmp_path, monkeypatch):
    monkeypatch.setenv("CARTPOLE_LAB_DATA_DIR", str(tmp_path))
    import backend.app as app_module
    app_module = importlib.reload(app_module)
    from fastapi.testclient import TestClient
    client = TestClient(app_module.app)
    r = client.post("/nn/upload", content=b"x" * 10, headers={"Content-Length": str(50 * 1024 * 1024)})
    assert r.status_code == 413
