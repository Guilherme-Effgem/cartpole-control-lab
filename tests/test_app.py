import importlib
import warnings

import pytest

warnings.filterwarnings("ignore", category=DeprecationWarning)
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setenv("CARTPOLE_LAB_DATA_DIR", str(tmp_path))
    import backend.app as app_module
    app_module = importlib.reload(app_module)
    client = TestClient(app_module.app)
    yield app_module, client
    app_module.TRAINER.cancel()
    app_module.TRAINER.wait(10)


def recv_until(ws, pred, limit=4000):
    for _ in range(limit):
        msg = ws.receive_json()
        if pred(msg):
            return msg
    raise AssertionError("condição não atingida")


def train_and_wait(ws, episodes=32):
    ws.send_json({"command": "train", "episodes": episodes})
    recv_until(ws, lambda m: m["training"]["running"])
    return recv_until(ws, lambda m: not m["training"]["running"])


def test_nn_controller_untrained_applies_no_force(lab):
    _, client = lab
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"command": "controller", "panel": "a", "type": "nn"})
        ws.send_json({"command": "start"})
        msg = recv_until(ws, lambda m: m["panels"]["a"]["time"] > 0.08)
        assert msg["panels"]["a"]["controller"] == "nn"
        assert msg["panels"]["a"]["control_force"] == 0
        assert msg["nn"]["trained"] is False


def test_train_pauses_panels_and_reports(lab):
    _, client = lab
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"command": "start"})
        recv_until(ws, lambda m: m["running"])
        msg = train_and_wait(ws, 32)
        assert msg["running"] is False
        assert msg["nn"]["episodes"] == 32 and msg["nn"]["trained"]


def test_start_ignored_while_training(lab):
    _, client = lab
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"command": "train", "episodes": 20000})
        recv_until(ws, lambda m: m["training"]["running"])
        ws.send_json({"command": "start"})
        msgs = [ws.receive_json() for _ in range(10)]
        assert all(not m["running"] for m in msgs)
        assert msgs[-1]["panels"]["a"]["time"] == 0
        ws.send_json({"command": "train_cancel"})


def test_new_connection_sees_training(lab):
    _, client = lab
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"command": "train", "episodes": 20000})
        recv_until(ws, lambda m: m["training"]["running"])
    with client.websocket_connect("/ws") as ws2:
        msg = ws2.receive_json()
        assert msg["training"]["running"] and msg["training"]["total"] == 20000
        ws2.send_json({"command": "train_cancel"})


@pytest.mark.parametrize("value, expected", [(0, 1), (-5, 1), ("abc", 500), (1e9, 20000)])
def test_episodes_clamped(lab, value, expected):
    app_module, client = lab
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"command": "train", "episodes": value})
        msg = recv_until(ws, lambda m: m["training"]["total"] == expected)
        ws.send_json({"command": "train_cancel"})
    app_module.TRAINER.wait(10)


def test_download_upload_roundtrip(lab):
    _, client = lab
    with client.websocket_connect("/ws") as ws:
        train_and_wait(ws, 32)
        data = client.get("/nn/download")
        assert data.status_code == 200
        assert 'rede_32.npz' in data.headers["content-disposition"]
        ws.send_json({"command": "nn_reset"})
        recv_until(ws, lambda m: not m["nn"]["trained"])
        up = client.post("/nn/upload", content=data.content)
        assert up.status_code == 200 and up.json() == {"episodes": 32}
        recv_until(ws, lambda m: m["nn"]["episodes"] == 32)


def test_upload_garbage_400(lab):
    _, client = lab
    with client.websocket_connect("/ws") as ws:
        train_and_wait(ws, 32)
    r = client.post("/nn/upload", content=b"lixo")
    assert r.status_code == 400 and "inválido" in r.json()["detail"]
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_json()["nn"]["episodes"] == 32


def test_download_untrained_404(lab):
    _, client = lab
    assert client.get("/nn/download").status_code == 404


def test_plant_mismatch_flag(lab):
    _, client = lab
    with client.websocket_connect("/ws") as ws:
        train_and_wait(ws, 32)
        ws.send_json({"command": "physical_config", "values": {"force_mag": 15}})
        recv_until(ws, lambda m: m["nn"]["plant_mismatch"])
        ws.send_json({"command": "physical_config", "values": {"force_mag": 10}})
        recv_until(ws, lambda m: not m["nn"]["plant_mismatch"])
