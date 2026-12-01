"""Arquivos de rede vindos de fora: corrompidos ou com metadados malformados."""
import io
import zipfile

import numpy as np
import pytest

from backend.dqn import DQNAgent
from backend.trainer import Trainer, plant_mismatch

PLANT = {"cart_mass": 1.0, "pole_mass": 0.1, "pole_length": 1.0, "force_mag": 10.0, "gravity": 9.8}


def _arrays(agent=None):
    data = (agent or DQNAgent(seed=0)).to_bytes()
    npz = np.load(io.BytesIO(data))
    return {k: npz[k] for k in npz.files}


def _npz(**arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def _corrupt_member(data: bytes, member: str) -> bytes:
    """Troca um byte dentro dos dados de um membro do zip (diretório intacto, CRC errado)."""
    zf = zipfile.ZipFile(io.BytesIO(data))
    info = zf.getinfo(member + ".npy")
    raw = bytearray(data)
    header = 30 + len(info.filename.encode()) + len(info.extra)
    pos = info.header_offset + header + info.compress_size - 5
    raw[pos] ^= 0xFF
    return bytes(raw)


def test_crc_corrupt_member_is_value_error():
    data = _corrupt_member(DQNAgent(seed=0).to_bytes(), "online_W2")
    with pytest.raises(ValueError, match="arquivo de rede inválido"):
        DQNAgent.from_bytes(data)


def test_non_scalar_header_is_value_error():
    arrays = dict(_arrays(), format_version=np.array([1, 1]))
    with pytest.raises(ValueError, match="arquivo de rede inválido"):
        DQNAgent.from_bytes(_npz(**arrays))


def test_corrupt_saved_file_does_not_stop_trainer(tmp_path):
    (tmp_path / "rede_dqn.npz").write_bytes(_corrupt_member(DQNAgent(seed=0).to_bytes(), "online_W2"))
    t = Trainer(tmp_path)
    assert not t.agent.trained


def _agent_with_meta(meta):
    agent = DQNAgent(seed=0)
    agent.episodes = 10
    agent.meta = meta
    return DQNAgent.from_bytes(agent.to_bytes())


def test_malformed_plant_is_dropped():
    loaded = _agent_with_meta({"plant": {"cart_mass": "x", "force_mag": None}, "disturb": True})
    assert "plant" not in loaded.meta
    assert loaded.meta["disturb"] is True


def test_plant_with_non_finite_value_is_dropped():
    plant = dict(PLANT, gravity=float("nan"))
    assert "plant" not in _agent_with_meta({"plant": plant}).meta


def test_valid_meta_survives():
    meta = {"plant": dict(PLANT), "disturb": True, "randomize": False, "date": "2026-12-01T15:55:20"}
    assert _agent_with_meta(meta).meta == meta


def test_html_in_date_is_dropped():
    loaded = _agent_with_meta({"date": "<img src=x onerror=alert(1)>", "disturb": "sim"})
    assert "date" not in loaded.meta and "disturb" not in loaded.meta


def test_plant_mismatch_tolerates_junk():
    assert plant_mismatch(PLANT, {"plant": {"cart_mass": "x"}}) is False
    assert plant_mismatch(PLANT, {"plant": "lixo"}) is False
