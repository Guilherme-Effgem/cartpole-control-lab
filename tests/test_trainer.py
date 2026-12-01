import numpy as np

from backend.physics import PLANT_KEYS
from backend.trainer import MAX_STEPS, VecCartPole

PLANT = {"cart_mass": 1.0, "pole_mass": 0.1, "pole_length": 1.0, "force_mag": 10.0, "gravity": 9.8}
TRACK_HALF = 2.2


def vec(n=1, plant=PLANT, disturb=False, randomize=False, seed=0):
    return VecCartPole(n, dict(plant), TRACK_HALF, disturb, randomize, np.random.default_rng(seed))


def test_tilted_pole_does_not_end_the_episode():
    # Igual à bancada: passar de 12° não encerra; só a queda (90°) encerra.
    v = vec()
    v.set_state(0, [0.0, 0.0, 0.5, 0.0])  # ~29°, como o PID depois de um empurrão
    _, _, terminated, finished, _ = v.step(np.array([1]))
    assert not terminated[0] and not finished[0]


def test_terminates_when_pole_falls():
    v = vec()
    v.set_state(0, [0.0, 0.0, 1.55, 3.0])
    for _ in range(3):
        _, _, terminated, finished, _ = v.step(np.array([1]))
        if terminated[0]:
            break
    assert terminated[0] and finished[0] and v.fallen_flash[0]


def test_reward_is_higher_when_upright():
    v = vec(n=2)
    v.set_state(0, [0.0, 0.0, 0.0, 0.0])
    v.set_state(1, [0.0, 0.0, 1.0, 0.0])
    ns, rewards, _, _, _ = v.step(np.array([1, 1]))
    center = 1.0 - np.minimum(1.0, np.abs(ns[:, 0]) / TRACK_HALF)
    np.testing.assert_allclose(rewards, np.clip(np.cos(ns[:, 2]), 0.0, 1.0) * center)
    assert rewards[0] > 0.99 and rewards[1] < 0.6


def test_reward_is_lower_away_from_center():
    # 0 m é o setpoint: em pé a meia pista vale metade; sem isso a rede parava em ±1 m.
    v = vec(n=3, plant=dict(PLANT, gravity=1e-9, force_mag=1e-9))
    v.set_state(0, [0.0, 0.0, 0.0, 0.0])
    v.set_state(1, [-TRACK_HALF / 2, 0.0, 0.0, 0.0])
    v.set_state(2, [TRACK_HALF * 0.9, 0.0, 0.0, 0.0])
    _, rewards, _, _, _ = v.step(np.array([1, 1, 1]))
    np.testing.assert_allclose(rewards, [1.0, 0.5, 0.1], atol=1e-6)


def test_track_end_terminates():
    v = vec()
    v.set_state(0, [TRACK_HALF - 0.001, 1.0, 0.0, 0.0])
    _, _, terminated, _, _ = v.step(np.array([1]))
    assert terminated[0]


def test_truncates_at_500():
    v = vec(plant=dict(PLANT, gravity=1e-9, force_mag=1e-9))
    v.set_state(0, [0.0, 0.0, 0.0, 0.0])
    for step in range(1, MAX_STEPS + 1):
        _, rewards, terminated, finished, lengths = v.step(np.array([step % 2]))
        assert 0.97 <= rewards[0] <= 1.0  # em pé, a menos de 0,05 m do centro
        if finished[0]:
            break
    assert step == 500 and finished[0] and not terminated[0] and lengths[0] == 500


def test_disturbance_changes_trajectory():
    actions = np.random.default_rng(7).integers(0, 2, size=(200, 16))
    runs = []
    for disturb in (False, True):
        v = vec(n=16, disturb=disturb, seed=3)
        for a in actions:
            v.step(a)
        runs.append(v.states.copy())
    assert not np.allclose(runs[0], runs[1])


def test_randomize_within_20_percent():
    v = vec(randomize=True)
    seen = []
    for _ in range(50):
        v.reset_env(0)
        plant = v.plants[0]
        for k in PLANT_KEYS[:4]:
            assert 0.8 * PLANT[k] - 1e-12 <= plant[k] <= 1.2 * PLANT[k] + 1e-12
        assert plant["gravity"] == PLANT["gravity"]
        seen.append(plant["force_mag"])
    assert np.std(seen) > 0


def test_extreme_plant_no_nan():
    v = vec(n=16, plant={"cart_mass": 10.0, "pole_mass": 0.1, "pole_length": 3.0,
                         "force_mag": 1.0, "gravity": 9.8}, disturb=True)
    rng = np.random.default_rng(1)
    for _ in range(2000):
        v.step(rng.integers(0, 2, size=16))
    assert np.isfinite(v.states).all()


# --- Trainer ---------------------------------------------------------------
import time

import pytest

from backend.trainer import Trainer, evaluate, plant_mismatch


def test_short_training_counts_episodes(tmp_path):
    t = Trainer(tmp_path)
    assert t.start(32, PLANT, TRACK_HALF)
    assert t.wait(60)
    assert t.agent.episodes == 32
    assert t.status()["done"] == 32 and not t.running
    assert (tmp_path / "rede_dqn.npz").exists()


def test_training_accumulates(tmp_path):
    t = Trainer(tmp_path)
    t.start(32, PLANT, TRACK_HALF); t.wait(60)
    first = t.agent.transitions
    t.start(32, PLANT, TRACK_HALF); t.wait(60)
    assert t.agent.episodes == 64 and t.agent.transitions > first


def test_start_while_running_returns_false(tmp_path):
    t = Trainer(tmp_path)
    assert t.start(5000, PLANT, TRACK_HALF)
    try:
        assert not t.start(10, PLANT, TRACK_HALF)
    finally:
        t.cancel(); t.wait(10)


def test_cancel_keeps_progress(tmp_path):
    t = Trainer(tmp_path)
    t.start(5000, PLANT, TRACK_HALF)
    deadline = time.time() + 60
    while t.status()["done"] < 16 and time.time() < deadline:
        time.sleep(0.05)
    t.cancel()
    assert t.wait(5)
    assert t.agent.episodes >= 16
    assert (tmp_path / "rede_dqn.npz").exists()


def test_reset_network(tmp_path):
    t = Trainer(tmp_path)
    t.start(32, PLANT, TRACK_HALF); t.wait(60)
    t.reset_network()
    assert not t.agent.trained and t.agent.best is None


def test_reload_from_disk(tmp_path):
    t = Trainer(tmp_path)
    t.start(32, PLANT, TRACK_HALF); t.wait(60)
    again = Trainer(tmp_path)
    assert again.agent.episodes == 32
    states = np.random.default_rng(0).normal(scale=0.1, size=(10, 4))
    assert [again.agent.greedy_direction(s) for s in states] == [t.agent.greedy_direction(s) for s in states]


def test_load_bytes_rejects_during_training(tmp_path):
    t = Trainer(tmp_path)
    data = t.export_bytes()
    t.start(5000, PLANT, TRACK_HALF)
    try:
        with pytest.raises(RuntimeError):
            t.load_bytes(data)
    finally:
        t.cancel(); t.wait(10)


def test_load_bytes_invalid_keeps_agent(tmp_path):
    t = Trainer(tmp_path)
    t.start(32, PLANT, TRACK_HALF); t.wait(60)
    with pytest.raises(ValueError):
        t.load_bytes(b"lixo")
    assert t.agent.episodes == 32


def test_status_shape(tmp_path):
    t = Trainer(tmp_path)
    t.start(5000, PLANT, TRACK_HALF)
    try:
        time.sleep(0.3)
        st = t.status()
        assert st["running"] and st["total"] == 5000
        assert len(st["envs"]) == 16 and all(len(e) == 3 for e in st["envs"])
        for key in ("done", "speed", "curve", "episodes_total", "best_score", "trained", "meta"):
            assert key in st
    finally:
        t.cancel(); t.wait(10)


def test_plant_mismatch():
    meta = {"plant": dict(PLANT), "randomize": False}
    assert not plant_mismatch(dict(PLANT, track_length=4.8), meta)
    assert plant_mismatch(dict(PLANT, force_mag=10.2), meta)
    rmeta = dict(meta, randomize=True)
    assert not plant_mismatch(dict(PLANT, force_mag=11.5), rmeta)
    assert plant_mismatch(dict(PLANT, force_mag=12.5), rmeta)
    assert not plant_mismatch(dict(PLANT, force_mag=99), {})


@pytest.mark.slow
def test_learns_to_balance_and_recover(tmp_path):
    # Medido em 6 treinos de 1000 partidas: 12,4 a 22,9 s nos 30 s com empurrões de 20 N
    # (rede da 0.4.x: 7,2 s; PID: 24,8 s).
    t = Trainer(tmp_path)
    t0 = time.time()
    t.start(1000, PLANT, TRACK_HALF, disturb=True)
    assert t.wait(600)
    elapsed = time.time() - t0
    agent = t.agent
    agent.online.copy_from(agent.best)
    calm = evaluate(agent, PLANT, TRACK_HALF, episodes=20, seed=123)
    pushed = evaluate(agent, PLANT, TRACK_HALF, episodes=30, seed=11, disturb=True, steps=1500)
    print(f"\n1000 partidas: {elapsed:.1f} s; calmo {calm * 0.02:.1f} s de 10; "
          f"com empurrões {pushed * 0.02:.1f} s de 30")
    assert calm >= 450
    assert pushed * 0.02 >= 10.0
    assert elapsed <= 420  # ~4,5 min medido neste PC
    # 0 m é o setpoint: nos últimos 5 s de 30 calmos o carrinho fica perto do centro
    # (medido: 0,01 a 0,11 m; PID 0,06 m; sem o termo de posição: 0,28 a 1,15 m)
    calm_vec = VecCartPole(10, PLANT, TRACK_HALF, False, False, np.random.default_rng(11), 1500)
    xs = []
    for _ in range(1500):
        xs.append(np.abs(calm_vec.states[:, 0]))
        calm_vec.step(agent.act_batch(calm_vec.states, explore=False))
    print(f"|x| médio nos últimos 5 s calmos: {np.mean(xs[-250:]):.2f} m")
    assert np.mean(xs[-250:]) <= 0.25


def test_best_weights_judged_with_training_disturbance(tmp_path, monkeypatch):
    import backend.trainer as trainer_module
    calls = []
    real = trainer_module.evaluate_return

    def spy(agent, plant, track_half, episodes=5, seed=0, disturb=False, steps=None):
        calls.append((episodes, seed, disturb, steps))
        return real(agent, plant, track_half, episodes, seed, disturb, steps)

    # melhores pesos pela recompensa acumulada (em pé E no centro), não só pelo tempo em pé
    monkeypatch.setattr(trainer_module, "evaluate_return", spy)
    t = Trainer(tmp_path)
    t.start(60, PLANT, TRACK_HALF, disturb=True); t.wait(60)
    t.start(30, PLANT, TRACK_HALF, disturb=False); t.wait(60)
    assert calls, "avaliação não rodou"
    half = trainer_module.EVAL_EPISODES // 2
    # treino com perturbação: metade calma (10 s) + metade com empurrões em partidas de 30 s,
    # como a bancada; com 10 s quase toda versão empatava e a robusta não era escolhida
    assert calls[0] == (half, trainer_module.EVAL_SEED, False, None)
    assert calls[1] == (half, trainer_module.EVAL_SEED, True, trainer_module.EVAL_PUSHED_STEPS)
    assert trainer_module.EVAL_PUSHED_STEPS == 1500
    # treino sem perturbação: só partidas calmas
    assert calls[-1] == (trainer_module.EVAL_EPISODES, trainer_module.EVAL_SEED, False, None)
    assert len({c[1] for c in calls}) == 1  # mesma sequência de empurrões em toda avaliação


def test_evaluate_with_disturbance_differs():
    from backend.dqn import DQNAgent
    agent = DQNAgent(seed=1)
    calm = evaluate(agent, PLANT, TRACK_HALF, episodes=16, seed=0, disturb=False)
    pushed = evaluate(agent, PLANT, TRACK_HALF, episodes=16, seed=0, disturb=True)
    assert calm != pushed or calm < 20


def test_old_best_is_rejudged_under_new_conditions(tmp_path):
    # A nota do melhor antigo foi medida em outra planta/condição: não pode valer para o treino novo.
    t = Trainer(tmp_path)
    t.start(32, PLANT, TRACK_HALF, disturb=False); t.wait(60)
    t.agent.best_score = 1e9  # nota antiga impossível de bater
    old_best = t.agent.best
    t.start(25, dict(PLANT, cart_mass=2.0), TRACK_HALF, disturb=False); t.wait(60)
    assert t.agent.best_score <= 500
    assert t.agent.best is not old_best


def test_evaluate_horizon_can_be_longer_than_training_episode():
    from backend.dqn import DQNAgent
    agent = DQNAgent(seed=0)
    agent.online.params[-1][:] = [0.0, 0.0]
    long = evaluate(agent, dict(PLANT, gravity=1e-9, force_mag=1e-9), TRACK_HALF,
                    episodes=2, seed=0, steps=1500)
    assert long == 1500  # sem gravidade nem força, nada cai: vai até o fim do horizonte


def test_evaluate_return_prefers_centered_cart():
    from backend.trainer import evaluate_return
    from backend.dqn import DQNAgent
    agent = DQNAgent(seed=0)
    calm_plant = dict(PLANT, gravity=1e-9, force_mag=1e-9)  # nada se move
    # sem gravidade e sem força, o estado inicial (±0,05) se mantém: recompensa ~1 por passo
    r = evaluate_return(agent, calm_plant, TRACK_HALF, episodes=2, seed=0, steps=100)
    assert 0.95 <= r <= 1.0
