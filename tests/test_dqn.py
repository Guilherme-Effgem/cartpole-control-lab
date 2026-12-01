import numpy as np
import pytest

from backend.dqn import Adam, QNetwork, ReplayBuffer


def rng(seed=0):
    return np.random.default_rng(seed)


def test_forward_shape():
    assert QNetwork(rng()).forward(np.zeros((7, 4))).shape == (7, 2)


def _loss(net, x, a, t):
    return net.forward_backward(x, a, t)[0]


def test_gradients_match_finite_differences():
    net = QNetwork(rng(1))
    r = rng(2)
    x = r.normal(size=(5, 4))
    a = r.integers(0, 2, size=5)
    t = r.normal(size=5)
    _, grads = net.forward_backward(x, a, t)
    h = 1e-5
    for idx, pos in ((0, (0, 0)), (5, (1,))):
        p = net.params[idx]
        orig = p[pos]
        p[pos] = orig + h
        up = _loss(net, x, a, t)
        p[pos] = orig - h
        down = _loss(net, x, a, t)
        p[pos] = orig
        numeric = (up - down) / (2 * h)
        assert grads[idx][pos] == pytest.approx(numeric, rel=1e-4, abs=1e-9)


def test_adam_fits_constant_target():
    net = QNetwork(rng(3))
    opt = Adam(net.params, lr=1e-2)
    x = rng(4).normal(size=(16, 4))
    a = np.ones(16, dtype=int)
    t = np.full(16, 2.0)
    for _ in range(300):
        _, grads = net.forward_backward(x, a, t)
        opt.step(grads)
    np.testing.assert_allclose(net.forward(x)[:, 1], 2.0, atol=0.05)


def test_replay_wraps_and_samples():
    buf = ReplayBuffer(10, rng(5))
    for i in range(25):
        s = np.full((1, 4), float(i))
        buf.add_batch(s, np.array([0]), np.array([1.0]), s, np.array([0.0]))
    assert len(buf) == 10
    s, a, r, s2, d = buf.sample(4)
    assert s.shape == (4, 4) and a.shape == (4,) and r.shape == (4,) and s2.shape == (4, 4) and d.shape == (4,)
    assert (s[:, 0] >= 15).all()


# --- Agente ----------------------------------------------------------------
import io

from backend.dqn import DQNAgent, normalize


def test_epsilon_decays_by_transitions():
    agent = DQNAgent(seed=0)
    assert agent.epsilon() == pytest.approx(1.0)
    agent.transitions = DQNAgent.EPS_DECAY // 2
    assert agent.epsilon() == pytest.approx(0.525)
    agent.transitions = DQNAgent.EPS_DECAY * 2
    assert agent.epsilon() == pytest.approx(0.05)


def test_learns_one_step_terminal_value():
    agent = DQNAgent(seed=0)
    s = np.array([[0.1, 0.0, 0.02, 0.0]])
    for _ in range(2000):
        agent.observe(s, np.array([1]), np.array([1.0]), s, np.array([1.0]))
    assert agent.online.forward(normalize(s))[0, 1] == pytest.approx(1.0, abs=0.1)


def test_greedy_uses_best():
    agent = DQNAgent(seed=0)
    agent.online.params[-1][:] = [-10.0, 10.0]
    agent.best = agent.online.clone()
    agent.best.params[-1][:] = [10.0, -10.0]
    assert agent.greedy_direction(np.zeros(4)) == -1
    agent.best = None
    assert agent.greedy_direction(np.zeros(4)) == 1


def test_bytes_roundtrip():
    agent = DQNAgent(seed=0)
    agent.episodes, agent.transitions, agent.best_score = 500, 12345, 480.0
    agent.best = agent.online.clone()
    agent.best.params[0] += 0.5
    agent.meta = {"plant": {"cart_mass": 1.0, "pole_mass": 0.1, "pole_length": 1.0,
                            "force_mag": 10.0, "gravity": 9.8}, "disturb": True}
    copy = DQNAgent.from_bytes(agent.to_bytes())
    x = np.random.default_rng(9).normal(size=(10, 4))
    np.testing.assert_array_equal(copy.online.forward(x), agent.online.forward(x))
    np.testing.assert_array_equal(copy.best.forward(x), agent.best.forward(x))
    np.testing.assert_array_equal(copy.target.forward(x), agent.online.forward(x))
    assert (copy.episodes, copy.transitions, copy.best_score) == (500, 12345, 480.0)
    assert copy.meta == agent.meta


def _npz(**arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def test_from_bytes_rejects_garbage():
    good = np.load(io.BytesIO(DQNAgent(seed=0).to_bytes()))
    arrays = {k: good[k] for k in good.files}
    missing = {k: v for k, v in arrays.items() if k != "online_W1"}
    wrong_shape = dict(arrays, online_W1=np.zeros((3, 64)))
    wrong_version = dict(arrays, format_version=np.array(99))
    for data in (b"abc", _npz(**missing), _npz(**wrong_shape), _npz(**wrong_version)):
        with pytest.raises(ValueError):
            DQNAgent.from_bytes(data)


def test_unreadable_file_message_is_plain():
    with pytest.raises(ValueError, match="não é um arquivo de rede do CartPole Control Lab"):
        DQNAgent.from_bytes(b"lixo")


def test_targets_stay_in_the_possible_range():
    # Recompensa entre 0 e 1 e desconto 0,99: nenhum valor Q verdadeiro passa de 100.
    # Sem limite no alvo, a rede diverge (medido: Q de 300 mil e de -200 milhões).
    agent = DQNAgent(seed=0)
    agent.target.params[-1][:] = [1e6, 1e6]
    s = np.random.default_rng(1).normal(scale=0.1, size=(1, 4))
    for _ in range(1500):
        agent.observe(s, np.array([1]), np.array([1.0]), s, np.array([0.0]))
        agent.target.params[-1][:] = [1e6, 1e6]  # alvo absurdo de propósito
    q = agent.online.forward(normalize(s))[0, 1]
    assert 0.0 <= q <= 101.0


def test_old_format_file_gets_clear_message():
    agent = DQNAgent(seed=0)
    buf = io.BytesIO()
    npz = np.load(io.BytesIO(agent.to_bytes()))
    arrays = {k: npz[k] for k in npz.files}
    arrays["format_version"] = np.array(1)
    np.savez(buf, **arrays)
    with pytest.raises(ValueError, match="versão anterior"):
        DQNAgent.from_bytes(buf.getvalue())


def test_angle_input_scale_covers_a_fall():
    from backend.dqn import STATE_SCALE
    assert STATE_SCALE[2] >= 1.0  # ângulo até 90° não satura a entrada
