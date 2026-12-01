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
