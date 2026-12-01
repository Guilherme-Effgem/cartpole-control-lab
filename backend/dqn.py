"""DQN em numpy puro: rede MLP, Adam, memória de replay e agente.

Não sabe nada de CartPole: recebe estados de 4 números e devolve ações 0/1.
"""
from __future__ import annotations

import numpy as np

STATE_SCALE = np.array([2.4, 3.0, 0.21, 3.5])


def normalize(states: np.ndarray) -> np.ndarray:
    return np.asarray(states, dtype=float) / STATE_SCALE


class QNetwork:
    """MLP com ReLU nas camadas ocultas e saída linear (um valor Q por ação)."""

    def __init__(self, rng: np.random.Generator, sizes: tuple[int, ...] = (4, 64, 64, 2)):
        self.sizes = tuple(sizes)
        self.params: list[np.ndarray] = []
        for n_in, n_out in zip(self.sizes[:-1], self.sizes[1:]):
            self.params.append(rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out)))
            self.params.append(np.zeros(n_out))

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = np.atleast_2d(np.asarray(x, dtype=float))
        n_layers = len(self.params) // 2
        for i in range(n_layers):
            h = h @ self.params[2 * i] + self.params[2 * i + 1]
            if i < n_layers - 1:
                h = np.maximum(h, 0.0)
        return h

    def forward_backward(self, x: np.ndarray, actions: np.ndarray,
                         targets: np.ndarray) -> tuple[float, list[np.ndarray]]:
        """Perda Huber (δ=1) só na ação tomada, média do lote; devolve (perda, gradientes)."""
        h = np.atleast_2d(np.asarray(x, dtype=float))
        n_layers = len(self.params) // 2
        inputs, pre = [], []
        for i in range(n_layers):
            inputs.append(h)
            z = h @ self.params[2 * i] + self.params[2 * i + 1]
            pre.append(z)
            h = np.maximum(z, 0.0) if i < n_layers - 1 else z
        n = h.shape[0]
        idx = np.arange(n)
        actions = np.asarray(actions, dtype=int)
        err = h[idx, actions] - np.asarray(targets, dtype=float)
        abs_err = np.abs(err)
        loss = float(np.mean(np.where(abs_err <= 1.0, 0.5 * err**2, abs_err - 0.5)))
        dout = np.zeros_like(h)
        dout[idx, actions] = np.clip(err, -1.0, 1.0) / n
        grads: list[np.ndarray] = [None] * len(self.params)  # type: ignore[list-item]
        d = dout
        for i in reversed(range(n_layers)):
            if i < n_layers - 1:
                d = d * (pre[i] > 0)
            grads[2 * i] = inputs[i].T @ d
            grads[2 * i + 1] = d.sum(axis=0)
            d = d @ self.params[2 * i].T
        return loss, grads

    def copy_from(self, other: "QNetwork"):
        for mine, theirs in zip(self.params, other.params):
            mine[...] = theirs

    def clone(self) -> "QNetwork":
        twin = QNetwork.__new__(QNetwork)
        twin.sizes = self.sizes
        twin.params = [p.copy() for p in self.params]
        return twin


class Adam:
    def __init__(self, params: list[np.ndarray], lr: float = 1e-3, b1: float = 0.9,
                 b2: float = 0.999, eps: float = 1e-8):
        self.params = params
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads: list[np.ndarray]):
        self.t += 1
        c1 = 1 - self.b1**self.t
        c2 = 1 - self.b2**self.t
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            p -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)


class ReplayBuffer:
    """Memória circular de transições (s, a, r, s2, done)."""

    def __init__(self, capacity: int, rng: np.random.Generator):
        self.capacity = int(capacity)
        self.rng = rng
        self.s = np.zeros((self.capacity, 4))
        self.a = np.zeros(self.capacity, dtype=int)
        self.r = np.zeros(self.capacity)
        self.s2 = np.zeros((self.capacity, 4))
        self.done = np.zeros(self.capacity)
        self.pos = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def add_batch(self, s, a, r, s2, done):
        s = np.atleast_2d(s)
        for i in range(s.shape[0]):
            j = self.pos
            self.s[j] = s[i]
            self.a[j] = int(np.asarray(a)[i])
            self.r[j] = float(np.asarray(r)[i])
            self.s2[j] = np.atleast_2d(s2)[i]
            self.done[j] = float(np.asarray(done)[i])
            self.pos = (self.pos + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample(self, batch: int):
        idx = self.rng.integers(0, self.size, size=batch)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.done[idx]
