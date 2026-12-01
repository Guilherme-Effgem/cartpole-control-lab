"""DQN em numpy puro: rede MLP, Adam, memória de replay e agente.

Não sabe nada de CartPole: recebe estados de 4 números e devolve ações 0/1.
"""
from __future__ import annotations

import numpy as np

# Escalas de x, ẋ, θ, θ̇. O ângulo vai até a queda (90° = 1,57 rad): escala 1,0 não satura.
STATE_SCALE = np.array([2.4, 3.0, 1.0, 6.0])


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


PARAM_NAMES = ("W1", "b1", "W2", "b2", "W3", "b3")
FORMAT_VERSION = 2  # 2: escala de entrada nova (0.5.0); redes da versão 1 não servem mais


class DQNAgent:
    """DQN com rede-alvo e alvo Double DQN. Ações: 0 = esquerda, 1 = direita."""

    GAMMA = 0.99
    LR = 1e-3
    BATCH = 64
    BUFFER = 50_000
    WARMUP = 500
    TARGET_SYNC = 250
    EPS_START = 1.0
    EPS_END = 0.05
    EPS_DECAY = 5_000
    UPDATES_PER_BATCH = 32
    SIZES = (4, 64, 64, 2)
    # Recompensa por passo entre 0 e 1: o valor verdadeiro fica entre 0 e 1/(1-γ) = 100.
    # Limitar o alvo a essa faixa impede a divergência (medido sem limite: Q de 300 mil).
    REWARD_MIN, REWARD_MAX = 0.0, 1.0

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.online = QNetwork(self.rng, self.SIZES)
        self.target = self.online.clone()
        self.best: QNetwork | None = None
        self.best_score = 0.0
        self.transitions = 0
        self.episodes = 0
        self.updates = 0
        self.meta: dict = {}
        self.optimizer = Adam(self.online.params, lr=self.LR)
        self.replay = ReplayBuffer(self.BUFFER, self.rng)

    @property
    def trained(self) -> bool:
        return self.episodes > 0

    def epsilon(self) -> float:
        frac = min(1.0, self.transitions / self.EPS_DECAY)
        return self.EPS_START + frac * (self.EPS_END - self.EPS_START)

    def act_batch(self, states: np.ndarray, explore: bool = True) -> np.ndarray:
        q = self.online.forward(normalize(states))
        actions = np.argmax(q, axis=1)
        if explore:
            random_mask = self.rng.random(len(actions)) < self.epsilon()
            actions = np.where(random_mask, self.rng.integers(0, 2, size=len(actions)), actions)
        return actions.astype(int)

    def observe(self, s, a, r, s2, done):
        s = np.atleast_2d(s)
        self.replay.add_batch(s, a, r, s2, done)
        self.transitions += s.shape[0]
        if len(self.replay) < self.WARMUP:
            return
        for _ in range(self.UPDATES_PER_BATCH):
            self._update()

    def _update(self):
        s, a, r, s2, done = self.replay.sample(self.BATCH)
        s2n = normalize(s2)
        next_actions = np.argmax(self.online.forward(s2n), axis=1)
        next_q = self.target.forward(s2n)[np.arange(len(a)), next_actions]
        targets = np.clip(r + self.GAMMA * (1.0 - done) * next_q,
                          self.REWARD_MIN / (1.0 - self.GAMMA), self.REWARD_MAX / (1.0 - self.GAMMA))
        _, grads = self.online.forward_backward(normalize(s), a, targets)
        self.optimizer.step(grads)
        self.updates += 1
        if self.updates % self.TARGET_SYNC == 0:
            self.target.copy_from(self.online)

    def greedy_direction(self, state: np.ndarray) -> int:
        net = self.best if self.best is not None else self.online
        q = net.forward(normalize(state))[0]
        return 1 if q[1] >= q[0] else -1

    # -- arquivo ----------------------------------------------------------------
    def to_bytes(self) -> bytes:
        import io
        import json
        arrays: dict[str, np.ndarray] = {
            "format_version": np.array(FORMAT_VERSION),
            "transitions": np.array(self.transitions),
            "episodes": np.array(self.episodes),
            "best_score": np.array(self.best_score),
            "meta": np.array(json.dumps(self.meta)),
        }
        for name, p in zip(PARAM_NAMES, self.online.params):
            arrays["online_" + name] = p
        if self.best is not None:
            for name, p in zip(PARAM_NAMES, self.best.params):
                arrays["best_" + name] = p
        buf = io.BytesIO()
        np.savez(buf, **arrays)
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> "DQNAgent":
        import io
        import json
        try:
            npz = np.load(io.BytesIO(data), allow_pickle=False)
            files = set(npz.files)
        except Exception:  # zip inválido, cabeçalho errado, objeto serializado etc.
            raise ValueError("arquivo de rede inválido: não é um arquivo de rede do CartPole Control Lab (.npz)") from None
        required = {"format_version", "transitions", "episodes", "best_score", "meta"}
        required |= {"online_" + n for n in PARAM_NAMES}
        missing = required - files
        if missing:
            raise ValueError(f"arquivo de rede inválido: faltam {sorted(missing)}")
        agent = cls()
        expected = [p.shape for p in agent.online.params]

        def read(prefix: str) -> list[np.ndarray]:
            params = [np.asarray(npz[prefix + n], dtype=float) for n in PARAM_NAMES]
            if [p.shape for p in params] != expected:
                raise ValueError("arquivo de rede inválido: tamanhos da rede não batem")
            if not all(np.isfinite(p).all() for p in params):
                raise ValueError("arquivo de rede inválido: valores não finitos")
            return params

        def scalar(name: str) -> float:
            value = np.asarray(npz[name])
            if value.shape != ():
                raise ValueError(f"arquivo de rede inválido: campo {name} malformado")
            return value.item()

        # O .npz é lido sob demanda: membro corrompido (CRC) só estoura aqui dentro.
        try:
            version = int(scalar("format_version"))
            if version == 1:
                raise ValueError("rede de uma versão anterior do programa (até 0.4.1): a entrada da rede "
                                 "mudou na 0.5.0. Treine de novo ou use as redes de exemplo da versão nova")
            if version != FORMAT_VERSION:
                raise ValueError("arquivo de rede inválido: versão de formato desconhecida")
            online = read("online_")
            best = read("best_") if all(("best_" + n) in files for n in PARAM_NAMES) else None
            meta = json.loads(str(scalar("meta")))
            transitions, episodes = int(scalar("transitions")), int(scalar("episodes"))
            best_score = float(scalar("best_score"))
        except ValueError:
            raise
        except Exception:
            raise ValueError("arquivo de rede inválido: dados corrompidos ou em formato inesperado") from None
        agent.online.copy_from(_net_from(online))
        agent.target.copy_from(agent.online)
        agent.best = _net_from(best) if best is not None else None
        agent.transitions, agent.episodes = max(0, transitions), max(0, episodes)
        agent.best_score = best_score if np.isfinite(best_score) else 0.0
        agent.meta = clean_meta(meta)
        return agent


def clean_meta(meta) -> dict:
    """Só passa o que a tela sabe mostrar: planta com números finitos, flags booleanas, data ISO."""
    from datetime import datetime

    from backend.physics import PLANT_KEYS

    if not isinstance(meta, dict):
        return {}
    clean: dict = {}
    plant = meta.get("plant")
    if isinstance(plant, dict) and all(
            isinstance(plant.get(k), (int, float)) and not isinstance(plant.get(k), bool)
            and np.isfinite(plant[k]) for k in PLANT_KEYS):
        clean["plant"] = {k: float(plant[k]) for k in PLANT_KEYS}
    for flag in ("disturb", "randomize"):
        if isinstance(meta.get(flag), bool):
            clean[flag] = meta[flag]
    date = meta.get("date")
    if isinstance(date, str):
        try:
            datetime.fromisoformat(date)
            clean["date"] = date
        except ValueError:
            pass
    return clean


def _net_from(params: list[np.ndarray]) -> QNetwork:
    net = QNetwork.__new__(QNetwork)
    net.sizes = DQNAgent.SIZES
    net.params = [p.copy() for p in params]
    return net
