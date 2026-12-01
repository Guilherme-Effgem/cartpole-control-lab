"""Treino da rede: simulações paralelas de CartPole e o treinador global."""
from __future__ import annotations

import math
import os
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

from backend.dqn import DQNAgent
from backend.physics import PLANT_KEYS, LabCartPole

N_ENVS = 16
# Igual à bancada: a partida só acaba na queda. Com fim em 12° (até a 0.4.1) a rede nunca via
# o pêndulo inclinado e não aprendia a se recuperar de empurrões (bancada: 7 s; PID: 25 s).
TRAIN_FAIL_ANGLE = math.pi / 2
MAX_STEPS = 500
DT = 0.02
DISTURB_FORCE = 20.0   # N
DISTURB_STEPS = 5      # 0,1 s
DISTURB_PROB = DT / 3.0  # em média um empurrão a cada 3 s
RANDOMIZE = 0.2


class VecCartPole:
    """n CartPoles independentes, passo a passo juntos, com reinício automático."""

    def __init__(self, n: int, plant: dict, track_half: float, disturb: bool,
                 randomize: bool, rng: np.random.Generator, max_steps: int | None = None):
        self.n = int(n)
        self.max_steps = int(max_steps) if max_steps else MAX_STEPS
        self.base_plant = {k: float(plant[k]) for k in PLANT_KEYS}
        self.track_half = float(track_half)
        self.disturb = bool(disturb)
        self.randomize = bool(randomize)
        self.rng = rng
        self.envs = [LabCartPole() for _ in range(self.n)]
        self.plants: list[dict] = [dict(self.base_plant) for _ in range(self.n)]
        self.steps = np.zeros(self.n, dtype=int)
        self.pulse_force = np.zeros(self.n)
        self.pulse_left = np.zeros(self.n, dtype=int)
        self.fallen_flash = np.zeros(self.n, dtype=bool)
        for i in range(self.n):
            self.reset_env(i)

    @property
    def states(self) -> np.ndarray:
        return np.array([env.state for env in self.envs], dtype=float)

    def set_state(self, i: int, state) -> None:
        self.envs[i].state = np.array(state, dtype=float)

    def reset_env(self, i: int) -> None:
        plant = dict(self.base_plant)
        if self.randomize:
            for k in PLANT_KEYS[:4]:
                plant[k] *= 1.0 + self.rng.uniform(-RANDOMIZE, RANDOMIZE)
        self.plants[i] = plant
        env = self.envs[i]
        env.apply_physics(plant)
        env.state = self.rng.uniform(-0.05, 0.05, size=4)
        self.steps[i] = 0
        self.pulse_left[i] = 0
        self.pulse_force[i] = 0.0

    def step(self, actions: np.ndarray):
        actions = np.asarray(actions, dtype=int)
        next_states = np.zeros((self.n, 4))
        terminated = np.zeros(self.n, dtype=bool)
        for i, env in enumerate(self.envs):
            if self.disturb and self.pulse_left[i] == 0 and self.rng.random() < DISTURB_PROB:
                self.pulse_force[i] = DISTURB_FORCE * (1 if self.rng.random() < 0.5 else -1)
                self.pulse_left[i] = DISTURB_STEPS
            extra = 0.0
            if self.pulse_left[i] > 0:
                extra = self.pulse_force[i]
                self.pulse_left[i] -= 1
            force = (1.0 if actions[i] == 1 else -1.0) * env.force_mag + extra
            state = env.step_force(force)
            next_states[i] = state
            terminated[i] = abs(state[2]) > TRAIN_FAIL_ANGLE or abs(state[0]) >= self.track_half
        self.steps += 1
        finished = terminated | (self.steps >= self.max_steps)
        lengths = self.steps.copy()
        # Mais pontos quanto mais em pé (cos θ) E quanto mais perto do centro (0 m é o setpoint).
        # Só com cos θ a rede equilibrava parada em ±1 m: ficar em pé longe do centro valia igual.
        # Termo linear: puxa para o centro com a mesma força a qualquer distância (o quadrático
        # quase não diferenciava 0,3 m de 0 m e o carrinho parava a ~0,3 m).
        upright = np.clip(np.cos(next_states[:, 2]), 0.0, 1.0)
        centered = 1.0 - np.minimum(1.0, np.abs(next_states[:, 0]) / self.track_half)
        rewards = upright * centered
        self.fallen_flash = terminated.copy()
        for i in np.flatnonzero(finished):
            self.reset_env(i)
        return next_states, rewards, terminated, finished, lengths


def evaluate(agent, plant: dict, track_half: float, episodes: int = 5, seed: int = 0,
             disturb: bool = False, steps: int | None = None) -> float:
    """Média de passos (máx. `steps`, padrão 500) com a rede online, sem exploração."""
    vec = VecCartPole(episodes, plant, track_half, disturb, False, np.random.default_rng(seed), steps)
    done = np.zeros(episodes, dtype=bool)
    lengths = np.zeros(episodes)
    while not done.all():
        actions = agent.act_batch(vec.states, explore=False)
        _, _, _, finished, steps = vec.step(actions)
        newly = finished & ~done
        lengths[newly] = steps[newly]
        done |= finished
    return float(lengths.mean())


def evaluate_return(agent, plant: dict, track_half: float, episodes: int = 5, seed: int = 0,
                    disturb: bool = False, steps: int | None = None) -> float:
    """Recompensa média por passo (0 a 1) no horizonte inteiro: junta tempo em pé, ângulo e
    distância do centro. Partida que cai antes do fim conta zero no tempo que faltou."""
    steps = int(steps) if steps else MAX_STEPS
    vec = VecCartPole(episodes, plant, track_half, disturb, False, np.random.default_rng(seed), steps)
    total = np.zeros(episodes)
    done = np.zeros(episodes, dtype=bool)
    while not done.all():
        _, rewards, _, finished, _ = vec.step(agent.act_batch(vec.states, explore=False))
        total += np.where(done, 0.0, rewards)
        done |= finished
    return float(total.mean()) / steps


# ---------------------------------------------------------------------------
# Treinador global
# ---------------------------------------------------------------------------

EVAL_EVERY = 25
EVAL_EPISODES = 16
EVAL_PUSHED_STEPS = 1500  # 30 s, igual ao ensaio com empurrões na bancada
EVAL_SEED = 0  # mesma sequência de empurrões em toda avaliação: comparação justa entre versões
MAX_EPISODES = 20_000
SPEEDS = {1: 50.0, 4: 200.0, "max": None}  # passos de lote por segundo
FILE_NAME = "rede_dqn.npz"
# Partidas por segundo para a estimativa antes do 1º treino (medido neste PC; depois usa o real).
DEFAULT_RATES = {"max": 15.0, 4: 15.0, 1: 6.0}
RATE_WINDOW = 10.0  # s: a estimativa de quanto falta usa o ritmo dos últimos 10 s


def default_data_dir() -> Path:
    override = os.environ.get("CARTPOLE_LAB_DATA_DIR")
    if override:
        return Path(override)
    if sys.platform == "win32" and os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / "CartPoleControlLab"
    return Path.home() / ".cartpole-control-lab"


def plant_mismatch(config: dict, meta: dict) -> bool:
    """Planta atual fora da planta do treino (1%; ±20% a mais se treinou variando a planta)."""
    plant = (meta or {}).get("plant") if isinstance(meta, dict) else None
    if not isinstance(plant, dict):
        return False
    band = RANDOMIZE if meta.get("randomize") is True else 0.0
    try:
        for k in PLANT_KEYS:
            if k not in plant or k not in config:
                continue
            ref = float(plant[k])
            tol = 0.01 + (band if k != "gravity" else 0.0)
            if abs(float(config[k]) - ref) > tol * abs(ref) + 1e-12:
                return True
    except (TypeError, ValueError):
        return False  # chamado a 50 Hz: metadado estranho não pode derrubar a tela
    return False


class Trainer:
    """Uma rede por processo; o treino roda numa thread e os painéis só leem."""

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.lock = threading.Lock()
        self.agent = DQNAgent(seed=int(time.time()) % 100_000)
        self.running = False
        self.speed: int | str = "max"
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._done = 0
        self._total = 0
        self._envs: list[list] = []
        self._curve: list[float] = []
        self._last_error: str | None = None
        self._rates: dict = dict(DEFAULT_RATES)
        self._t_start: float | None = None
        self._t_end: float | None = None
        self._samples: deque = deque()
        path = self.data_dir / FILE_NAME
        if path.exists():
            try:
                self.agent = DQNAgent.from_bytes(path.read_bytes())
            except Exception:  # arquivo salvo ilegível: começa do zero em vez de não abrir
                pass

    # -- comandos -------------------------------------------------------------
    def start(self, episodes: int, plant: dict, track_half: float,
              disturb: bool = True, randomize: bool = False) -> bool:
        with self.lock:
            if self.running:
                return False
            self.running = True
            self._cancel.clear()
            self._done = 0
            self._total = int(np.clip(int(episodes), 1, MAX_EPISODES))
            self._curve = []
            self._envs = []
            self._last_error = None
            self._t_start = time.perf_counter()
            self._t_end = None
            self._samples = deque([(self._t_start, 0)])
        base = {k: float(plant[k]) for k in PLANT_KEYS}
        self._thread = threading.Thread(
            target=self._run,
            args=(self._total, base, float(track_half), bool(disturb), bool(randomize)),
            daemon=True)
        self._thread.start()
        return True

    def cancel(self):
        self._cancel.set()

    def set_speed(self, speed):
        if speed in SPEEDS:
            self.speed = speed

    def reset_network(self):
        with self.lock:
            if self.running:
                return
            self.agent = DQNAgent(seed=int(time.time()) % 100_000)
            self._curve = []
        self._save()

    def export_bytes(self) -> bytes:
        with self.lock:
            return self.agent.to_bytes()

    def load_bytes(self, data: bytes):
        with self.lock:
            if self.running:
                raise RuntimeError("treino em andamento")
        agent = DQNAgent.from_bytes(data)
        with self.lock:
            if self.running:
                raise RuntimeError("treino em andamento")
            self.agent = agent
            self._curve = []
        self._save()

    def estimate_seconds(self, episodes: int, speed) -> float:
        """Tempo previsto para treinar `episodes` partidas na velocidade dada."""
        rate = self._rates.get(speed, self._rates["max"])
        return float(episodes) / max(rate, 1e-6)

    def _remaining(self, now: float) -> float | None:
        if not self.running:
            return None
        left = self._total - self._done
        t0, d0 = self._samples[0]
        t1, d1 = self._samples[-1]
        if d1 > d0 and t1 - t0 >= 1.0:
            return left * (t1 - t0) / (d1 - d0)
        return self.estimate_seconds(left, self.speed)

    def wait(self, timeout: float) -> bool:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return not self.running

    def status(self) -> dict:
        with self.lock:
            agent = self.agent
            return {
                "running": self.running,
                "done": self._done,
                "total": self._total,
                "speed": self.speed,
                "envs": [list(e) for e in self._envs],
                "curve": list(self._curve),
                "episodes_total": agent.episodes,
                "best_score": agent.best_score,
                "trained": agent.trained,
                "meta": dict(agent.meta),
                "last_error": self._last_error,
                "elapsed": self._elapsed(),
                "remaining": self._remaining(time.perf_counter()),
                "rates": {str(k): round(v, 3) for k, v in self._rates.items()},
            }

    def _elapsed(self) -> float:
        if self._t_start is None:
            return 0.0
        end = self._t_end if self._t_end is not None else time.perf_counter()
        return round(end - self._t_start, 1)

    # -- treino ---------------------------------------------------------------
    def _save(self):
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.data_dir / (FILE_NAME + ".tmp")
            tmp.write_bytes(self.export_bytes())
            tmp.replace(self.data_dir / FILE_NAME)
        except OSError:
            pass

    def _evaluate_best(self, base: dict, track_half: float, disturb: bool):
        # Treino com perturbação: nota = média de partidas calmas e com empurrões. Só calmas,
        # todas as versões boas empatam em 10 s e a guardada seria só a mais nova; só com
        # empurrões, a escolhida às vezes segura pior no calmo.
        agent = self.agent
        if disturb:
            # Nota na escala de 0 a 500: metade pela fração de partidas calmas de 10 s, metade pela
            # fração com empurrões em partidas de 30 s (como a bancada). Com empurrões em só 10 s,
            # quase toda versão empatava e a mais robusta não era escolhida.
            half = EVAL_EPISODES // 2
            calm = evaluate_return(agent, base, track_half, half, EVAL_SEED, False)
            pushed = evaluate_return(agent, base, track_half, half, EVAL_SEED, True, EVAL_PUSHED_STEPS)
            score = MAX_STEPS * 0.5 * (calm + pushed)
        else:
            score = MAX_STEPS * evaluate_return(agent, base, track_half, EVAL_EPISODES, EVAL_SEED, False)
        best = agent.online.clone()
        with self.lock:
            if agent.best is None or score >= agent.best_score:
                agent.best = best
                agent.best_score = score

    def _run(self, total: int, base: dict, track_half: float, disturb: bool, randomize: bool):
        agent = self.agent
        recent: deque = deque(maxlen=20)
        done = 0
        next_eval = EVAL_EVERY
        last = time.perf_counter()
        try:
            vec = VecCartPole(N_ENVS, base, track_half, disturb, randomize, np.random.default_rng())
            if agent.best is not None:
                # A nota do melhor antigo foi medida em outra planta/condição: julga de novo
                # nas condições deste treino, senão o Play pode ficar preso na rede antiga.
                old = agent.online.clone()
                agent.online.copy_from(agent.best)
                with self.lock:
                    agent.best = None
                self._evaluate_best(base, track_half, disturb)
                agent.online.copy_from(old)
            while done < total and not self._cancel.is_set():
                states = vec.states
                actions = agent.act_batch(states)
                next_states, rewards, terminated, finished, lengths = vec.step(actions)
                agent.observe(states, actions, rewards, next_states, terminated.astype(float))
                finished_idx = np.flatnonzero(finished)[: total - done]
                for i in finished_idx:
                    recent.append(lengths[i] * DT)
                done += len(finished_idx)
                snapshot = [[round(float(s[0]), 3), round(float(s[2]), 3), bool(f)]
                            for s, f in zip(vec.states, vec.fallen_flash)]
                now = time.perf_counter()
                with self.lock:
                    agent.episodes += len(finished_idx)
                    self._done = done
                    self._samples.append((now, done))
                    while len(self._samples) > 2 and now - self._samples[0][0] > RATE_WINDOW:
                        self._samples.popleft()
                    self._envs = snapshot
                    if len(finished_idx):
                        self._curve.append(round(float(np.mean(recent)), 3))
                        del self._curve[:-200]
                if done >= next_eval:
                    self._evaluate_best(base, track_half, disturb)
                    next_eval += EVAL_EVERY
                rate = SPEEDS.get(self.speed)
                if rate:
                    wait = 1.0 / rate - (time.perf_counter() - last)
                    if wait > 0:
                        time.sleep(wait)
                else:
                    time.sleep(0)
                last = time.perf_counter()
            if done > 0 and done % EVAL_EVERY:
                self._evaluate_best(base, track_half, disturb)
            with self.lock:
                agent.meta = {"plant": base, "disturb": disturb, "randomize": randomize,
                              "date": datetime.now().isoformat(timespec="seconds")}
        except Exception as exc:  # sem isso a tela mostraria só "interrompido"
            with self.lock:
                self._last_error = f"{type(exc).__name__}: {exc}"
        finally:
            with self.lock:
                self.running = False
                self._t_end = time.perf_counter()
                spent = self._t_end - (self._t_start or self._t_end)
                if self._done > 0 and spent > 0.5:
                    self._rates[self.speed] = self._done / spent
            self._save()
