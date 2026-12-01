"""Treino da rede: simulações paralelas de CartPole e o treinador global."""
from __future__ import annotations

import math

import numpy as np

from backend.physics import PLANT_KEYS, LabCartPole

N_ENVS = 16
TRAIN_FAIL_ANGLE = 12 * math.pi / 180
MAX_STEPS = 500
DT = 0.02
DISTURB_FORCE = 20.0   # N
DISTURB_STEPS = 5      # 0,1 s
DISTURB_PROB = DT / 3.0  # em média um empurrão a cada 3 s
RANDOMIZE = 0.2


class VecCartPole:
    """n CartPoles independentes, passo a passo juntos, com reinício automático."""

    def __init__(self, n: int, plant: dict, track_half: float, disturb: bool,
                 randomize: bool, rng: np.random.Generator):
        self.n = int(n)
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
        finished = terminated | (self.steps >= MAX_STEPS)
        lengths = self.steps.copy()
        rewards = np.ones(self.n)
        self.fallen_flash = terminated.copy()
        for i in np.flatnonzero(finished):
            self.reset_env(i)
        return next_states, rewards, terminated, finished, lengths


def evaluate(agent, plant: dict, track_half: float, episodes: int = 5, seed: int = 0) -> float:
    """Média de passos (máx. 500) com a rede online, sem exploração e sem perturbação."""
    vec = VecCartPole(episodes, plant, track_half, False, False, np.random.default_rng(seed))
    done = np.zeros(episodes, dtype=bool)
    lengths = np.zeros(episodes)
    while not done.all():
        actions = agent.act_batch(vec.states, explore=False)
        _, _, _, finished, steps = vec.step(actions)
        newly = finished & ~done
        lengths[newly] = steps[newly]
        done |= finished
    return float(lengths.mean())
