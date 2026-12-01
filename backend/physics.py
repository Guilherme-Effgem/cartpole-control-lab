"""Física do CartPole do laboratório (sem FastAPI, para o treino usar direto)."""
from __future__ import annotations

import math

import numpy as np
from gymnasium.envs.classic_control.cartpole import CartPoleEnv

PLANT_KEYS = ("cart_mass", "pole_mass", "pole_length", "force_mag", "gravity")


class LabCartPole(CartPoleEnv):
    """CartPole do Gymnasium com força contínua e perturbação externa.

    As equações e o integrador são os mesmos de CartPoleEnv.step (Florian,
    "Correct equations for the dynamics of the cart-pole system"). A diferença
    é que a força aplicada ao carro é a soma da força do controlador com uma
    força externa (perturbação), e que não há término do episódio: quem decide
    quando parar é o usuário.
    """

    def step_force(self, force: float) -> np.ndarray:
        x, x_dot, theta, theta_dot = self.state
        costheta = math.cos(theta)
        sintheta = math.sin(theta)
        temp = (force + self.polemass_length * theta_dot**2 * sintheta) / self.total_mass
        thetaacc = (self.gravity * sintheta - costheta * temp) / (
            self.length * (4.0 / 3.0 - self.masspole * costheta**2 / self.total_mass)
        )
        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass

        if self.kinematics_integrator == "euler":
            x = x + self.tau * x_dot
            x_dot = x_dot + self.tau * xacc
            theta = theta + self.tau * theta_dot
            theta_dot = theta_dot + self.tau * thetaacc
        else:
            x_dot = x_dot + self.tau * xacc
            x = x + self.tau * x_dot
            theta_dot = theta_dot + self.tau * thetaacc
            theta = theta + self.tau * theta_dot

        self.state = np.array((x, x_dot, theta, theta_dot), dtype=np.float64)
        return self.state

    def apply_physics(self, config: dict[str, float]):
        self.masscart = float(config["cart_mass"])
        self.masspole = float(config["pole_mass"])
        self.total_mass = self.masscart + self.masspole
        self.length = float(config["pole_length"]) / 2.0  # Gymnasium usa meio comprimento
        self.polemass_length = self.masspole * self.length
        self.force_mag = float(config["force_mag"])
        self.gravity = float(config["gravity"])
