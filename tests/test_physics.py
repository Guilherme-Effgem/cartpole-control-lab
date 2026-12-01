import numpy as np
from gymnasium.envs.classic_control.cartpole import CartPoleEnv

from backend.physics import LabCartPole

DEFAULT = {"cart_mass": 1.0, "pole_mass": 0.1, "pole_length": 1.0,
           "force_mag": 10.0, "gravity": 9.8}


def test_step_force_matches_gymnasium():
    lab = LabCartPole()
    lab.apply_physics(DEFAULT)
    lab.reset(seed=0)
    lab.state = np.array([0.0, 0.0, 0.05, 0.0])
    ref = CartPoleEnv()
    ref.reset(seed=0)
    ref.state = np.array([0.0, 0.0, 0.05, 0.0])
    ours = lab.step_force(10.0)
    theirs, *_ = ref.step(1)
    np.testing.assert_allclose(ours, np.asarray(theirs, dtype=float), atol=1e-6)
