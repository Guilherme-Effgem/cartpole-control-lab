import numpy as np

from backend.physics import PLANT_KEYS
from backend.trainer import MAX_STEPS, VecCartPole

PLANT = {"cart_mass": 1.0, "pole_mass": 0.1, "pole_length": 1.0, "force_mag": 10.0, "gravity": 9.8}
TRACK_HALF = 2.2


def vec(n=1, plant=PLANT, disturb=False, randomize=False, seed=0):
    return VecCartPole(n, dict(plant), TRACK_HALF, disturb, randomize, np.random.default_rng(seed))


def test_terminates_at_12_degrees():
    v = vec()
    v.set_state(0, [0.0, 0.0, 0.2, 2.0])
    for _ in range(3):
        _, _, terminated, finished, _ = v.step(np.array([1]))
        if terminated[0]:
            break
    assert terminated[0] and finished[0] and v.fallen_flash[0]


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
        assert rewards[0] == 1.0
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
