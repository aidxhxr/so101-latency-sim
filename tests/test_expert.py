import numpy as np

from so101_lsim.expert import Expert, ExpertStyle
from so101_lsim.record import SmoothNoise, rollout
from so101_lsim.sim import PickPlaceSim


def test_expert_puts_the_cube_in_the_bin():
    sim = PickPlaceSim(render=False)
    for seed in range(5):
        ep = rollout(sim, seed, noise_sigma=0.0, render=False)
        assert ep["success"], seed
        assert ep["actions"].shape == (ep["ticks"], 6) and ep["states"].shape == (ep["ticks"], 6)


def test_expert_retries_after_a_missed_grasp():
    sim = PickPlaceSim(render=False)
    sim.reset(1)
    expert = Expert(sim, ExpertStyle.sample(np.random.default_rng(1)))
    moved = False
    for _ in range(600):
        action = expert.act()
        if expert.phase == "lift" and not moved:  # snatch the cube away as the gripper closes
            sim.data.qpos[sim.cube_qadr : sim.cube_qadr + 2] += [0.03, 0.03]
            moved = True
        sim.step(action)
        if expert.phase == "done":
            break
    assert expert.retries >= 1 and sim.success()


def test_smooth_noise_has_the_requested_spread():
    noise = SmoothNoise(np.random.default_rng(0), np.full(6, 0.03))
    x = np.array([noise() for _ in range(20_000)])
    assert np.allclose(x.std(0), 0.03, rtol=0.15)
    assert np.corrcoef(x[1:, 0], x[:-1, 0])[0, 1] > 0.8  # correlated over ticks
