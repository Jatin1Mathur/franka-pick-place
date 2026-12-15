from functools import partial

import mujoco
import numpy as np
import pytest

from fpp.env import CUBE_HALF, HOME, OBS_DIM, Conditions, PickPlaceEnv, down_rotation
from fpp.expert import expert, max_stable_gain
from fpp.ik import dls_step
from fpp.learn import MLPPolicy
from fpp.rollout import evaluate, run_episode, wilson


@pytest.fixture(scope="module")
def env():
    return PickPlaceEnv()


def test_dls_matches_exact_inverse_and_stays_bounded_at_singularity():
    jac = np.diag([2.0, 4.0])
    assert dls_step(jac, np.array([1.0, 1.0]), 1e-9) == pytest.approx([0.5, 0.25])
    singular = np.array([[1.0, 0.0], [0.0, 0.0]])
    assert np.linalg.norm(dls_step(singular, np.array([1.0, 1.0]))) < 1.01


@pytest.mark.parametrize("yaw", [-0.7, 0.0, 0.7])
def test_ik_reaches_target_and_respects_joint_limits(env, yaw):
    for pos in ([0.4, 0.2, 0.05], [0.6, -0.1, 0.2], [0.45, -0.32, 0.16]):
        q, residual = env.ik.solve(HOME, np.array(pos), down_rotation(yaw), iters=200)
        assert residual < 1e-3
        assert np.all(q >= env.ik.lo) and np.all(q <= env.ik.hi)


def test_jacobian_matches_finite_differences(env):
    env.reset(0)
    jacp = np.zeros((3, env.model.nv))
    mujoco.mj_jacSite(env.model, env.data, jacp, None, env.site)
    base, eps = env.tcp, 1e-6
    for j in range(7):
        q = env.data.qpos.copy()
        env.data.qpos[j] += eps
        mujoco.mj_kinematics(env.model, env.data)
        assert (env.tcp - base) / eps == pytest.approx(jacp[:, j], abs=1e-4)
        env.data.qpos[:] = q
    mujoco.mj_forward(env.model, env.data)


def test_reset_is_reproducible_and_observation_has_expected_size(env):
    a, b, c = env.reset(3), env.reset(3), env.reset(4)
    assert a.shape == (OBS_DIM,)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert env.cube[2] == pytest.approx(CUBE_HALF, abs=1e-3)


def test_changing_the_mass_updates_derived_constants():
    """Regression: without mj_setConst a heavy cube made the simulation explode."""
    e = PickPlaceEnv(Conditions(mass_kg=(0.6, 0.6)))
    e.reset(0)
    assert e.model.body_subtreemass[e.cube_body] == pytest.approx(0.6)
    assert run_episode(e, expert, 0)["success"]


def test_latency_delays_the_command():
    e = PickPlaceEnv(Conditions(latency_steps=2))
    e.reset(0)
    close = np.array([0, 0, 0, 0, 1.0])
    assert [e.step(close)[-1] for _ in range(3)] == [0.0, 0.0, 1.0]


def test_stability_limit():
    assert [round(max_stable_gain(d), 3) for d in (0, 1, 2)] == [2.0, 1.0, 0.618]


def test_scripted_controller_nominal():
    assert evaluate(expert, Conditions(), range(900, 910))["successes"] == 10


def test_high_gain_fails_with_latency_and_low_gain_does_not():
    slow = Conditions(latency_steps=2)
    assert evaluate(partial(expert, gain=0.6), slow, range(900, 905))["successes"] <= 1
    assert evaluate(expert, slow, range(900, 905))["successes"] >= 4


def test_wilson_interval():
    lo, hi = wilson(100, 100)
    assert hi == pytest.approx(1.0) and lo == pytest.approx(0.963, abs=1e-3)


def test_policy_save_and_load(tmp_path):
    rng = np.random.default_rng(0)
    p = MLPPolicy(np.zeros(11), np.ones(11), [rng.normal(size=(11, 8)), rng.normal(size=(8, 5))],
                  [np.zeros(8), np.zeros(5)])
    p.save(tmp_path / "p.npz")
    x = rng.normal(size=11)
    assert np.array_equal(p(x), MLPPolicy.load(tmp_path / "p.npz")(x))
