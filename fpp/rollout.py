"""Run episodes and summarise the success rate with a confidence interval."""

from collections import Counter

import numpy as np

from fpp.env import PickPlaceEnv

MAX_STEPS = 300  # 15 s


def run_episode(env: PickPlaceEnv, policy, seed: int, on_step=None) -> dict:
    obs = env.reset(seed)
    lifted = False
    for t in range(MAX_STEPS):
        action = policy(obs)
        if on_step:
            on_step(obs, action, env)
        obs = env.step(action)
        lifted |= env.cube[2] > 0.08
        if env.success():
            return {"success": True, "time_s": (t + 1) * 0.05, "outcome": "success"}
    outcome = "lost after lift" if lifted else "no grasp"
    return {"success": False, "time_s": None, "outcome": outcome}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson interval: stays valid near 0 % and 100 %, unlike the normal one."""
    p, d = k / n, 1 + z**2 / n
    mid = (p + z**2 / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def evaluate(policy, conditions, seeds) -> dict:
    env = PickPlaceEnv(conditions)
    runs = [run_episode(env, policy, s) for s in seeds]
    k = sum(r["success"] for r in runs)
    times = [r["time_s"] for r in runs if r["success"]]
    lo, hi = wilson(k, len(runs))
    return {"successes": k, "trials": len(runs), "rate": k / len(runs),
            "ci95": [round(float(lo), 3), round(float(hi), 3)],
            "median_time_s": round(float(np.median(times)), 2) if times else None,
            "outcomes": dict(Counter(r["outcome"] for r in runs))}
