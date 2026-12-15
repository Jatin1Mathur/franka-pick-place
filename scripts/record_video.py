"""Render one episode to results/demo.gif (needs OpenGL: set MUJOCO_GL=egl on a server)."""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco

from fpp.env import PickPlaceEnv
from fpp.expert import expert
from fpp.learn import MLPPolicy
from fpp.rollout import run_episode

OUT = Path(__file__).parents[1] / "results"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", choices=["scripted", "bc50"], default="bc50")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    scripted = args.policy == "scripted"
    policy = expert if scripted else MLPPolicy.load(OUT / "policy_bc50.npz")
    env, frames = PickPlaceEnv(), []
    renderer = mujoco.Renderer(env.model, 360, 480)

    def record(_o, _a, e):
        if len(frames) * 2 <= record.calls:
            renderer.update_scene(e.data, camera="view")
            frames.append(renderer.render())
        record.calls += 1

    record.calls = 0
    print(run_episode(env, policy, args.seed, record))
    imageio.mimsave(OUT / "demo.gif", frames, duration=100, loop=0)


if __name__ == "__main__":
    main()
