"""Train the policies and measure every number in the README. Takes a few minutes on a CPU."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from fpp.env import Conditions
from fpp.expert import expert
from fpp.learn import train_bc, train_dagger
from fpp.rollout import evaluate

OUT = Path(__file__).parents[1] / "results"
CONDITIONS = {
    "nominal": Conditions(),
    "camera bias 5 mm": Conditions(pose_bias_mm=5),
    "camera bias 10 mm": Conditions(pose_bias_mm=10),
    "camera bias 20 mm": Conditions(pose_bias_mm=20),
    "pose jitter 5 mm": Conditions(pose_jitter_mm=5),
    "latency 100 ms": Conditions(latency_steps=2),
    "latency 200 ms": Conditions(latency_steps=4),
    "low friction 0.15-0.3": Conditions(friction=(0.15, 0.3)),
    "heavy cube 0.3-0.6 kg": Conditions(mass_kg=(0.3, 0.6)),
    "combined": Conditions(5, 2, 1, (0.4, 1.0), (0.03, 0.3)),
}


SEEDS = range(100)  # never used for tuning (5,000+) or training (10,000+)


def job(x):
    policy, condition = x
    return evaluate(policy, condition, SEEDS)


def main() -> None:
    bc10, data = train_bc(10)
    bc50, _ = train_bc(50)
    dagger, _ = train_dagger(data, bc10, rounds=4, episodes=10)  # 10 + 4 x 10 = 50 episodes
    OUT.mkdir(exist_ok=True)
    bc50.save(OUT / "policy_bc50.npz")
    policies = {
        "scripted K=0.6": partial(expert, gain=0.6),
        "scripted K=0.15": expert,
        "BC 10 demos": bc10,
        "BC 50 demos": bc50,
        "DAgger 10+40": dagger,
    }
    grid = [(c, p) for c in CONDITIONS for p in policies]
    with ProcessPoolExecutor() as pool:
        runs = pool.map(job, [(policies[p], CONDITIONS[c]) for c, p in grid])
        res = {}
        for (c, p), r in zip(grid, runs, strict=True):
            res.setdefault(c, {})[p] = r
            print(f"{c:24s}{p:18s}{r['successes']:4d}/{r['trials']}  {r['ci95']}", flush=True)
    (OUT / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
    lines = ["| Condition | " + " | ".join(policies) + " |", "|---" * (len(policies) + 1) + "|"]
    for c, row in res.items():
        lines.append(f"| {c} | " + " | ".join(f"{r['successes']}" for r in row.values()) + " |")
    (OUT / "table.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
