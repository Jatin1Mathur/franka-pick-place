"""Success rate over controller gain and command latency (tuning seeds, not the test seeds)."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial

from fpp.env import Conditions
from fpp.expert import expert, max_stable_gain
from fpp.rollout import evaluate

GAINS, DELAYS = (0.1, 0.15, 0.2, 0.3, 0.4, 0.6), (0, 1, 2, 4)


def job(x):
    gain, delay = x
    return evaluate(partial(expert, gain=gain), Conditions(latency_steps=delay), range(5000, 5030))


def main() -> None:
    grid = [(g, d) for g in GAINS for d in DELAYS]
    with ProcessPoolExecutor() as pool:
        res = dict(zip(grid, pool.map(job, grid), strict=True))
    print("gain " + "".join(f"{d * 50:>9d} ms" for d in DELAYS))
    for g in GAINS:
        print(f"{g:<5}" + "".join(f"{res[g, d]['successes']:>9d}/30" for d in DELAYS))
    print("ideal limit " + " ".join(f"{max_stable_gain(d):.2f}" for d in DELAYS))


if __name__ == "__main__":
    main()
