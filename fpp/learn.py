"""Imitation learning: behaviour cloning (BC) and DAgger with a small MLP."""

from pathlib import Path

import numpy as np

from fpp.env import Conditions, PickPlaceEnv
from fpp.expert import expert
from fpp.rollout import run_episode

BATCH, GRADIENT_STEPS = 256, 15_000


class MLPPolicy:
    """Inference in plain numpy, so a trained policy needs no ML library to run."""

    def __init__(self, mean, std, weights, biases):
        self.mean, self.std, self.weights, self.biases = mean, std, weights, biases

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = (obs - self.mean) / self.std
        for w, b in zip(self.weights[:-1], self.biases[:-1], strict=True):
            x = np.maximum(x @ w + b, 0)
        return np.clip(x @ self.weights[-1] + self.biases[-1], -1, 1)

    def save(self, path: Path) -> None:
        layers = {f"w{i}": w for i, w in enumerate(self.weights)}
        layers |= {f"b{i}": b for i, b in enumerate(self.biases)}
        np.savez_compressed(path, mean=self.mean, std=self.std, **layers)

    @classmethod
    def load(cls, path: Path) -> "MLPPolicy":
        d = np.load(path)
        n = sum(k.startswith("w") for k in d.files)
        return cls(d["mean"], d["std"], [d[f"w{i}"] for i in range(n)],
                   [d[f"b{i}"] for i in range(n)])


def fit(obs, act, seed: int = 0) -> MLPPolicy:
    from sklearn.neural_network import MLPRegressor

    obs, act = np.asarray(obs), np.asarray(act)
    mean, std = obs.mean(0), obs.std(0) + 1e-6
    # Same number of gradient steps for every data size, so policies are compared fairly.
    epochs = max(1, round(GRADIENT_STEPS * BATCH / len(obs)))
    net = MLPRegressor(hidden_layer_sizes=(128, 128), batch_size=BATCH, max_iter=epochs,
                       learning_rate_init=1e-3, n_iter_no_change=epochs, random_state=seed)
    net.fit((obs - mean) / std, act)
    return MLPPolicy(mean, std, net.coefs_, net.intercepts_)


def collect(driver, seeds, conditions: Conditions | None = None):
    """`driver` moves the robot; every visited state is labelled with the expert action."""
    env, obs, act = PickPlaceEnv(conditions), [], []

    def record(o, _a, _env):
        obs.append(o)
        act.append(expert(o))

    for s in seeds:
        run_episode(env, driver, s, record)
    return obs, act


def train_bc(episodes: int, first_seed: int = 10_000, seed: int = 0):
    obs, act = collect(expert, range(first_seed, first_seed + episodes))
    return fit(obs, act, seed), (obs, act)


def train_dagger(data, policy, rounds: int, episodes: int, first_seed: int = 20_000,
                 conditions: Conditions | None = None):
    """DAgger: let the student drive, ask the expert what it would have done, refit."""
    obs, act = list(data[0]), list(data[1])
    for r in range(rounds):
        start = first_seed + r * episodes
        o, a = collect(policy, range(start, start + episodes), conditions)
        obs += o
        act += a
        policy = fit(obs, act, seed=r + 1)
    return policy, (obs, act)
