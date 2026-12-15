"""Hand-written feedback controller. It only uses the observation, so it can be cloned."""

import numpy as np

from fpp.env import MAX_STEP

HOVER, CARRY, RELEASE = 0.12, 0.16, 0.07
GAIN = 0.15  # tuned with scripts/tune_gain.py: fast, and still stable at 100 ms latency


def max_stable_gain(delay_steps: int) -> float:
    """Stability limit of the loop x[k+1] = x[k] - K x[k-d] (integrator with dead time d).

    At the limit the closed loop has a pole pair on the unit circle: K = 2 sin(pi / (2 (2d + 1))).
    The arm itself lags too, so the usable gain is lower than this ideal value.
    """
    return float(2 * np.sin(np.pi / (2 * (2 * delay_steps + 1))))


def expert(obs: np.ndarray, gain: float = GAIN) -> np.ndarray:
    z, rel = obs[0], obs[1:4]
    yaw_err = np.arctan2(obs[4], obs[5]) / 4
    to_bin, cube_z, opening, closed = obs[6:8], obs[8], obs[9], obs[10] > 0.5
    far_cube = np.hypot(*rel[:2])
    far_bin = np.hypot(*to_bin)
    cube_in_bin = np.all(np.abs(to_bin - rel[:2]) < 0.06) and cube_z < 0.05
    move, yaw, grip = np.zeros(3), 0.0, -1.0

    if closed and opening > 0.03:  # fingers closing, or holding the cube
        grip = 1.0
        if opening < 0.046:
            if far_bin > 0.02:  # lift first, then travel
                move[2] = CARRY - z
                if z > 0.12:
                    move[:2] = to_bin
            elif z > RELEASE:
                move[:2], move[2] = to_bin, RELEASE - 0.01 - z
            else:
                grip = -1.0
    elif cube_in_bin:
        move[2] = CARRY - z
    elif closed or opening < 0.07:  # missed the cube: open and go up for another try
        move[2] = HOVER - z
    else:
        move[:2], yaw = rel[:2], yaw_err
        aligned = far_cube < 0.008 and abs(yaw_err) < 0.06
        if aligned or (far_cube < 0.015 and z < 0.06):
            move[2] = rel[2]
            if abs(rel[2]) < 0.008:
                grip = 1.0
        else:
            move[2] = HOVER - z
    a = np.concatenate([gain * move / MAX_STEP[:3], [gain * yaw / MAX_STEP[3], grip]])
    return np.clip(a, -1, 1)
