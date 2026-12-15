"""Franka Panda pick-and-place in MuJoCo, controlled at 20 Hz with TCP deltas.

Observation (11): tcp height, cube position relative to the TCP (3), sin/cos of the yaw
error x4 (the cube looks the same every 90 deg), bin position relative to the TCP (2), cube
height, finger opening, last gripper command.
Action (5): dx, dy, dz, dyaw (each in [-1, 1]), gripper (> 0 closes).
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from fpp.ik import ARM_DOF, IKSolver

ASSETS = Path(__file__).parents[1] / "assets/menagerie/franka_emika_panda/panda.xml"
HOME = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])
BIN_XY = np.array([0.45, -0.32])
BIN_HALF = 0.08
CUBE_HALF = 0.02
DT = 0.05
GRIP_STIFFNESS = 20.0
MAX_STEP = np.array([0.015, 0.015, 0.015, 0.08])  # per control step: 0.3 m/s, 1.6 rad/s
OBS_DIM, ACT_DIM = 11, 5


@dataclass(frozen=True)
class Conditions:
    """Differences between the nominal simulation and a 'real' cell."""

    pose_bias_mm: float = 0.0  # std of a constant camera calibration error, per axis (x, y)
    pose_jitter_mm: float = 0.0  # std of per-frame detection noise
    latency_steps: int = 0  # control steps between command and motion
    friction: tuple[float, float] = (1.0, 1.0)
    mass_kg: tuple[float, float] = (0.05, 0.05)


def build_model() -> mujoco.MjModel:
    if not ASSETS.exists():
        raise FileNotFoundError("Run scripts/fetch_assets.sh first")
    spec = mujoco.MjSpec.from_file(str(ASSETS))
    for key in list(spec.keys):
        spec.delete(key)
    box = mujoco.mjtGeom.mjGEOM_BOX
    world = spec.worldbody
    world.add_light(pos=[0.5, -0.5, 2.0], dir=[0, 0.2, -1])
    world.add_geom(type=box, size=[0.4, 0.6, 0.02], pos=[0.5, 0, -0.02], rgba=[0.75, 0.72, 0.68, 1])
    t, h = 0.005, 0.02  # wall thickness, half height
    for dx, dy, sx, sy in [(1, 0, t, BIN_HALF), (-1, 0, t, BIN_HALF),
                           (0, 1, BIN_HALF, t), (0, -1, BIN_HALF, t)]:
        world.add_geom(type=box, size=[sx, sy, h], rgba=[0.2, 0.4, 0.7, 1],
                       pos=[BIN_XY[0] + dx * BIN_HALF, BIN_XY[1] + dy * BIN_HALF, h])
    cube = world.add_body(name="cube", pos=[0.5, 0.1, CUBE_HALF])
    cube.add_freejoint()
    cube.add_geom(name="cube", type=box, size=[CUBE_HALF] * 3, mass=0.05, condim=4,
                  friction=[1, 0.01, 0.001], rgba=[0.85, 0.3, 0.2, 1])
    # The Menagerie gripper servo squeezes a 40 mm part with only ~1 N per finger.
    # A real Franka hand holds with tens of newtons, so the servo is made stiffer.
    servo = spec.actuator("actuator8")
    servo.gainprm = servo.gainprm * GRIP_STIFFNESS
    servo.biasprm = servo.biasprm * GRIP_STIFFNESS
    spec.body("hand").add_site(name="tcp", pos=[0, 0, 0.1034])
    cam = world.add_camera(name="view", pos=[1.45, -0.75, 0.75], fovy=45)
    z = np.array([1.45, -0.75, 0.75]) - np.array([0.42, -0.08, 0.15])
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.column_stack([x, np.cross(z, x), z]).ravel())
    cam.quat = quat
    return spec.compile()


def down_rotation(yaw: float) -> np.ndarray:
    """Gripper pointing down, rotated by `yaw` about the vertical axis."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, s, 0], [s, -c, 0], [0, 0, -1.0]])


class PickPlaceEnv:
    def __init__(self, conditions: Conditions | None = None):
        self.cond = conditions or Conditions()
        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        self.ik = IKSolver(self.model)
        self.site = self.model.site("tcp").id
        self.cube_body = self.model.body("cube").id
        self.cube_geom = self.model.geom("cube").id
        self.cube_qpos = self.model.jnt_qposadr[self.model.body("cube").jntadr[0]]
        self.substeps = round(DT / self.model.opt.timestep)

    def reset(self, seed: int) -> np.ndarray:
        self.rng = np.random.default_rng(seed)
        rng, c = self.rng, self.cond
        mujoco.mj_resetData(self.model, self.data)
        mass = rng.uniform(*c.mass_kg)
        self.model.body_mass[self.cube_body] = mass
        self.model.body_inertia[self.cube_body] = mass * (2 * CUBE_HALF) ** 2 / 6
        self.model.geom_friction[self.cube_geom, 0] = rng.uniform(*c.friction)
        # Refresh constants derived from the mass; without this, contacts become unstable.
        mujoco.mj_setConst(self.model, self.data)
        mujoco.mj_resetData(self.model, self.data)
        # MuJoCo uses the larger friction of two geoms unless one has priority.
        self.model.geom_priority[self.cube_geom] = 1
        yaw = rng.uniform(-np.pi / 4, np.pi / 4)
        q = self.cube_qpos
        self.data.qpos[q:q + 3] = [rng.uniform(0.38, 0.6), rng.uniform(-0.1, 0.25), CUBE_HALF]
        self.data.qpos[q + 3:q + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.bias = rng.normal(0, 1, 2) * c.pose_bias_mm / 1000
        self.target = np.array([0.45, 0.0, 0.25])
        self.yaw = 0.0
        self.grip = 0.0
        q0, _ = self.ik.solve(HOME, self.target, down_rotation(0), iters=200)
        self.data.qpos[:ARM_DOF] = q0
        self.data.qpos[ARM_DOF:ARM_DOF + 2] = 0.04
        self.data.ctrl[:ARM_DOF], self.data.ctrl[ARM_DOF] = q0, 255
        self.queue = [np.zeros(ACT_DIM)] * c.latency_steps
        mujoco.mj_forward(self.model, self.data)
        return self.observe()

    @property
    def tcp(self) -> np.ndarray:
        return self.data.site_xpos[self.site].copy()

    @property
    def cube(self) -> np.ndarray:
        return self.data.xpos[self.cube_body].copy()

    @property
    def opening(self) -> float:
        return float(self.data.qpos[ARM_DOF:ARM_DOF + 2].sum())

    def observe(self) -> np.ndarray:
        seen = self.cube
        seen[:2] += self.bias
        seen += self.rng.normal(0, 1, 3) * self.cond.pose_jitter_mm / 1000
        m = self.data.xmat[self.cube_body].reshape(3, 3)
        err = np.arctan2(m[1, 0], m[0, 0]) - self.yaw
        tcp = self.tcp
        return np.concatenate([[tcp[2]], seen - tcp, [np.sin(4 * err), np.cos(4 * err)],
                               BIN_XY - tcp[:2], [seen[2], self.opening, self.grip]])

    def step(self, action: np.ndarray) -> np.ndarray:
        self.queue.append(np.clip(np.asarray(action, dtype=float), -1, 1))
        a = self.queue.pop(0)
        self.target = self.target + a[:3] * MAX_STEP[:3]
        # Keep the goal close to the arm so errors cannot wind up, and inside the work space.
        self.target = np.clip(self.target, self.tcp - 0.03, self.tcp + 0.03)
        self.target = np.clip(self.target, [0.3, -0.45, 0.012], [0.7, 0.35, 0.4])
        self.yaw = float(np.clip(self.yaw + a[3] * MAX_STEP[3], -1.2, 1.2))
        self.grip = float(a[4] > 0)
        q, _ = self.ik.solve(self.data.ctrl[:ARM_DOF], self.target, down_rotation(self.yaw), 10)
        self.data.ctrl[:ARM_DOF] = q
        self.data.ctrl[ARM_DOF] = 0 if self.grip else 255
        mujoco.mj_step(self.model, self.data, nstep=self.substeps)
        return self.observe()

    def success(self) -> bool:
        """Cube rests inside the bin and the gripper has let go."""
        inside = np.all(np.abs(self.cube[:2] - BIN_XY) < BIN_HALF - CUBE_HALF / 2)
        return bool(inside and self.cube[2] < 0.035 and self.opening > 0.06
                    and self.tcp[2] > 0.1)
