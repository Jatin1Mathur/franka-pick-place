"""Differential inverse kinematics with damped least squares (DLS)."""

import mujoco
import numpy as np

ARM_DOF = 7


def dls_step(jac: np.ndarray, err: np.ndarray, damping: float = 0.05) -> np.ndarray:
    """dq = Jᵀ (J Jᵀ + λ² I)⁻¹ e. The damping keeps dq bounded near singularities."""
    return jac.T @ np.linalg.solve(jac @ jac.T + damping**2 * np.eye(jac.shape[0]), err)


class IKSolver:
    """Finds joint angles for a TCP pose on a private copy of the simulation state."""

    def __init__(self, model: mujoco.MjModel, site: str = "tcp"):
        self.model = model
        self.data = mujoco.MjData(model)
        self.site = model.site(site).id
        self.lo, self.hi = model.jnt_range[:ARM_DOF].T
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))

    def solve(self, q0, pos, rot, iters: int = 30, tol: float = 1e-4):
        """Returns (q, residual). `rot` is a 3x3 matrix, `q0` the warm start."""
        q = np.array(q0[:ARM_DOF], dtype=float)
        err = np.zeros(6)
        for _ in range(iters):
            self.data.qpos[:ARM_DOF] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            r = self.data.site_xmat[self.site].reshape(3, 3)
            err[:3] = pos - self.data.site_xpos[self.site]
            # Small-angle orientation error in the world frame
            err[3:] = 0.5 * sum(np.cross(r[:, i], rot[:, i]) for i in range(3))
            if np.linalg.norm(err) < tol:
                break
            mujoco.mj_jacSite(self.model, self.data, self.jacp, self.jacr, self.site)
            jac = np.vstack([self.jacp[:, :ARM_DOF], self.jacr[:, :ARM_DOF]])
            q = np.clip(q + dls_step(jac, err), self.lo, self.hi)
        return q, float(np.linalg.norm(err))
