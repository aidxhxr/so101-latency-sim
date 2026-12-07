"""Damped least-squares IK for a top-down grasp: fingertips at a point, gripper pointing straight down,
jaws closing along a chosen horizontal direction. Five arm joints, five constraints (the pointing
direction stays in the arm's vertical plane by construction), solved on a scratch ``MjData``."""

from __future__ import annotations

import mujoco
import numpy as np

from so101_lsim.scene import ARM_JOINTS, TIP_SITE


def top_down_rotation(yaw: float) -> np.ndarray:
    """Site frame with x (out of the gripper) pointing down and z (jaw closing axis) at ``yaw``."""
    x = np.array([0.0, 0.0, -1.0])
    z = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    return np.stack([x, np.cross(z, x), z], axis=1)


def jaw_yaw_for(cube_yaw: float, pan_angle: float) -> float:
    """Of the four jaw directions that square up with the cube's faces, the one needing least wrist roll
    (with the wrist unrolled the jaws close along the arm's radial direction)."""
    cands = cube_yaw + np.arange(-4, 5) * np.pi / 2
    return float(cands[np.argmin(np.abs(np.angle(np.exp(1j * (cands - pan_angle)))))])


class TopDownIK:
    def __init__(self, model: mujoco.MjModel, damping: float = 1e-3, rot_weight: float = 0.3):
        self.model = model
        self.data = mujoco.MjData(model)
        self.site = model.site(TIP_SITE).id
        self.qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in ARM_JOINTS])
        self.dofs = np.array([model.jnt_dofadr[model.joint(j).id] for j in ARM_JOINTS])
        self.lo = np.array([model.jnt_range[model.joint(j).id][0] for j in ARM_JOINTS])
        self.hi = np.array([model.jnt_range[model.joint(j).id][1] for j in ARM_JOINTS])
        self.damping = damping
        self.rot_weight = rot_weight
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))

    def error(self, pos: np.ndarray, rot: np.ndarray, w: float) -> np.ndarray:
        R = self.data.site_xmat[self.site].reshape(3, 3)
        e_pos = pos - self.data.site_xpos[self.site]
        e_rot = 0.5 * sum(np.cross(R[:, i], rot[:, i]) for i in range(3))
        return np.concatenate([e_pos, w * e_rot])

    def solve(
        self, pos, yaw: float, q0: np.ndarray, iters: int = 30, tol: float = 1e-4, rot_weight: float | None = None
    ) -> tuple[np.ndarray, float]:
        """Arm joint angles for the pose, starting from ``q0`` (5,). Returns (q, position error in m).
        A smaller ``rot_weight`` lets the gripper tilt to keep the position where straight-down is out of reach."""
        w = self.rot_weight if rot_weight is None else rot_weight
        rot = top_down_rotation(yaw)
        q = np.clip(np.asarray(q0, float).copy(), self.lo, self.hi)
        for _ in range(iters):
            self.data.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            e = self.error(np.asarray(pos, float), rot, w)
            if np.linalg.norm(e) < tol:
                break
            mujoco.mj_jacSite(self.model, self.data, self.jacp, self.jacr, self.site)
            J = np.concatenate([self.jacp[:, self.dofs], w * self.jacr[:, self.dofs]])
            dq = J.T @ np.linalg.solve(J @ J.T + self.damping * np.eye(6), e)
            q = np.clip(q + dq, self.lo, self.hi)
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        return q, float(np.linalg.norm(np.asarray(pos, float) - self.data.site_xpos[self.site]))
