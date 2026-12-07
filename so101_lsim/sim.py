"""Pick-and-place episodes at 30 Hz: joint position targets in, camera frames and joint positions out."""

from __future__ import annotations

import mujoco
import numpy as np

from so101_lsim.scene import (
    BIN_CENTER,
    BIN_HALF,
    CAMERAS,
    CUBE_HALF,
    CUBE_X,
    CUBE_Y,
    HOME,
    JOINTS,
    SUBSTEPS,
    TIP_SITE,
    build_model,
)


class PickPlaceSim:
    def __init__(self, width: int = 320, height: int = 240, render: bool = True):
        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        self.qadr = np.array([self.model.jnt_qposadr[self.model.joint(j).id] for j in JOINTS])
        self.cube_qadr = self.model.jnt_qposadr[self.model.joint("cube").id]
        self.cube_body = self.model.body("cube").id
        self.site = self.model.site(TIP_SITE).id
        self.ctrl_lo, self.ctrl_hi = self.model.actuator_ctrlrange.T.copy()
        self.renderer = mujoco.Renderer(self.model, height, width) if render else None
        self.tick = 0

    def reset(self, seed: int) -> None:
        """Robot at home (with a little noise), cube at a random spot and yaw on the table; deterministic per seed."""
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        q = HOME + rng.uniform(-0.05, 0.05, size=6) * np.array([1, 1, 1, 1, 1, 0])
        self.data.qpos[self.qadr] = q
        self.data.ctrl[:] = q
        x, y = rng.uniform(*CUBE_X), rng.uniform(*CUBE_Y)
        yaw = rng.uniform(-np.pi / 4, np.pi / 4)
        self.data.qpos[self.cube_qadr : self.cube_qadr + 7] = [x, y, CUBE_HALF, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(self.model, self.data)
        self.tick = 0

    def step(self, action: np.ndarray) -> None:
        self.data.ctrl[:] = np.clip(action, self.ctrl_lo, self.ctrl_hi)
        mujoco.mj_step(self.model, self.data, nstep=SUBSTEPS)
        self.tick += 1

    def joints(self) -> np.ndarray:
        return self.data.qpos[self.qadr].copy()

    def images(self) -> dict[str, np.ndarray]:
        if self.renderer is None:
            return {}
        out = {}
        for cam in CAMERAS:
            self.renderer.update_scene(self.data, camera=cam)
            out[cam] = self.renderer.render().copy()
        return out

    def cube_pose(self) -> tuple[np.ndarray, float]:
        p = self.data.xpos[self.cube_body].copy()
        w, _, _, z = self.data.xquat[self.cube_body]
        return p, float(2 * np.arctan2(z, w))

    def tip(self) -> np.ndarray:
        return self.data.site_xpos[self.site].copy()

    def in_bin(self) -> bool:
        p, _ = self.cube_pose()
        inside = np.all(np.abs(p[:2] - BIN_CENTER) < BIN_HALF - CUBE_HALF * 0.5)
        return bool(inside and p[2] < 0.05)

    def success(self) -> bool:
        """Cube resting inside the bin and released (fingertips clear of it)."""
        p, _ = self.cube_pose()
        released = float(np.linalg.norm(self.tip() - p)) > 0.03
        resting = float(np.linalg.norm(self.data.qvel[-6:-3])) < 0.05
        return bool(self.in_bin() and released and resting)
