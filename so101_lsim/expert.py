"""A scripted pick-and-place expert that reacts to where the cube actually is.

A Cartesian setpoint moves toward the current phase's goal at a bounded speed and is turned into joint
targets by top-down IK every tick. Goals are recomputed from the cube's pose each tick, and a grasp that
comes up empty sends the expert back to re-approach, so demonstrations recorded with perturbed execution
(see ``record``) contain recoveries as well as clean motions. Speeds, heights and pauses are drawn per
episode so the demonstrations are not all identical.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from so101_lsim.ik import TopDownIK, jaw_yaw_for
from so101_lsim.scene import BIN_CENTER, CUBE_HALF, HOME
from so101_lsim.sim import PickPlaceSim

GRIPPER_OPEN = 0.75
GRIPPER_CLOSED = -0.15
FIXED_JAW_OFFSET = 0.007  # cube centre sits this far toward the fixed jaw from the site when grasped


@dataclass
class ExpertStyle:
    speed: float  # m/s of the Cartesian setpoint
    yaw_rate: float  # rad/s
    hover: float  # pre-grasp height above the cube centre
    carry: float  # transport height of the fingertips
    release: float  # fingertip height when opening over the bin
    settle_ticks: int  # pauses after closing and after opening
    joint_speed: float  # rad/s on the way back home

    @staticmethod
    def sample(rng: np.random.Generator) -> ExpertStyle:
        return ExpertStyle(
            speed=rng.uniform(0.08, 0.14),
            yaw_rate=rng.uniform(1.5, 2.5),
            hover=rng.uniform(0.04, 0.06),
            carry=rng.uniform(0.075, 0.09),
            release=rng.uniform(0.06, 0.07),
            settle_ticks=int(rng.integers(6, 12)),
            joint_speed=rng.uniform(0.6, 1.0),
        )


class Expert:
    PHASES = ["approach", "descend", "close", "lift", "transport", "lower", "open", "rise", "retreat", "done"]

    def __init__(self, sim: PickPlaceSim, style: ExpertStyle, dt: float = 1 / 30):
        self.sim = sim
        self.style = style
        self.dt = dt
        self.ik = TopDownIK(sim.model)
        self.phase = "approach"
        self.wait = 0
        self.retries = 0
        self.q = sim.joints()[:5]
        self.p = sim.tip()
        z_axis = sim.data.site_xmat[sim.site].reshape(3, 3)[:, 2]
        self.yaw = float(np.arctan2(z_axis[1], z_axis[0]))  # current jaw direction
        self.gripper = float(sim.joints()[5])

    def _grasp_point(self, cube: np.ndarray, jaw_yaw: float) -> np.ndarray:
        z_axis = np.array([np.cos(jaw_yaw), np.sin(jaw_yaw), 0.0])
        return cube + FIXED_JAW_OFFSET * z_axis

    def _goal(self) -> tuple[np.ndarray, float, float]:
        cube, cube_yaw = self.sim.cube_pose()
        pan = float(np.arctan2(cube[1], cube[0]))
        jaw = jaw_yaw_for(cube_yaw, pan) if self.phase in ("approach", "descend") else self.yaw
        s = self.style
        grasp = self._grasp_point(cube, jaw)
        above_bin = np.array([*BIN_CENTER, s.carry])
        if self.phase == "approach":
            return grasp + [0, 0, s.hover], jaw, GRIPPER_OPEN
        if self.phase == "descend":
            return np.array([grasp[0], grasp[1], CUBE_HALF - 0.002]), jaw, GRIPPER_OPEN
        if self.phase == "close":
            return self.p, self.yaw, GRIPPER_CLOSED
        if self.phase == "lift":
            return np.array([self.p[0], self.p[1], s.carry]), self.yaw, GRIPPER_CLOSED
        if self.phase == "transport":
            return above_bin, float(np.arctan2(BIN_CENTER[1], BIN_CENTER[0])), GRIPPER_CLOSED
        if self.phase == "lower":
            return np.array([*BIN_CENTER, s.release]), self.yaw, GRIPPER_CLOSED
        if self.phase == "open":
            return self.p, self.yaw, GRIPPER_OPEN
        return np.array([self.p[0], self.p[1], s.carry]), self.yaw, GRIPPER_OPEN  # rise

    def _advance(self, reached: bool) -> None:
        cube, _ = self.sim.cube_pose()
        held = cube[2] > CUBE_HALF + 0.015 and np.linalg.norm(self.sim.tip()[:2] - cube[:2]) < 0.03
        ph = self.phase
        if ph in ("close", "open"):
            self.wait += 1
            if self.wait >= self.style.settle_ticks:
                self.wait, self.phase = 0, "lift" if ph == "close" else "rise"
            return
        if ph in ("transport", "lower") and not held:
            self.phase, self.retries = "approach", self.retries + 1  # dropped it
            return
        if not reached:
            return
        if ph == "lift" and not held:
            self.phase, self.retries = "approach", self.retries + 1  # missed the grasp
            return
        nxt = {"approach": "descend", "descend": "close", "lift": "transport", "transport": "lower", "lower": "open"}
        self.phase = nxt.get(ph, "retreat" if ph == "rise" else ph)

    def _go_home(self) -> np.ndarray:
        """Joint-space return to the home pose at a bounded joint speed (the tip cannot reach that pose
        with the gripper pointing down, so this leg skips the IK)."""
        lim = self.style.joint_speed * self.dt
        target = np.concatenate([HOME[:5], [GRIPPER_OPEN]])
        current = np.concatenate([self.q, [self.gripper]])
        step = np.clip(target - current, -lim, lim)
        self.q, self.gripper = self.q + step[:5], float(self.gripper + step[5])
        self.p = self.sim.tip()
        if np.max(np.abs(target - current)) < 0.02:
            self.phase = "done"
        return np.concatenate([self.q, [self.gripper]])

    def act(self) -> np.ndarray:
        """Joint targets (6,) for this tick."""
        if self.phase in ("retreat", "done"):
            return self._go_home()
        goal, yaw, grip = self._goal()
        step = self.style.speed * self.dt
        delta = goal - self.p
        dist = float(np.linalg.norm(delta))
        self.p = goal.copy() if dist <= step else self.p + delta * (step / dist)
        dyaw = float(np.angle(np.exp(1j * (yaw - self.yaw))))
        self.yaw += float(np.clip(dyaw, -self.style.yaw_rate * self.dt, self.style.yaw_rate * self.dt))
        gstep = 3.0 * self.dt
        self.gripper += float(np.clip(grip - self.gripper, -gstep, gstep))
        carrying = self.phase in ("lift", "transport", "lower", "open", "rise")
        self.q, _ = self.ik.solve(self.p, self.yaw, self.q, rot_weight=0.08 if carrying else None)
        reached = dist <= step and abs(dyaw) < 0.05 and np.linalg.norm(self.sim.tip() - self.p) < 0.012
        self._advance(reached)
        return np.concatenate([self.q, [self.gripper]])
