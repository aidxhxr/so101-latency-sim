"""The pick-and-place scene: Menagerie's SO-101 on a table, a 2.5 cm cube and an open bin, two cameras.

The layout loosely mirrors ``lerobot/svla_so101_pickplace`` (a small block goes into a box, seen by a
top-down camera and a side camera, both called ``up`` and ``side`` as in that dataset).
"""

from __future__ import annotations

import mujoco
import numpy as np

from so101_lsim.assets import so101_xml

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
JOINTS = ARM_JOINTS + ["gripper"]
CAMERAS = ["up", "side"]
TIP_SITE = "gripperframe"  # at the fingertips; x points out of the gripper, z is the jaw closing axis

SIM_DT = 1 / 300
CONTROL_HZ = 30
SUBSTEPS = round(1 / (CONTROL_HZ * SIM_DT))

CUBE_HALF = 0.0125
CUBE_X = (0.16, 0.24)  # inside the region where a straight-down grasp is reachable
CUBE_Y = (-0.06, 0.08)
BIN_CENTER = np.array([0.15, -0.19])
BIN_HALF = 0.05  # inner half-width
BIN_WALL_H = 0.02  # wall half-height
BIN_WALL_T = 0.003

HOME = np.array([0.0, -1.0, 0.6, 1.4, 0.0, 0.0])  # tip ~13 cm above the table, gripper closed


def _look_at(pos, target) -> list[float]:
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    f = (target - pos) / np.linalg.norm(target - pos)
    up = np.array([0.0, 0.0, 1.0]) if abs(f[2]) < 0.99 else np.array([1.0, 0.0, 0.0])
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    return [*x, *np.cross(x, f)]


def build_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(so101_xml()))
    spec.option.timestep = SIM_DT
    spec.visual.headlight.ambient = [0.3, 0.3, 0.3]
    spec.visual.headlight.diffuse = [0.3, 0.3, 0.3]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    spec.add_texture(
        name="sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.85, 0.87, 0.9],
        rgb2=[0.55, 0.58, 0.62],
        width=64,
        height=384,
    )
    spec.add_material(name="table", rgba=[0.75, 0.68, 0.56, 1.0])
    w = spec.worldbody
    w.add_light(
        pos=[0.2, 0.0, 1.0],
        dir=[0.0, 0.0, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.45, 0.45, 0.45],
        specular=[0.05, 0.05, 0.05],
    )
    w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.01], material="table")

    cube = w.add_body(name="cube", pos=[0.22, 0.0, CUBE_HALF])
    cube.add_freejoint(name="cube")
    cube.add_geom(
        name="cube",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[CUBE_HALF] * 3,
        rgba=[0.95, 0.35, 0.6, 1.0],
        mass=0.02,
        condim=4,
        friction=[1.0, 0.01, 0.001],
        solref=[0.01, 1.0],
    )

    box = w.add_body(name="bin", pos=[*BIN_CENTER, 0.0])
    L, H, T = BIN_HALF + BIN_WALL_T, BIN_WALL_H, BIN_WALL_T
    for name, pos, size in [
        ("floor", [0, 0, T], [L, L, T]),
        ("wall_px", [L, 0, H], [T, L, H]),
        ("wall_nx", [-L, 0, H], [T, L, H]),
        ("wall_py", [0, L, H], [L, T, H]),
        ("wall_ny", [0, -L, H], [L, T, H]),
    ]:
        box.add_geom(
            name=f"bin_{name}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, rgba=[0.55, 0.75, 0.95, 0.6]
        )

    up, side = [0.17, -0.06, 0.58], [0.52, 0.22, 0.30]
    w.add_camera(name="up", pos=up, xyaxes=_look_at(up, [0.17, -0.06, 0.0]), fovy=50)
    w.add_camera(name="side", pos=side, xyaxes=_look_at(side, [0.16, -0.08, 0.03]), fovy=55)
    return spec


def build_model() -> mujoco.MjModel:
    return build_spec().compile()
