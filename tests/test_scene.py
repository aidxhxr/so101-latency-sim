import mujoco
import numpy as np
import pytest

from so101_lsim.assets import FILES, cache_dir, so101_xml
from so101_lsim.ik import TopDownIK, jaw_yaw_for, top_down_rotation
from so101_lsim.scene import CAMERAS, CUBE_X, CUBE_Y, HOME, JOINTS, SUBSTEPS, build_model
from so101_lsim.sim import PickPlaceSim


def test_model_files_are_pinned_and_present():
    assert "so101.xml" in FILES and all(len(h) == 64 for h in FILES.values())
    assert so101_xml() == cache_dir() / "so101.xml"


def test_scene_has_the_robot_cube_bin_and_cameras():
    m = build_model()
    assert [m.actuator(i).name for i in range(m.nu)] == JOINTS
    assert {m.camera(i).name for i in range(m.ncam)} >= set(CAMERAS)
    assert m.body("cube").id > 0 and m.body("bin").id > 0
    assert SUBSTEPS * m.opt.timestep == pytest.approx(1 / 30)


def test_top_down_rotation_points_down_and_closes_along_yaw():
    R = top_down_rotation(0.3)
    assert np.allclose(R[:, 0], [0, 0, -1])
    assert np.allclose(R[:, 2], [np.cos(0.3), np.sin(0.3), 0])
    assert np.allclose(R.T @ R, np.eye(3)) and np.linalg.det(R) == pytest.approx(1.0)


def test_jaw_yaw_squares_up_with_the_cube_and_stays_near_the_arm_direction():
    for cube_yaw, pan in [(0.1, 0.0), (0.7, -0.4), (-0.7, 0.9)]:
        jaw = jaw_yaw_for(cube_yaw, pan)
        assert np.isclose(np.sin(2 * (jaw - cube_yaw)), 0, atol=1e-9)  # a multiple of 90 degrees apart
        assert abs(np.angle(np.exp(1j * (jaw - pan)))) <= np.pi / 4 + 1e-9


def test_ik_reaches_top_down_poses_over_the_cube_region():
    ik = TopDownIK(build_model())
    for x in CUBE_X:
        for y in CUBE_Y:
            for z in (0.012, 0.06):
                yaw = jaw_yaw_for(0.0, np.arctan2(y, x))
                q, err = ik.solve([x, y, z], yaw, HOME[:5], iters=100)
                R = ik.data.site_xmat[ik.site].reshape(3, 3)
                assert err < 0.002, (x, y, z, err)
                assert R[2, 0] < -0.98  # gripper pointing down


def test_reset_is_deterministic_and_places_the_cube_in_its_region():
    sim = PickPlaceSim(render=False)
    poses = []
    for _ in range(2):
        sim.reset(7)
        poses.append(sim.cube_pose())
    assert np.allclose(poses[0][0], poses[1][0]) and poses[0][1] == poses[1][1]
    p, _ = poses[0]
    assert CUBE_X[0] <= p[0] <= CUBE_X[1] and CUBE_Y[0] <= p[1] <= CUBE_Y[1]
    assert not sim.success()


def test_holding_the_home_pose_keeps_the_arm_still():
    sim = PickPlaceSim(render=False)
    sim.reset(0)
    q0 = sim.joints()
    for _ in range(30):
        sim.step(q0)
    assert np.abs(sim.joints() - q0).max() < 0.02
    assert mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe") == sim.site
