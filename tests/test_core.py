"""Core: 5-DoF kinematics, RGB-only perception, twin control, the reference skill chain. No harness needed."""

import numpy as np
import pytest

from so101_adapter import Pose5D, So101Twin, localize, segment_color
from so101_adapter.kinematics import pose5d_from_any
from so101_adapter.skills import LOOK_Q, look, move_to, pick_and_place


@pytest.fixture(scope="module")
def twin():
    tw = So101Twin("pick_place")
    yield tw
    tw.close()


def test_ik_round_trip(twin):
    twin.reset(seed=0)
    kin = twin.kinematics["left"]
    rng = np.random.default_rng(1)
    lo, hi = kin.limits.T
    solved = total = 0
    while total < 25:
        q = rng.uniform(lo * 0.7, hi * 0.7)
        target = kin.fk5(q)
        if target.position[2] < 0.01 or target.yaw_deg is None:
            continue
        total += 1
        solved += kin.solve(target, q_init=np.full(5, 0.1)).ok
    assert solved >= 23, f"{solved}/{total} IK round trips solved"


def test_ik_reports_unreachable(twin):
    res = twin.kinematics["left"].solve(Pose5D((0.6, 0.6, 0.05), 90.0, 0.0))
    assert not res.ok and "unreachable" in res.reason


def test_six_dof_orientation_out_of_plane_is_refused(twin):
    kin = twin.kinematics["left"]
    pan = kin.pan_axis_xy()
    # Approach horizontal and sideways (perpendicular to the arm's plane): needs a 6th joint.
    target = np.array([pan[0], pan[1] + 0.2, 0.08])
    sideways = np.column_stack([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
    pose, why = pose5d_from_any(target, sideways, pan)
    assert pose is None and "6th joint" in why


def test_rgb_localization_is_millimetre_accurate(twin):
    errors = []
    for seed in range(4):
        twin.reset(seed=seed, placement="wide")
        look(twin)
        truth, _ = twin.object_pose("red cube")
        masks = segment_color(twin.render("overhead"), "red")
        loc = localize([(twin.camera("overhead"), masks[0])], height_m=0.032, expected_size_m=0.032)
        assert loc.ok, loc.reason
        errors.append(np.linalg.norm(loc.position[:2] - truth[:2]))
    assert max(errors) < 0.003, errors


def test_servo_assist_reaches_tolerance(twin):
    twin.reset(seed=0)
    cube, _ = twin.object_pose("red cube")
    result = move_to(twin, "left", Pose5D(tuple(cube + [0, 0, 0.06]), 90.0, 0.0))
    assert result.ok and result.position_error_m < 0.006, result


def test_reference_pick_and_place(twin):
    wins = 0
    for seed in (1, 2, 3):
        twin.reset(seed=seed, placement="wide")
        ok, log = pick_and_place(twin, "red cube", "green disk")
        wins += ok
    assert wins >= 2, f"{wins}/3"


def test_look_posture_is_contact_free(twin):
    twin.reset(seed=0)
    for arm in ("left", "right"):
        twin.move_joints(arm, LOOK_Q[arm], tolerance=0.05)
    names = {(twin.model.geom(c.geom1).name, twin.model.geom(c.geom2).name) for c in twin.data.contact[:twin.data.ncon]}
    assert names <= {("table", "cube_geom"), ("cube_geom", "table")}, names
