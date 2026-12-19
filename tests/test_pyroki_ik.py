"""PyRoki collision-aware IK (pyroki_ik.py). Skipped when pyroki/JAX are not installed in this environment."""

import mujoco
import numpy as np
import pytest

pytest.importorskip("pyroki")

from so101_adapter import Pose5D, So101Twin  # noqa: E402
from so101_adapter.pyroki_ik import So101PyrokiPair  # noqa: E402
from so101_adapter.twin import HOME_Q  # noqa: E402


@pytest.fixture(scope="module")
def setup():
    tw = So101Twin("pick_place")
    yield tw, So101PyrokiPair(tw.model)
    tw.close()


def _collides(tw, joints, arm="left", exempt_m=0.06) -> bool:
    """MuJoCo's exact geometry: does ``arm`` (fingertips excluded) touch the table, the mount or the other arm?"""
    m, d = tw.model, mujoco.MjData(tw.model)
    d.qpos[:] = m.qpos0
    for a, q in joints.items():
        d.qpos[tw.kinematics[a].qpos_ids] = q
    mujoco.mj_forward(m, d)
    tool = d.site_xpos[tw.kinematics[arm].site_id]
    mine = {b for b in range(m.nbody) if m.body(b).name.startswith(arm + "_")}
    theirs = {b for b in range(m.nbody) if m.body(b).name.startswith(("right_" if arm == "left" else "left_"))}
    static = {m.geom(n).id for n in ("table", "mount_post_collision", "mount_head_collision")}
    solid = lambda g: m.geom_contype[g] or m.geom_conaffinity[g]  # noqa: E731
    for g in range(m.ngeom):
        if m.geom_bodyid[g] not in mine or not solid(g) or np.linalg.norm(d.geom_xpos[g] - tool) < exempt_m:
            continue
        for h in range(m.ngeom):
            if (h in static or (m.geom_bodyid[h] in theirs and solid(h))) and \
                    mujoco.mj_geomDistance(m, d, g, h, 0.01, None) < 0.0:
                return True
    return False


def test_fk_matches_twin(setup):
    tw, pair = setup
    rng = np.random.default_rng(0)
    for arm, model in pair.arms.items():
        kin = tw.kinematics[arm]
        for _ in range(30):
            q = rng.uniform(*kin.limits.T)
            (p1, r1), (p2, r2) = kin.fk(q), model.fk(q)
            assert np.linalg.norm(p1 - p2) < 1e-5 and np.abs(r1 - r2).max() < 1e-5


def test_spheres_never_report_more_clearance_than_exists(setup):
    tw, pair = setup
    model, kin = pair.arms["left"], tw.kinematics["left"]
    m, d = tw.model, mujoco.MjData(tw.model)
    post = m.geom("mount_post_collision").id
    arm = {b for b in range(m.nbody) if m.body(b).name.startswith("left_")}
    rng = np.random.default_rng(5)
    checked = 0
    for _ in range(80):
        q = rng.uniform(*kin.limits.T)
        d.qpos[:] = m.qpos0
        d.qpos[kin.qpos_ids] = q
        mujoco.mj_forward(m, d)
        tool = d.site_xpos[kin.site_id]
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in arm and (m.geom_contype[g] or m.geom_conaffinity[g])
                 and np.linalg.norm(d.geom_xpos[g] - tool) >= 0.06]
        true = min(mujoco.mj_geomDistance(m, d, g, post, 0.3, None) for g in geoms)
        if not 0.0 <= true < 0.1:
            continue
        checked += 1
        from so101_adapter.pyroki_ik import WORLD_MARGIN_M
        spheres = model.collision_report(q, model.world()).by_kind["mount"] + WORLD_MARGIN_M
        assert spheres <= true + 1e-4, (true, spheres)
    assert checked >= 10


def test_solutions_are_collision_free(setup):
    tw, pair = setup
    kin = tw.kinematics["left"]
    joints = {"left": HOME_Q, "right": HOME_Q}
    rng = np.random.default_rng(1)
    solved = tried = 0
    while tried < 12:
        q = rng.uniform(*kin.limits.T)
        if kin.fk(q)[0][2] < 0.02 or _collides(tw, {"left": q, "right": HOME_Q}):
            continue
        tried += 1
        res = pair.solve("left", kin.fk5(q), joints)
        if res.ok:
            solved += 1
            assert not _collides(tw, {"left": res.q, "right": HOME_Q})
    assert solved >= 6


def test_refuses_a_target_the_other_arm_occupies(setup):
    """The right arm's gripper sits over the table centre; the left arm is asked to reach just below it.
    The pose-only solver answers (and MuJoCo shows that answer going through the right arm); PyRoki refuses."""
    tw, pair = setup
    spot = (0.0, 0.0, 0.06)
    right = tw.kinematics["right"].solve(Pose5D(spot, 90.0, None), HOME_Q)
    assert right.ok
    target = Pose5D((spot[0], spot[1], spot[2] - 0.01), 90.0, None)
    plain = tw.kinematics["left"].solve(target, HOME_Q)
    assert plain.ok and _collides(tw, {"left": plain.q, "right": right.q})
    res = pair.solve("left", target, {"left": HOME_Q, "right": right.q})
    assert not res.ok and "other_arm" in res.reason, res.reason


def test_warmup_compiles_before_first_solve(setup):
    """warmup() compiles the clearance checks and the stage-2 solver; the first real calls after it are fast."""
    import time

    import jax.numpy as jnp

    tw, pair = setup
    joints = {"left": HOME_Q.copy(), "right": HOME_Q.copy()}
    pair.warmup(joints)
    arm = pair.arms["left"]
    world = pair.world_for("left", joints)
    t0 = time.perf_counter()
    arm.collision_report(joints["left"], world)
    arm.path_report(joints["left"], joints["left"], world)
    target = Pose5D((-0.05, 0.12, 0.08), 90.0, 30.0)
    rest, args, masks, margins = arm._solve_inputs(target, joints["left"], world, True)
    np.asarray(arm._jit(jnp.asarray(joints["left"]), jnp.asarray(rest), *args, world, masks, margins))
    assert time.perf_counter() - t0 < 1.0          # compiled already (cold: ~5 s)


def test_pyroki_ik_tool_warms_in_background(setup):
    from so101_adapter.tools.ik import PyrokiIK

    tw, _ = setup
    ik = PyrokiIK(tw.model)
    ik.wait_warm(120)
    assert ik._warm is None and ik.warmup_error is None
