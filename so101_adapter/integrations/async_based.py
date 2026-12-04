"""Async-based runner (harness/Async-based) on the calibrated SO-101 twin, with RGB-only perception.

What changes for the runner: the plain Menagerie scene becomes the calibrated two-arm twin (real camera
lenses, servo dynamics, real joint ranges; the unused arm parks out of view), its privileged SimTracker
becomes a camera tracker, and IK becomes the shared 5-DoF solver. What does not change: the planner,
the tool schema, the executor, the tasks, the logs. Async-based's files are not edited.

    from so101_adapter.integrations.async_based import twin_backend
    with twin_backend(perception="camera"):
        harness.runner.run_episode(cfg)

or from the shell (same flags as `harness`):

    python -m so101_adapter.integrations.async_based run --task pick_place --planner mock

Frames: everything the runner sees stays in its own frame (arm base at the origin, +x forward, +y to
the robot's left, table top z = 0), so PLACES, PAN_AXIS_XY and the profile TCP keep their meaning. Under
the hood the twin's left (or right) arm base sits at (+-0.116, -0.22) facing +y; one rigid transform maps
between the two.
"""

from __future__ import annotations

import math
import sys
from collections import deque
from contextlib import contextmanager

import mujoco
import numpy as np
from PIL import Image

from ..kinematics import ArmKinematics, Pose5D, jaw_yaw_error
from ..perception import localize
from ..skills import LOOK_Q
from ..tasks import custom_task
from ..tools.segment import ColorSegmenter
from ..twin import So101Twin

CAMERA_MAP = {"overhead": "overhead", "scene": "overhead", "wrist_cam": "{arm}_wrist"}


def _harness():
    try:
        import harness.ik as ik
        import harness.perception as perception
        import harness.sim as sim
    except ImportError as exc:
        raise ImportError("Async-based is not importable: install it (uv pip install -e harness/Async-based)") from exc
    return sim, ik, perception


def _profile():
    """Async-based's sim profile (sim_profile.json): robot TCP, colours, object kinds. Read, never copied."""
    from harness.profile import SIM

    return SIM


def _tcp_in_gripper() -> np.ndarray:
    """Async's TCP, in its gripper body's frame (sim_profile.json robot.tcp)."""
    return np.asarray(_profile().robot.tcp.pos, float)


def _rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


# ---------------------------------------------------------------------------------------------------- Sim
_FRAMES: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def _base_frame(arm: str) -> tuple[np.ndarray, np.ndarray]:
    """Rotation and translation of the arm's base in the twin world (table top z = 0), measured once."""
    if arm not in _FRAMES:
        probe = So101Twin("pick_place")
        mujoco.mj_kinematics(probe.model, probe.data)
        base = probe.data.body(f"{arm}_base")
        _FRAMES[arm] = (base.xmat.reshape(3, 3).copy(), np.array([base.xpos[0], base.xpos[1], 0.0]))
        probe.close()
    return _FRAMES[arm]


class TwinSim:
    """Duck-typed stand-in for harness.sim.Sim, backed by So101Twin. Single-threaded, like Sim."""

    def __init__(self, objects, *, arm: str = "left"):
        hsim, _, _ = _harness()
        self._h = hsim
        self.arm = arm
        self.other = "right" if arm == "left" else "left"
        self.objects = {o.name: o for o in objects}
        # Frame: async (arm base at origin, +x forward) -> twin world.
        self._R, self._t = _base_frame(arm)
        self._yaw = math.atan2(self._R[1, 0], self._R[0, 0])
        self.twin = So101Twin(custom_task(f"async:{','.join(self.objects)}", "Async-based task"),
                              control_hz=500, joint_rate_limit=1e3, extra_worldbody=self._props_xml(),
                              hide_builtin_objects=True)
        self.model, self.data = self.twin.model, self.twin.data
        m = self.model
        self._arm_qpos = self.twin.kinematics[arm].qpos_ids
        self._arm_act = np.array([m.actuator(f"{arm}_{j}").id for j in hsim.ARM_JOINTS])
        self._grip_qpos = m.joint(f"{arm}_gripper").qposadr[0]
        self._grip_act = m.actuator(f"{arm}_gripper").id
        self._gripper_body = m.body(f"{arm}_gripper").id
        self.arm_lo, self.arm_hi = self.twin.joint_limits(arm).T
        self._body_of = {name: m.body(name).id for name in self.objects}
        self._fixed = self.twin._fixed_jaw[arm]
        self._moving = self.twin._moving_jaw[arm]
        self._renderers: dict[tuple[int, int], object] = {}

    # ---- frame helpers
    def to_twin(self, p) -> np.ndarray:
        return self._R @ np.asarray(p, float) + self._t

    def to_async(self, p) -> np.ndarray:
        return self._R.T @ (np.asarray(p, float) - self._t)

    def _props_xml(self) -> str:
        """Async's objects as MJCF in the twin world. Every number comes from Async's own ObjectSpec (size, shape,
        and its kind's spec in sim_profile.json: walls, floor, tint, mass/friction) and the profile's colours."""
        colors = _profile().scene.colors
        parts = []
        for o in self.objects.values():
            if o.color not in colors:
                raise ValueError(f"{o.name}: unknown colour {o.color!r}; known: {sorted(colors)}")
            x, y, _ = self.to_twin([o.pos[0], o.pos[1], 0.0])
            yaw = o.yaw + self._yaw
            quat = f"{math.cos(yaw / 2)} 0 0 {math.sin(yaw / 2)}"
            rgba = list(colors[o.color])
            geom = dict(o.spec.get("geom", {}))
            attrs = "".join(f' {k}="{" ".join(map(str, v)) if isinstance(v, (list, tuple)) else v}"'
                            for k, v in geom.items())
            free = "" if o.mocap else f'<freejoint name="{o.name}_free"/>'
            mocap = ' mocap="true"' if o.mocap else ""
            if o.shape == "box":
                hx, hy, hz = (s_ / 2 for s_ in o.size)
                body = (f'<geom name="{o.name}" type="box" size="{hx} {hy} {hz}"{attrs} '
                        f'rgba="{" ".join(map(str, rgba))}"/>')
            elif o.shape == "open_box":
                k = o.spec
                a, b = k.floor_tint
                light = " ".join(f"{a + b * c:.3f}" for c in rgba[:3]) + " 1"
                wall_t, floor_t, wall_h = k.wall_m, k.floor_m, o.size[2]
                ox, oy = o.size[0] / 2 + wall_t, o.size[1] / 2 + wall_t
                h = wall_h / 2
                walls = "".join(
                    f'<geom name="{o.name}_wall{i}" type="box" size="{sx} {sy} {h}" pos="{px} {py} {h}"{attrs} '
                    f'rgba="{" ".join(map(str, rgba))}"/>'
                    for i, (sx, sy, px, py) in enumerate([
                        (wall_t / 2, oy, ox - wall_t / 2, 0), (wall_t / 2, oy, -(ox - wall_t / 2), 0),
                        (ox, wall_t / 2, 0, oy - wall_t / 2), (ox, wall_t / 2, 0, -(oy - wall_t / 2))]))
                body = (f'<geom name="{o.name}_floor" type="box" size="{ox} {oy} {floor_t / 2}" '
                        f'pos="0 0 {floor_t / 2}"{attrs} rgba="{light}"/>{walls}')
            else:
                raise ValueError(f"{o.name}: shape {o.shape!r} is not supported on the twin (box, open_box)")
            parts.append(f'<body name="{o.name}" pos="{x} {y} {o.body_z}" quat="{quat}"{mocap}>{free}{body}</body>')
        return "".join(parts)

    # ---- Sim API
    @property
    def t(self) -> float:
        return float(self.data.time)

    def reset(self, q_arm, grip: float | None = None) -> None:
        grip = self._h.GRIPPER_OPEN if grip is None else grip
        self.twin.reset(seed=0, randomize=False)
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)   # props back to their XML poses (RobotEnv.reset moved only its own cube)
        park = self.twin.kinematics[self.other]
        d.qpos[park.qpos_ids] = LOOK_Q[self.other]
        d.ctrl[self.twin._act[self.other]] = LOOK_Q[self.other]
        d.qpos[self._arm_qpos] = q_arm
        d.ctrl[self._arm_act] = q_arm
        d.qpos[self._grip_qpos] = grip
        d.ctrl[self._grip_act] = grip
        d.qpos[self.twin._grip_joint[self.other]] = d.ctrl[self.twin._grip_act[self.other]] = 0.0
        mujoco.mj_forward(m, d)
        self._q_target = np.asarray(q_arm, float).copy()
        self.twin.reset_servo_assist()

    def set_ctrl(self, q_arm, grip: float) -> None:
        """Joint target (rad) and raw gripper angle (rad), as Sim.set_ctrl. The twin's servo assist turns the
        target into an actuator setpoint at every step (its fitted servos would otherwise sag 5-10 mm)."""
        self._q_target = np.asarray(q_arm, float).copy()
        self.data.ctrl[self._grip_act] = grip

    def step(self, n: int) -> None:
        dt = n * self.model.opt.timestep
        self.data.ctrl[self._arm_act] = self.twin.servo_ctrl(self.arm, self._q_target, dt)
        self.data.ctrl[self.twin._act[self.other]] = self.twin.servo_ctrl(self.other, LOOK_Q[self.other], dt)
        mujoco.mj_step(self.model, self.data, nstep=n)

    def q_arm(self) -> np.ndarray:
        return self.data.qpos[self._arm_qpos].copy()

    def grip(self) -> float:
        return float(self.data.qpos[self._grip_qpos])

    def tcp(self) -> np.ndarray:
        d = self.data
        p = d.xpos[self._gripper_body] + d.xmat[self._gripper_body].reshape(3, 3) @ _tcp_in_gripper()
        return self.to_async(p)

    def body_id(self, name: str) -> int:
        return self._body_of[name]

    def object_pos(self, name: str) -> np.ndarray:
        o = self.objects[name]
        p = self.to_async(self.data.xpos[self._body_of[name]])
        p[2] += o.ref_height - o.body_z            # a box's centre, an open box's floor top (Async's ref point)
        return p

    def point(self, name: str) -> np.ndarray:
        """"@tcp" or an object's reference point (as Sim.point)."""
        return self.tcp() if name == "@tcp" else self.object_pos(name)

    def object_yaw(self, name: str) -> float:
        w, x, y, z = self.object_quat(name)
        return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    def object_quat(self, name: str) -> np.ndarray:
        half = -self._yaw / 2
        return _quat_mul([math.cos(half), 0, 0, math.sin(half)], self.data.xquat[self._body_of[name]])

    def object_vel(self, name: str) -> np.ndarray:
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self._body_of[name], v, 0)
        return self._R.T @ v[3:]

    def set_mocap(self, name: str, xy) -> None:
        mid = self.model.body_mocapid[self._body_of[name]]
        if mid < 0:
            raise ValueError(f"{name} is not a kinematic (mocap) object; it cannot be moved by setting its pose")
        self.data.mocap_pos[mid, :2] = self.to_twin([xy[0], xy[1], 0.0])[:2]

    def push_object(self, name: str, vel_xy) -> None:
        jid = self.model.body_jntadr[self._body_of[name]]
        if jid < 0:
            raise ValueError(f"{name} is not a free object; it cannot be pushed")
        dof = self.model.jnt_dofadr[jid]
        self.data.qvel[dof:dof + 2] = (self._R @ np.array([vel_xy[0], vel_xy[1], 0.0]))[:2]
        self.data.qvel[dof + 3:dof + 6] = 0.0

    def held_object(self) -> str | None:
        d, m = self.data, self.model
        touch: dict[int, set[str]] = {}
        for i in range(d.ncon):
            g1, g2 = int(d.contact[i].geom[0]), int(d.contact[i].geom[1])
            for a, b in ((g1, g2), (g2, g1)):
                side = "fixed" if a in self._fixed else "moving" if a in self._moving else None
                if side:
                    touch.setdefault(int(m.geom_bodyid[b]), set()).add(side)
        for name, bid in self._body_of.items():
            if self.objects[name].graspable and touch.get(bid) == {"fixed", "moving"}:
                return name
        return None

    def render(self, camera: str, width: int, height: int) -> np.ndarray:
        """The twin's calibrated camera (real lens distortion), resized to the requested size."""
        name = CAMERA_MAP.get(camera, camera).format(arm=self.arm)
        rgb = self.twin.render(name)
        if rgb.shape[1] != width or rgb.shape[0] != height:
            rgb = np.asarray(Image.fromarray(rgb).resize((width, height), Image.Resampling.BILINEAR))
        return rgb

    def close(self) -> None:
        self.twin.close()


# ---------------------------------------------------------------------------------------------------- IK
class TwinIK:
    """Drop-in for harness.ik.IKSolver: same solve()/fk()/jaw_yaw(), same IKResult, 5-DoF solver underneath."""

    def __init__(self, sim: TwinSim, pos_tol=0.004, tilt_tol=np.radians(5), yaw_tol=np.radians(8)):
        _, hik, _ = _harness()
        self._h_ik, self.sim = hik, sim
        self.pos_tol, self.tilt_tol, self.yaw_tol = pos_tol, tilt_tol, yaw_tol
        m = sim.model
        site = m.site(f"{sim.arm}_gripperframe").id
        q = m.site_quat[site]
        r_site_in_body = np.zeros(9)
        mujoco.mju_quat2Mat(r_site_in_body, q)
        self._r_site_in_body = r_site_in_body.reshape(3, 3)
        offset_body = _tcp_in_gripper() - m.site_pos[site]
        self.kin = ArmKinematics(m, sim.arm, tool_offset=self._r_site_in_body.T @ offset_body)
        self.lo, self.hi = self.kin.limits.T
        self.m, self.site = m, site

    def fk(self, q) -> tuple[np.ndarray, np.ndarray]:
        """TCP position and gripper-body rotation, in the runner's frame (like IKSolver.fk)."""
        p, r_site = self.kin.fk(q)
        r_body = r_site @ self._r_site_in_body.T
        return self.sim.to_async(p), self.sim._R.T @ r_body

    def jaw_yaw(self, q) -> float:
        _, r = self.fk(q)
        return float(np.arctan2(r[1, 0], r[0, 0]))

    def solve(self, target, yaw: float | None = None, q_init=None, iters: int = 120, closest: bool = True):
        h = self._h_ik
        target = np.asarray(target, float)
        table_clash = target[2] < self.sim._h.TCP_MIN_Z - h.CLEARANCE_SLACK
        goal = target.copy()
        goal[2] = max(goal[2], self.sim._h.TCP_MIN_Z)
        twin_yaw = None if yaw is None else math.degrees(yaw + self.sim._yaw)
        pose = Pose5D(tuple(self.sim.to_twin(goal)), 90.0, twin_yaw)
        tracking = q_init is not None and not closest   # per-tick re-solves: warm start only, stay fast
        res = self.kin.solve(pose, q_init, max_iters=max(iters, 30), random_restarts=0 if tracking else 8,
                             position_tolerance_m=self.pos_tol, angle_tolerance_deg=math.degrees(self.tilt_tol))
        p, r = self.fk(res.q)
        pe = float(np.linalg.norm((target if table_clash else goal) - p))
        tilt = float(np.arccos(np.clip(-r[:, 2] @ np.array([0, 0, -1.0]), -1, 1)))
        ye = 0.0
        if yaw is not None:
            _, r_site = self.kin.fk(res.q)
            e = jaw_yaw_error(r_site[:, 2], r_site[:, 0], math.radians(twin_yaw))
            ye = 0.0 if math.isnan(e) else abs(e)
        ok = pe <= self.pos_tol and tilt <= self.tilt_tol and ye <= self.yaw_tol and not table_clash
        if ok:
            return h.IKResult(True, res.q, target, p, pe, tilt, ye)
        reason = (f"target z={target[2]:.3f} m is below the {self.sim._h.TCP_MIN_Z:.3f} m table clearance for the jaw tips"
                  if table_clash else (res.reason or "outside the 5-DoF reach with the fingers pointing down"))
        return h.IKResult(False, res.q, target, p, pe, tilt, ye, reason=reason, closest=p if closest else None)


# ---------------------------------------------------------------------------------------------------- Tracker
class CameraTracker:
    """RGB-only Tracker: the twin's overhead + wrist cameras, colour masks, silhouette carving.

    No ground truth is read. An object occluded this tick keeps its last track with visible=False
    (the arm hides things from the overhead camera while it works; the wrist camera then helps).
    Smoothing (sliding linear fit -> position + velocity) matches SimTracker's.
    """

    def __init__(self, sim: TwinSim, rate_hz: float = 10.0, window: float = 1.0, still_below: float = 0.003,
                 cameras=("overhead", "wrist"), segmenter=None):
        _, _, hp = _harness()
        self._hp = hp
        self.sim, self.rate_hz, self.window, self.still_below = sim, rate_hz, window, still_below
        self.segmenter = segmenter or ColorSegmenter(min_area=30)   # any toolkit Segmenter (SO101_SEGMENTER)
        self.cameras = tuple("overhead" if c == "overhead" else f"{sim.arm}_wrist" for c in cameras)
        self._hist = {n: deque() for n in sim.objects}
        self._tracks: dict = {}
        self._last = -math.inf
        self.update(sim.t, force=True)

    # Tracker ABC
    def get(self, name: str):
        return self._tracks[name]

    def all(self) -> dict:
        return dict(self._tracks)

    def sightings(self) -> dict:
        return {n: self._hp.Sighting(tr.pos.copy(), tr.vel.copy(), tr.t_seen) for n, tr in self._tracks.items()}

    def reset_history(self, name: str) -> None:
        self._hist[name].clear()

    # How far (log ratio) each footprint side may differ from the true size. Trays are strict: a tray
    # cut by the image edge or the arm shows one or two walls, whose rectangle has the wrong centre.
    SIZE_TOLERANCE = {"box": 0.35, "open_box": 0.15}

    def _candidates(self, cam: str, rgb, spec, height, size):
        camera = self.sim.twin.camera(cam)
        tol = self.SIZE_TOLERANCE[spec.shape]
        found = []
        for m in self.segmenter.segment(rgb, f"{spec.color} {spec.kind}")[:4]:
            mask = m.mask
            loc = localize([(camera, mask)], height_m=height, expected_size_m=size, square=True)
            if not loc.ok:
                continue
            sides = np.log(np.maximum(loc.extents_m[:2], 1e-4) / size)
            if np.all(np.abs(sides) <= tol):   # else: the same-coloured tray/cube, a fragment, a close-up blob
                found.append((float(np.abs(sides).max()), loc))
        return sorted(found, key=lambda f: f[0])

    def _measure(self) -> dict[str, tuple[np.ndarray, float]]:
        """One RGB measurement per visible object. The overhead camera is primary; the wrist camera is the
        fallback, never for the colour in the hand (a held cube seen up close by the wrist camera looks like
        a tray once projected onto the table)."""
        overhead = "overhead"
        wrist = next((c for c in self.cameras if c != overhead), None)
        renders = {overhead: self.sim.twin.render(overhead)}
        out = {}
        held = self.sim.held_object()
        held_color = self.sim.objects[held].color if held else None
        for name, spec in self.sim.objects.items():
            if name == held:
                continue   # in the hand: off the table, the carving's table-plane prior does not hold
            height = float(spec.size[2])                          # box height, or an open box's wall height
            size = float(2 * np.max(spec.footprint_half))         # outer footprint edge
            found = self._candidates(overhead, renders[overhead], spec, height, size)
            if not found and wrist and spec.color != held_color:
                if wrist not in renders:
                    renders[wrist] = self.sim.twin.render(wrist)
                found = self._candidates(wrist, renders[wrist], spec, height, size)
            best = self._associate(name, found)
            if best is not None:
                loc = best[1]
                pos_twin = np.array([loc.position[0], loc.position[1], spec.ref_height])
                yaw = math.radians(loc.yaw_deg or 0.0) - self.sim._yaw
                out[name] = (self.sim.to_async(pos_twin), yaw)
        self._was_held = held
        return out

    # A measurement this far from a live track is another object or a fragment, not a move. Trays only
    # slide (moving_tray, a few cm/s), and their blob merges with a same-coloured cube placed inside.
    GATE_M = {"box": 0.06, "open_box": 0.025}

    def _associate(self, name: str, found):
        """Pick the candidate for ``name``: nearest to its track when it has one, else the best size fit.
        A just-released object may legitimately be anywhere, so it skips the gate once."""
        if not found:
            return None
        track = self._tracks.get(name)
        released = getattr(self, "_was_held", None) == name
        stale = track is not None and getattr(self, "_now", 0.0) - track.t_seen > 3.0
        if track is None or stale or released:   # never seen, hidden for a while, or just let go
            return found[0]
        prev_twin = self.sim.to_twin(track.pos)[:2]
        dists = [float(np.linalg.norm(loc.position[:2] - prev_twin)) for _, loc in found]
        i = int(np.argmin(dists))
        return found[i] if dists[i] <= self.GATE_M[self.sim.objects[name].shape] else None

    def update(self, t: float, force: bool = False) -> None:
        if not force and t - self._last < 1.0 / self.rate_hz:
            return
        self._last = self._now = t
        seen = self._measure()
        for name, spec in self.sim.objects.items():
            prev = self._tracks.get(name)
            if name not in seen:
                if prev is not None:
                    prev.visible = False
                else:   # never seen yet: report at the spec position with visible=False, not a guess
                    self._tracks[name] = self._hp.Track(name, spec.kind, spec.color,
                                                        np.array([spec.pos[0], spec.pos[1], spec.ref_height]),
                                                        spec.yaw, np.zeros(3), -1e9, False)
                continue
            meas, yaw = seen[name]
            yaw = self._hp.fold_yaw(yaw, spec.yaw_period)
            hist = self._hist[name]
            if hist and np.linalg.norm(meas - hist[-1][1]) > 0.01:
                hist.clear()
            hist.append((t, meas))
            while hist and t - hist[0][0] > self.window:
                hist.popleft()
            pos, vel = meas, np.zeros(3)
            if len(hist) >= 5:
                ts = np.array([s[0] for s in hist])
                ps = np.array([s[1] for s in hist])
                tm = ts.mean()
                dts = ts - tm
                if (dts ** 2).sum() > 1e-9:
                    vel = (dts[:, None] * (ps - ps.mean(0))).sum(0) / (dts ** 2).sum()
                    if np.linalg.norm(vel) < self.still_below:
                        vel, pos = np.zeros(3), ps.mean(0)
                    else:
                        pos = ps.mean(0) + vel * (t - tm)
            self._tracks[name] = self._hp.Track(name, spec.kind, spec.color, pos, yaw, vel, t, True)


# ---------------------------------------------------------------------------------------------------- wiring
_SIMS: dict[int, TwinSim] = {}


@contextmanager
def twin_backend(*, arm: str = "left", perception: str = "camera", camera_rate_hz: float = 10.0):
    """Run harness.runner on the twin. perception: "camera" (RGB-only) or "privileged" (SimTracker on the twin)."""
    if perception not in ("camera", "privileged"):
        raise ValueError("perception must be 'camera' or 'privileged'")
    import harness.runner as runner

    saved = (runner.Sim, runner.IKSolver, runner.SimTracker)

    def make_sim(objects):
        sim = TwinSim(objects, arm=arm)
        _SIMS[id(sim.model)] = sim
        return sim

    def make_ik(model, *args, **kwargs):
        return TwinIK(_SIMS[id(model)], *args, **kwargs)

    def make_tracker(sim, noise_std=0.0, dropout=0.0, rng=None, **kwargs):
        if perception == "camera":
            return CameraTracker(sim, rate_hz=camera_rate_hz)
        return saved[2](sim, noise_std, dropout, rng, **kwargs)

    runner.Sim, runner.IKSolver, runner.SimTracker = make_sim, make_ik, make_tracker
    try:
        yield
    finally:
        runner.Sim, runner.IKSolver, runner.SimTracker = saved
        _SIMS.clear()


def main(argv=None) -> int:
    """`harness` CLI on the twin. Extra flags: --twin-arm left|right, --twin-perception camera|privileged."""
    argv = list(sys.argv[1:] if argv is None else argv)
    arm, perception = "left", "camera"
    for flag in ("--twin-arm", "--twin-perception"):
        if flag in argv:
            i = argv.index(flag)
            value = argv[i + 1]
            del argv[i:i + 2]
            if flag == "--twin-arm":
                arm = value
            else:
                perception = value
    import harness.cli as cli

    with twin_backend(arm=arm, perception=perception):
        return cli.main(argv) or 0


if __name__ == "__main__":
    raise SystemExit(main())
