"""Any task, closed loop on the real rig: Claude drives the arms step by step from the live cameras.

No sim scene and no prior dry run: the program/agent acts through a small real-robot API, every motion goes to
the station as chunk rows, and fresh camera frames come back after each step. Works in the station's dry runs
(rows are drawn, nothing moves, frames do not change) and live runs (the person starts them, e-stop box ticked).

Robot API (both frameworks):
  look()                                   -> overhead + both wrist frames, commanded tool poses
  find_color(camera, color)                -> coloured blobs: pixel centroid, box, area
  pixel_to_3d(camera, u, v, height_m)      -> world point where that pixel's ray meets the plane z = height_m
  move_tool(arm, x, y, z, pitch_deg, yaw_deg)  5-DoF target, straight line, checked, executed
  gripper(arm, opening)                    -> 0 closed .. 1 open
  home(arm) / done(summary)
  preview_move(arm, x, y, z, ..., opening) -> move_tool planned and checked, NOT run: clearances + ghost hand image
Safety before every row is sent: 5-DoF IK within the real joint ranges, tool z >= 5 mm, joints <= 30 deg/s, and the
station's own model (rigmodel) keeps >= 15 mm from the other arm and stays out of the table. The station adds its
own IK, speed cap, deadman, Esc/Stop and torque-off.

ASPIRE: Claude calls these as tools (System-2 style, like ASPIRE's real-robot mode), seeing images as it goes.
CaP-X : Claude writes one program against the same functions (CaP-X style); it runs in the no-network sandbox and
        reaches the robot only through a JSON pipe to this process (sandbox_rpc below).
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from ..kinematics import Pose5D, pose5d_from_matrix
from ..perception import COLOR_RANGES, DARK_COLORS, segment_color
from ..twin import HOME_Q, So101Twin

SIDES = ("left", "right")
ROWS_PER_REQUEST, MAX_ROWS = 30, 200
DT = 0.05                       # station rows: 20 Hz
# pitch_deg is a preference, not a requirement: a move refused at the asked pitch tries the nearest other pitches
# (5-deg steps, 90 .. 0) and uses the first that passes every check (12-03 18:04: a towel fold refused 16 of 32
# moves that pitch ~50 reached; before, only pitch 90 fell back, and only to 75/60/45).
PITCH_STEP_DEG = 5.0
MAX_SEQUENCE_STEPS = 12
# After a motion the measured tool point is compared with the commanded one (both through the station's own arm model).
# 2026-12-04 16:20: the station's IK found rows unreachable and silently HELD the arm, while every reply said "done"
# and Claude planned on from where it thought the arm was. A miss past REACH_FAIL_M is reported as not reached.
REACH_NOTE_M, REACH_FAIL_M = 0.012, 0.030     # move_sequence: motions planned + checked together, then run back to back
AUTO_TILT_PITCHES = (75.0, 60.0, 45.0)      # kept for callers/tests that import it
MIN_TOOL_Z = 0.004          # tool point >= 4 mm (the station's TCP sits ~1.5 mm lower); the table check does the rest
# Arm to arm: the arms may come close and even touch, but never hit each other fast. Within SLOW_ZONE_M of each other
# a motion is slowed so they close in no faster than CONTACT_SPEED_M_S at contact, rising linearly to FREE_SPEED_M_S
# at SLOW_ZONE_M. Only pushing one into the other is refused: the model's convex-hull shapes are slightly bigger than
# the real parts, so an overlap up to PENETRATION_TOL_M in the model counts as touching.
SLOW_ZONE_M, CONTACT_SPEED_M_S, FREE_SPEED_M_S, PENETRATION_TOL_M = 0.04, 0.01, 0.15, 0.003
# Table margins on the station's collision model with the active gripper's jaws (gripper.py: the blades' hulls replace the stock
# jaws; the blade ends sit ~6.3 mm below the tool point, as the stock tips did), fingers and the rest of the hand
# checked separately.
# 12-03 18:10, loosened (they refused closing the gripper on a towel at 1.2 mm, and tilted grasps "0.3 mm into the
# table"): the Fin-Ray tips are soft TPU and the model's hulls are slightly bigger than the real parts, so the
# fingertips may reach 2 mm into the model's table (moves and gripper sweeps); the rigid hand/arm keeps 4 mm.
# 12-03 18:16, removed at the user's request: the fingertip-to-table check refused closes at grasp heights the moves
# had just reached ("can't do anything related to the floor"). The soft Fin-Ray tips may touch the table; only the
# rigid hand/arm keeps MIN_HAND_TABLE_M.
MIN_FINGERS_TABLE_M, MIN_HAND_TABLE_M = -math.inf, 0.004
MIN_FINGERS_TABLE_GRIP_M = -math.inf
# A goal slightly beyond reach goes to the closest reachable point instead of being refused (result says how short).
REACH_SHORT_OK_M = 0.02
# plan_grasp: the wrist scan of benchmarks/grasp_eval.py (hover offsets around the object, centre last) and the vision
# server (Depth Anything 3 + Contact-GraspNet in .venv-vision, so101_adapter/realrun/vision_server.py).
GRASP_SCAN_OFFSETS = ((0.03, 0.0), (0.0, 0.03), (-0.03, 0.0), (0.0, -0.03), (0.0, 0.0))
GRASP_SCAN_HEIGHT_M = 0.085     # Fin-Ray hands: fingers-down tops out at ~9 cm (12-03)
VISION_URL = os.environ.get("SO101_VISION_URL", "http://127.0.0.1:8107")
# move_tool(tip="moving"): the motorized jaw is a little shorter than the fixed one (user, 12-03; the model has it
# ~0.7 mm shorter when closed). Extra shortness the model misses (m), measured on the real jaws: 0 until measured.
MOVING_TIP_EXTRA_SHORT_M = 0.0
# Gripper body frame -> tool frame (columns approach, y, jaw): constant, read off the IK model and the station model.
GRIPPER_TO_TOOL = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
# An arm hitting itself (12-03): links two or more joints apart may not overlap by more than PENETRATION_TOL_M in the
# model (its hulls are slightly bigger than the parts), and a move never makes an existing overlap deeper.
SELF_LINK = {"shoulder": 1, "upper_arm": 2, "lower_arm": 3, "wrist": 4, "gripper": 5, "camera_mount": 5,
             "moving_jaw_so101_v1": 5}
MAX_AUTO_LIFT_M = 0.012     # a move whose fingertips would dig into the table aims up to this much higher instead
GRIP_SWEEP_STEP = 0.025         # gripper sweeps are checked every 2.5 grip units (deepest jaw point ~15 units)
CAMS = ("overhead", "left_wrist", "right_wrist")
# Start pose of every run (and home): the right arm as the user set it by hand on 2026-12-01 (torque off, read from
# the station's joint history at 23:02): fingers 20 deg forward of straight down, wrist camera 48 mm to the RIGHT of
# the gripper. The left arm is its mirror (pan negated; roll -37 puts its camera 45 mm to the LEFT). Joint degrees in
# the station's units (= the twin's). Arms 14 cm apart, 32 mm above the table.
START_Q_DEG = {"right": (-4.8, -38.8, 50.3, 58.3, -139.6), "left": (4.8, -38.8, 50.3, 58.3, -37.0)}
# Wrist roll that keeps each wrist camera on the arm's outer side with the fingers down (twin, station start pose:
# left -2.8 -> camera 54 mm to -x; right -150 -> 53 mm to +x). move_tool prefers the jaw flip nearest these.
CAMERA_OUT_ROLL_DEG = {"left": -2.8, "right": -150.0}
# Both arms are built the same ("two left arms"): each wrist camera sits on the same side of its gripper, so only the
# wrist roll decides whether it faces the other arm. With the fingers down the camera is on the outer side for
# roll within 90 deg of these (left camera furthest out at -4.8, right at -171.8; twin). The right wrist must stay
# inside -157 deg: near +-180 the station's IK flips branches (2026-12-01 22:47 run: targets jumped -186 -> -52 deg,
# the servo could not follow, joint fault).
CAMERA_SIDE_CENTER_DEG = {"left": -4.8, "right": -171.8}
# When the other gripper is this close, a jaw yaw whose wrist flip would turn the camera toward it is changed by up
# to YAW_GIVE_DEG (enough for the camera to stay outside; round things like pens and caps grip the same).
NEAR_OTHER_M, YAW_GIVE_DEG = 0.20, 35.0
# Wrist-roll range the bridge plans in (deg). Each wrist servo's reading wraps one full turn at the end of its
# calibrated range (right: -268.8 / +91.2; left: -163.4 / +196.6 since its offset moved +90 deg on 2026-12-02, the
# Fin-Ray jaw remounted a screw position round): an arm resting near there reads +90 one moment and -267 the next, and
# on torque-on the servo spins the long way round (2026-12-01 23:43: right wrist, ~260 deg, station fault). Stay well
# inside, away from that point at both ends.
WRIST_ROLL_PLAN_DEG = {"left": (-135.0, 75.0), "right": (-157.2, 60.0)}


class RunAborted(RuntimeError):
    pass


# After a motion, images must come from after it. This used to be a fixed sleep (0.3-0.5 s). Now: wait until each
# camera has delivered FRESH_FRAMES new frames since the motion finished (the first may have been exposed or in
# flight while the arm was still moving), and at least a short floor for the servos to settle; the old sleep is the
# cap, so it is never slower than before. Frames are compared by identity, not timestamp: the station's grabber
# stamps time.monotonic(), the twin's and the tests' time.time().
FRESH_FRAMES = 2
FRESH_FLOOR_S = 0.1


def wait_fresh_frames(grabber, cams=None, *, cap_s: float = 0.3, floor_s: float = FRESH_FLOOR_S,
                      frames: int = FRESH_FRAMES) -> float:
    """Block until every camera in ``cams`` (default: all the grabber has) shows ``frames`` new frames and
    ``floor_s`` has passed, or ``cap_s`` has passed. Returns the seconds waited."""
    t0 = time.monotonic()
    latest = grabber.latest
    cams = [c for c in (cams or list(latest)) if c in latest]
    last = {c: latest.get(c) for c in cams}
    seen = dict.fromkeys(cams, 0)
    while True:
        for c in cams:
            item = latest.get(c)
            if item is not last[c]:
                last[c], seen[c] = item, seen[c] + 1
        waited = time.monotonic() - t0
        if waited >= cap_s or (waited >= floor_s and all(n >= frames for n in seen.values())):
            return waited
        time.sleep(0.01)


SAM3_URL = os.environ.get("SO101_SAM3_URL", "http://127.0.0.1:8115")   # realrun/sam3_server.py (.venv-sam3)
_SAM3 = None


def _sam3():
    global _SAM3
    if _SAM3 is None:
        from ..tools.segment import Sam3Segmenter
        _SAM3 = Sam3Segmenter(SAM3_URL, timeout_s=60.0, max_results=5)
    return _SAM3


def _vision_call(path: str, arrays: dict) -> dict:
    """POST arrays (npz) to the vision server, return its npz reply as a dict; raises with its error text."""
    import urllib.error
    import urllib.request

    buf = io.BytesIO()
    np.savez(buf, **arrays)
    req = urllib.request.Request(VISION_URL + path, data=buf.getvalue(), method="POST",
                                 headers={"Content-Type": "application/octet-stream"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"vision server {path}: {e.read().decode(errors='replace')[:300]}") from None
    except OSError as e:
        raise RuntimeError(f"vision server not reachable at {VISION_URL} ({e}); start it with "
                           "scripts/start_vision.sh") from None
    z = np.load(io.BytesIO(data), allow_pickle=False)
    return {k: z[k] for k in z.files}


def _solve_default(kin, name: str, fallback):
    """A default of kin.solve's keyword (its IK tolerance), read from the solver itself."""
    import inspect

    key = (type(kin), name)
    if key not in _SOLVE_DEFAULTS:
        p = inspect.signature(type(kin).solve).parameters.get(name)
        _SOLVE_DEFAULTS[key] = fallback if p is None or p.default is inspect.Parameter.empty else p.default
    return _SOLVE_DEFAULTS[key]


_SOLVE_DEFAULTS: dict = {}


class RealExecutor:
    """Commanded state of both arms + the queue of rows the station has not executed yet."""

    def __init__(self, rig, grabber, *, max_deg_s: float = 30.0, start_q=None, enabled=SIDES, start_deg=None,
                 start_grip=None):
        """``rig``: a RigModel used ONLY by this executor (the agent thread): FK of every row and clearance checks
        are computed at planning time, so answering the station is a lookup. ``enabled``: arms the station run
        moves (the page's `arms`); motions of other arms are refused, not faked. ``start_deg``: the start pose
        recorded by hand on the station ({side: 5 joint degrees}; default START_Q_DEG); ``start_grip``: the
        grippers there (0..1; default open). ``start_q`` is where the station leaves the arms before the first row."""
        from harness.real.rigmodel import rot6

        self.rig, self.grabber, self.max_deg_s, self.enabled = rig, grabber, max_deg_s, tuple(enabled)
        self._rot6 = rot6
        self.twin = So101Twin("pick_place")            # kinematics + calibrated camera models (shared with station)
        from .gripper import twin_tool_offset

        for s in SIDES:      # IK point: the active gripper profile's twin tool point
            self.twin.kinematics[s].tool_offset = twin_tool_offset(self.twin, s)
        self.q = {s: np.asarray((start_q or {}).get(s, HOME_Q), float).copy() for s in SIDES}
        self.start_deg = {s: tuple(float(v) for v in (start_deg or START_Q_DEG)[s][:5]) for s in SIDES}
        m = self.twin.model
        for s in SIDES:   # plan only well away from the wrist encoder's wrap point; a recorded start roll outside that
            lo, hi = WRIST_ROLL_PLAN_DEG[s]   # band (the station allows the right one down to -175) widens it, so the
            r0 = self.start_deg[s][4]         # twin (and its wrist camera model) sits where the real wrist is
            m.jnt_range[m.joint(f"{s}_wrist_roll").id] = np.radians((min(lo, r0 - 0.5), max(hi, r0 + 0.5)))
        self.camera_out_roll = {s: math.radians(CAMERA_OUT_ROLL_DEG[s]) for s in SIDES}
        self.g = {s: float(np.clip((start_grip or {}).get(s, 1.0), 0.0, 1.0)) for s in SIDES}
        # Grasp-source experiment (task prefix "#pg", bridge._start): when set, a gripper close is refused unless the
        # arm's tool point is at a grasp the latest plan_grasp returned for that arm (GRASP_GATE_M).
        self.require_plan_grasp = False
        self.planned_grasps: dict[str, list[dict]] = {s: [] for s in SIDES}
        self.grasp_gate_log: list[dict] = []
        if hasattr(self.rig, "set_box"):               # older station model: park its default box (any task)
            self.rig.set_box((5.0, 5.0, 0.0), 0.0)
        elif hasattr(self.rig, "hide_objects"):        # current one: object slots start hidden
            self.rig.hide_objects()
        m = self.rig.m
        # each arm's shapes for arm-to-arm distance: its collision shapes plus the wrist camera's lens and circuit
        # board, which the model draws but does not mark as colliding (they hang ~12 mm below the camera box)
        self._arm_geoms = {s: list(self.rig.arm[s]["collide"]) + [
            g for g in range(m.ngeom) if (m.geom(g).name or "") in (f"{s}_wrist_camera_lens", f"{s}_wrist_camera_pcb")]
            for s in SIDES}
        # each arm against ITSELF: shape pairs on links at least two joints apart (gripper vs forearm, wrist vs upper
        # arm, ...); neighbouring links touch at their joints by design and are not checked.
        self._self_pairs, self._self_now = {}, {}
        for s in SIDES:
            gs = [(g, SELF_LINK.get(m.body(int(m.geom_bodyid[g])).name[len(s) + 1:])) for g in self._arm_geoms[s]]
            pairs = [(a, b) for i, (a, la) in enumerate(gs) for b, lb in gs[i + 1:]
                     if la is not None and lb is not None and abs(la - lb) >= 2]
            self._self_pairs[s] = (np.array([p[0] for p in pairs], int), np.array([p[1] for p in pairs], int))
        self.queue: deque = deque()
        self.cv = threading.Condition()
        self.enqueued = self.consumed = self._inflight = 0
        self.aborted: str | None = None
        self.log: list[dict] = []
        self.measured: dict = {}
        self._mseq = 0                               # bumped by every station reading
        self._hold = self._pose_row({s: self.q[s] for s in SIDES}, dict(self.g))
        # The last row the station ACCEPTED (q, g, pose): where the arm really is if the station refuses an answer.
        self._accepted_last = ({s: self.q[s].copy() for s in SIDES}, dict(self.g), self._hold)
        self._pending_last = None
        self._rejected_upto, self._rejected_msg = -1, ""
        # pipeline=True (programs): motions are queued back to back and return at once; anything that looks at the
        # world (images, measurements, done) first waits for the queued motion to finish. False (tool steps): every
        # motion waits until the station has run it.
        self.pipeline = False

    def start_q(self, arm: str) -> np.ndarray:
        return np.radians(self.start_deg[arm])

    def safe_start(self) -> list[str]:
        """First motion of every run: the enabled arms, together, to the start pose (the one recorded on the
        station, else START_Q_DEG: wrist cameras on the outer sides). Queued without waiting, so it runs while Claude writes its first program; later motions
        queue behind it."""
        arms = [a for a in self.enabled if np.max(np.abs(self.start_q(a) - self.q[a])) > math.radians(2)]
        if not arms:
            return []
        steps = max(1, max(math.ceil(np.degrees(np.max(np.abs(self.start_q(a) - self.q[a]))) / (self.max_deg_s * DT))
                           for a in arms))
        q0 = {s: self.q[s].copy() for s in SIDES}
        rows = []
        for k in range(1, steps + 1):
            q = {s: q0[s].copy() for s in SIDES}
            for a in arms:
                q[a] = q0[a] + (self.start_q(a) - q0[a]) * k / steps
            rows.append((q, dict(self.g)))
        pipeline, self.pipeline = self.pipeline, True
        try:
            return [self._commit(tuple(arms), rows, f"start pose {' + '.join(arms)} (wrist cameras on the outer sides)")]
        finally:
            self.pipeline = pipeline

    # -------------------------------------------------------------------------------- station side
    def _pose_row(self, qd: dict, gd: dict) -> dict:
        """The station's hand pose for one row (station model FK), computed once when the row is planned."""
        row = {}
        for s in SIDES:
            xyz, R = self.rig.fk(s, qd[s])
            row[s] = (np.round(xyz, 5).tolist(), np.round(self._rot6(R), 5).tolist(), round(float(gd[s]), 4))
        return row

    def on_request(self, state: dict | None = None) -> list[dict]:
        """Pose rows for the station's next request (poll thread): a slice of precomputed rows, no maths."""
        if state:
            self._measure(state)
        with self.cv:
            self.consumed += self._inflight          # the station ran rows 0..29 of the last answer
            self._inflight = 0
            self.cv.notify_all()
            rows = [r[2] for r in list(self.queue)[:MAX_ROWS]]
            if rows:
                self._inflight = min(ROWS_PER_REQUEST, len(self.queue))
                for _ in range(self._inflight):
                    self._pending_last = self.queue.popleft()
            else:
                rows = [self._hold] * ROWS_PER_REQUEST
            while len(rows) < ROWS_PER_REQUEST:
                rows.append(rows[-1])
        return rows

    def accepted(self) -> None:
        """The station took the last answer (HTTP 200): its rows are where the arm goes."""
        with self.cv:
            if self._pending_last is not None:
                self._accepted_last = self._pending_last
                self._pending_last = None

    def reject(self, msg: str) -> None:
        """The station refused the last answer: drop every queued row, go back to the last accepted row (so the hold
        rows are ones it takes), and fail whatever motion was waiting with the station's reason."""
        with self.cv:
            self.queue.clear()
            self._inflight = 0
            self._pending_last = None
            qd, gd, pose = self._accepted_last
            for s in SIDES:
                self.q[s] = np.asarray(qd[s]).copy()
            self.g, self._hold = dict(gd), pose
            self._rejected_upto, self._rejected_msg = self.enqueued, msg
            self.consumed = self.enqueued
            self.cv.notify_all()

    def _measure(self, state: dict) -> None:
        """Measured hand poses (base frame) and grippers from the station's request, for look()."""
        out = {}
        for s in SIDES:
            try:
                out[s] = {"grip": round(float(state[f"state.{s}_grip"][0]), 3), "xyz_base": state[f"state.{s}_eef_xyz"]}
            except (KeyError, TypeError, IndexError):
                continue
        with self.cv:
            self.measured = out
            self._mseq += 1
            self.cv.notify_all()

    def fresh_measurement(self, timeout: float = 2.0) -> dict:
        """Drain the queued motion, then wait for a station reading taken after it."""
        self.drain()
        end = time.monotonic() + timeout
        with self.cv:
            seq = self._mseq
            while self._mseq <= seq and time.monotonic() < end:
                self.cv.wait(timeout=max(0.0, end - time.monotonic()))
            return dict(self.measured)

    def abort(self, why: str) -> None:
        with self.cv:
            self.aborted = why
            self.cv.notify_all()

    # -------------------------------------------------------------------------------- planning side
    def _hold_row(self):
        return ({s: self.q[s].copy() for s in SIDES}, dict(self.g))

    def _enqueue(self, rows: list) -> int:
        with self.cv:
            for r in rows:
                self.queue.append(r)
            self.enqueued += len(rows)
            return self.enqueued

    def _wait(self, target: int, timeout: float = 120.0) -> None:
        end = time.monotonic() + timeout
        with self.cv:
            while self.consumed < target:
                if self.aborted:
                    raise RunAborted(self.aborted)
                if not self.cv.wait(timeout=max(0.0, end - time.monotonic())) and time.monotonic() >= end:
                    raise RunAborted("the station stopped asking for rows (run ended?)")
            if self._rejected_upto >= target:
                raise ValueError(f"REFUSED by the station: {self._rejected_msg}. That motion was dropped; the arm "
                                 f"stopped where it was (look() to see).")

    def _table_gaps(self, side: str) -> tuple[float, float]:
        """(fingers, rest of the hand/arm) distance to the table for the rig's current state (station model)."""
        import mujoco

        m, d = self.rig.m, self.rig.d
        # Everything on the gripper and moving-jaw bodies counts as fingers: the gripper's main collision mesh
        # includes the fixed jaw's tip. Wrist, camera mount and links keep the larger margin.
        jaw_bodies = {m.body(f"{side}_gripper").id, m.body(f"{side}_moving_jaw_so101_v1").id}
        fingers = set(self.rig.arm[side]["fingers"]) | {g for g in self.rig.arm[side]["collide"]
                                                        if int(m.geom_bodyid[g]) in jaw_bodies}
        ft = np.zeros(6)
        gaps = [0.05, 0.05]
        for g in self.rig.arm[side]["collide"]:
            dist = mujoco.mj_geomDistance(m, d, g, self.rig.table_geom, 0.05, ft)
            k = 0 if g in fingers else 1
            gaps[k] = min(gaps[k], dist)
        return gaps[0], gaps[1]

    def _self_gap(self, side: str) -> tuple[float, str]:
        """Closest approach (m, negative = overlap) between non-neighbouring links of one arm, for the rig's current
        (forward-computed) state, and which links."""
        import mujoco

        m, d = self.rig.m, self.rig.d
        a, b = self._self_pairs[side]
        if not len(a):
            return 1.0, ""
        reach = 0.02
        lo = np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b], axis=1) - m.geom_rbound[a] - m.geom_rbound[b]
        best, which, ft = reach, "", np.zeros(6)
        for i in np.nonzero(lo < reach)[0]:
            dist = mujoco.mj_geomDistance(m, d, int(a[i]), int(b[i]), reach, ft)
            if dist < best:
                best = dist
                which = (f"{m.body(int(m.geom_bodyid[a[i]])).name[len(side) + 1:]} and "
                         f"{m.body(int(m.geom_bodyid[b[i]])).name[len(side) + 1:]}").replace("_so101_v1", "")
        return float(best), which

    def _check_state(self, qd: dict, gd: dict, gripping: bool = False) -> str | None:
        import mujoco

        for s in SIDES:
            self.rig.set_q(s, qd[s], gd[s] * 100.0)
        mujoco.mj_forward(self.rig.m, self.rig.d)
        for s in SIDES:                                     # arm to arm is handled by _soften (speed, not distance)
            fingers, hand = self._table_gaps(s)
            floor = MIN_FINGERS_TABLE_GRIP_M if gripping else MIN_FINGERS_TABLE_M
            if fingers < floor:
                return (f"{s} fingertips would {'press ' + format(-fingers * 1000, '.1f') + ' mm into' if fingers < 0 else 'come ' + format(fingers * 1000, '.1f') + ' mm from'} "
                        f"the table (limit {floor * 1000:.1f} mm; the jaws reach ~5-7 mm below the tool point): aim higher")
            if hand < MIN_HAND_TABLE_M:
                return f"{s} hand/arm would come {hand * 1000:.0f} mm from the table (min {MIN_HAND_TABLE_M * 1000:.0f} mm)"
            gap, which = self._self_gap(s)
            if gap < -PENETRATION_TOL_M and gap < self._self_now.get(s, 1.0) - 1e-4:
                return f"the {s} arm would hit itself ({which} {-gap * 1000:.0f} mm into each other): choose another pose"
        return None

    def _gap(self, qd: dict, gd: dict) -> float:
        """Shortest distance (m) between the two arms (station model; negative = overlap)."""
        import mujoco

        for s in SIDES:
            self.rig.set_q(s, qd[s], gd[s] * 100.0)
        m, d = self.rig.m, self.rig.d
        mujoco.mj_kinematics(m, d)
        a, b = self._arm_geoms["left"], self._arm_geoms["right"]
        distmax = SLOW_ZONE_M + 0.02
        # bounding spheres first: only pairs that could be within distmax get the exact distance
        lo = (np.linalg.norm(d.geom_xpos[a][:, None] - d.geom_xpos[b][None], axis=2)
              - m.geom_rbound[a][:, None] - m.geom_rbound[b][None])
        ia, ib = np.nonzero(lo < distmax)
        best, ft = distmax, np.zeros(6)
        for i, j in zip(ia, ib):
            best = min(best, mujoco.mj_geomDistance(m, d, a[i], b[j], distmax, ft))
        return float(best)

    def _soften(self, rows: list) -> tuple[list, str | None, float, str]:
        """Arm-to-arm rule on every row: near the other arm, split steps that close the gap too fast into slower
        ones; where the arms would push into each other, stop at the last touching row. Returns (rows, refusal or
        None, seconds added, note when it stopped short). Refused only if it cannot move at all."""
        if not rows:
            return rows, None, 0.0, ""
        pq, pg = {s: self.q[s].copy() for s in SIDES}, dict(self.g)
        pgap = self._gap(pq, pg)
        out, added = [], 0
        for i, (qd, gd) in enumerate(rows):
            gap = self._gap(qd, gd)
            if gap < -PENETRATION_TOL_M:
                if i == 0:
                    return rows, (f"the arms are touching and this move pushes further in ({-gap * 1000:.0f} mm "
                                  f"overlap in the model): move the other arm aside first"), 0.0, ""
                return out, None, added * DT, (f"; stopped where the arms touch ({(len(rows) - i) * DT:.1f} s of the "
                                               f"move left undone: going further would push into the other arm)")
            closing = (pgap - gap) / DT
            near = min(gap, pgap)
            if closing > 0 and near < SLOW_ZONE_M:
                allowed = CONTACT_SPEED_M_S + max(near, 0.0) / SLOW_ZONE_M * (FREE_SPEED_M_S - CONTACT_SPEED_M_S)
                n = math.ceil(closing / allowed)
                for k in range(1, n):                      # n-1 extra rows in between: the step takes n x DT
                    t = k / n
                    out.append(({s: pq[s] + (qd[s] - pq[s]) * t for s in SIDES},
                                {s: pg[s] + (gd[s] - pg[s]) * t for s in SIDES}))
                    added += 1
            out.append((qd, gd))
            pq, pg, pgap = qd, gd, gap
        return out, None, added * DT, ""

    def _clear(self, rows: list) -> str | None:
        """None if every row keeps clear of the other arm and the table (station model), else the reason.
        Motion rows are sampled (every 3rd + the last); every gripper change is checked over its whole sweep."""
        import mujoco

        for s in SIDES:                                     # how the arms are now: a move may not deepen an overlap
            self.rig.set_q(s, self.q[s], self.g[s] * 100.0)
        mujoco.mj_forward(self.rig.m, self.rig.d)
        self._self_now = {s: self._self_gap(s)[0] for s in SIDES}
        prev_g = dict(self.g)
        for i, (qd, gd) in enumerate(rows):
            changing = [s for s in SIDES if abs(gd[s] - prev_g[s]) > 1e-9]
            if changing:
                for s in changing:                          # the jaw sweeps through every grip in between
                    n = max(1, int(math.ceil(abs(gd[s] - prev_g[s]) / GRIP_SWEEP_STEP)))
                    for k in range(1, n + 1):
                        g = dict(prev_g)
                        g[s] = prev_g[s] + (gd[s] - prev_g[s]) * k / n
                        why = self._check_state(qd, g, gripping=True)
                        if why:
                            return why
            elif i % 3 == 0 or i == len(rows) - 1:
                why = self._check_state(qd, gd)
                if why:
                    return why
            prev_g = dict(gd)
        return None

    def _joint_rows(self, arm: str, waypoints: list[np.ndarray]) -> list:
        """Time-parametrise joint waypoints at <= max_deg_s, the other arm holding still."""
        rows, prev = [], self.q[arm].copy()
        for wp in waypoints:
            steps = max(1, math.ceil(np.degrees(np.max(np.abs(wp - prev))) / (self.max_deg_s * DT)))
            for k in range(1, steps + 1):
                q = {s: self.q[s].copy() for s in SIDES}
                q[arm] = prev + (wp - prev) * k / steps
                rows.append((q, dict(self.g)))
            prev = wp
        return rows

    def _commit(self, arm, rows: list, what: str, checked: bool = False) -> str:
        """Check (unless already `checked`), then queue rows that move `arm` (one side, or a tuple of sides moving
        together)."""
        arms = (arm,) if isinstance(arm, str) else tuple(arm)
        for a in arms:
            if a not in self.enabled:
                return (f"REFUSED {what}: the {a} arm is not enabled in this station run (enabled: "
                        f"{', '.join(self.enabled)}). Nothing moved.")
        if getattr(self, "_capture", None) is not None:     # move_arms planning one arm: keep the rows, move nothing
            self._capture.append((arms, rows, what))
            return f"planned: {what}"
        if not checked:
            rows, why, slowed, stopped = self._soften(rows)
            why = why or self._clear(rows)
            if why:
                return f"REFUSED {what}: {why}. Nothing moved."
            if slowed > 0.05:
                what += f" (slowed near the other arm: +{slowed:.1f} s)"
            what += stopped
        rows = [(qd, gd, self._pose_row(qd, gd)) for qd, gd in rows]
        for _, _, pose in rows:                              # the station refuses any hand pose past this bound
            for a in SIDES:
                far = float(np.abs(pose[a][0]).max())
                if far > STATION_POSE_LIMIT_M:
                    return (f"REFUSED {what}: the {a} hand would go {far:.3f} m from its base along one axis; the "
                            f"station accepts at most {STATION_POSE_LIMIT_M} m (out of reach for this station). "
                            f"Nothing moved.")
        q_before = {a: self.q[a].copy() for a in arms}
        target = self._enqueue(rows)
        for a in arms:
            self.q[a] = rows[-1][0][a].copy()
        self.g = dict(rows[-1][1])
        self._hold = rows[-1][2]
        self.log.append({"t": time.time(), "what": what, "rows": len(rows)})
        if self.pipeline:
            return f"queued: {what} ({len(rows) * DT:.1f} s)"
        self._wait(target)
        return f"done: {what} ({len(rows) * DT:.1f} s)" + self._reach_note(q_before)

    def _reach_note(self, q_before: dict) -> str:
        """"" if every arm that moved is where it was sent, else a note for the model. Waits for a station reading
        taken after the motion ran; compares measured and commanded through the station's model (no twin offset)."""
        moved = [a for a, q in q_before.items() if np.max(np.abs(np.asarray(self.q[a]) - q)) > 1e-4]
        if not moved:
            return ""
        meas = self.fresh_measurement(timeout=3.0)
        notes = []
        for a in moved:
            m = meas.get(a)
            if not m or m.get("xyz_base") is None:
                continue
            got = np.asarray(self.rig.to_world(a, m["xyz_base"]), float)
            want = np.asarray(self.rig.to_world(a, self.rig.fk(a, self.q[a])[0]), float)
            err = float(np.linalg.norm(got - want))
            if err > REACH_FAIL_M:
                notes.append(f"BUT the {a} arm did NOT get there: the station measures its tool point at "
                             f"{np.round(got, 3).tolist()}, {err * 1000:.0f} mm from the target. The station holds the arm "
                             f"when its own IK cannot reach a pose, or something blocks or drags the arm: plan the next "
                             f"move from the measured position, not the target")
            elif err > REACH_NOTE_M:
                notes.append(f"the {a} arm stopped {err * 1000:.0f} mm from the target (measured "
                             f"{np.round(got, 3).tolist()})")
        return ("; " + "; ".join(notes)) if notes else ""

    def drain(self, timeout: float = 120.0) -> None:
        """Wait until every queued motion has run (before looking at the world)."""
        self._wait(self.enqueued, timeout)

    # -------------------------------------------------------------------------------- the robot API
    def state(self) -> dict:
        if self.pipeline:
            self.drain()
        out = {}
        for s in SIDES:
            p, R = self.twin.kinematics[s].fk(self.q[s])
            out[s] = {"commanded_tool_xyz_m": np.round(p, 4).tolist(), "approach_axis": np.round(R[:, 0], 3).tolist(),
                      "commanded_gripper": round(self.g[s], 2), "enabled": s in self.enabled}
            m = self.measured.get(s)
            if m:
                out[s]["measured_tool_xyz_m"] = np.round(self.rig.to_world(s, m["xyz_base"]), 4).tolist()
                out[s]["measured_gripper"] = m["grip"]
        return out

    def frames(self) -> dict[str, np.ndarray]:
        from PIL import Image

        if self.pipeline:
            self.drain()
            wait_fresh_frames(self.grabber, CAMS, cap_s=0.3)   # frames from after the last motion
        out = {}
        for cam in CAMS:
            item = self.grabber.latest.get(cam)
            if item is not None:
                out[cam] = np.asarray(Image.open(io.BytesIO(item[1])).convert("RGB"))
        return out

    def _camera(self, camera: str):
        for s in SIDES:
            self.twin.set_arm_joints(s, self.q[s], gripper=self.g[s])
        return self.twin.camera(camera)

    def find_color(self, camera: str, color: str) -> list[dict]:
        if color not in COLOR_RANGES and color not in DARK_COLORS:
            raise ValueError(f"color must be one of {sorted(COLOR_RANGES) + list(DARK_COLORS)}")
        rgb = self.frames().get(camera)
        if rgb is None:
            raise ValueError(f"no frame from camera {camera!r}")
        blobs = []
        for m in segment_color(rgb, color, min_area=30)[:6]:
            vs, us = np.nonzero(m)
            blobs.append({"centroid_px": [round(float(us.mean()), 1), round(float(vs.mean()), 1)],
                          "box_px": [int(us.min()), int(vs.min()), int(us.max()), int(vs.max())], "area_px": int(m.sum())})
        return blobs

    def pixel_to_3d(self, camera: str, u: float, v: float, height_m: float = 0.0) -> list[float]:
        p = self._camera(camera).pixels_to_plane([[u, v]], float(height_m))[0]
        if not np.all(np.isfinite(p)):
            raise ValueError("that pixel's ray does not reach the plane (above the horizon?)")
        return np.round(p, 4).tolist()

    def refine(self, arm: str, color: str, height_m: float, near_xy=None) -> list[float]:
        """Re-measure a coloured object with the arm's WRIST camera (hover 4-7 cm above it first): its pose comes
        from the arm's own joints, so at that range the position is good to a few mm, without the overhead
        camera's ~1 cm error. Returns [x, y, z] at the plane z = height_m (use the object's mid-height)."""
        cam = f"{arm}_wrist"
        rgb = self.frames().get(cam)
        if rgb is None:
            raise ValueError(f"no frame from {cam}")
        masks = segment_color(rgb, color, min_area=40)
        if not masks:
            raise ValueError(f"no {color} object in the {cam} image: hover closer above it, fingers down")
        camera = self._camera(cam)
        best = None
        for m in masks[:4]:
            vs, us = np.nonzero(m)
            p = camera.pixels_to_plane([[us.mean(), vs.mean()]], float(height_m))[0]
            if not np.all(np.isfinite(p)):
                continue
            d = 0.0 if near_xy is None else float(np.hypot(p[0] - near_xy[0], p[1] - near_xy[1]))
            if best is None or d < best[0]:
                best = (d, p)
        if best is None:
            raise ValueError(f"the {color} blob in {cam} does not project to the table")
        if near_xy is not None and best[0] > 0.03:
            raise ValueError(f"the nearest {color} blob in {cam} is {best[0] * 100:.0f} cm from near_xy: not this "
                             "object. Hover right above it, or use locate(description, height_m, camera) instead.")
        return np.round(best[1], 4).tolist()

    @staticmethod
    def _view_to_plane(view, u: float, v: float, z: float):
        """Where pixel (u, v) of an undistorted posed view meets the plane z (world), or None."""
        K, T = np.asarray(view.K, float), np.asarray(view.world_from_camera, float)
        d = T[:3, :3] @ (np.linalg.inv(K) @ np.array([u, v, 1.0]))
        o = T[:3, 3]
        if abs(d[2]) < 1e-9:
            return None
        t = (z - o[2]) / d[2]
        return None if t <= 0 else o + t * d

    def _sam3_mask_near(self, view, description: str, xy):
        """SAM3's mask of `description` in an undistorted wrist view whose centre lands nearest xy (within 8 cm)."""
        best = None
        for m in _sam3().segment(view.rgb, description):
            vs, us = np.nonzero(m.mask)
            if len(us) < 30:
                continue
            p = self._view_to_plane(view, float(us.mean()), float(vs.mean()), 0.01)
            if p is None:
                continue
            d = float(np.hypot(p[0] - xy[0], p[1] - xy[1]))
            if d < 0.08 and (best is None or d < best[0]):
                best = (d, np.asarray(m.mask, bool))
        return None if best is None else best[1]

    def localize_object(self, description: str, camera: str = "overhead", height_m: float = 0.01,
                        rgb: np.ndarray | None = None) -> dict:
        """SAM3 finds `description` in one camera's current image; each mask (best first, at most 3) is projected
        onto the plane z = height_m: centre, footprint size on that plane, pixel box. SAM3 returns masks even for
        things that are not there, so the overlay image (run_tool) is what says whether it found the right thing.
        ``rgb``: that camera's image already taken (look(find=...): the same frame Claude is shown), else a fresh one."""
        if camera not in CAMS:
            raise ValueError(f"camera must be one of {list(CAMS)}")
        if rgb is None:
            if self.pipeline:
                self.drain()
            rgb = self.frames().get(camera)
        if rgb is None:
            raise ValueError(f"no frame from camera {camera!r}")
        cam = self._camera(camera)
        found = []
        for m in _sam3().segment(rgb, description)[:3]:
            vs, us = np.nonzero(m.mask)
            if len(us) < 30:
                continue
            step = max(1, len(us) // 4000)
            pts = cam.pixels_to_plane(np.stack([us[::step], vs[::step]], 1).astype(float), float(height_m))
            pts = pts[np.all(np.isfinite(pts), axis=1)]
            if len(pts) < 10:
                continue
            lo, hi = np.percentile(pts[:, :2], 3, axis=0), np.percentile(pts[:, :2], 97, axis=0)
            centre = cam.pixels_to_plane([[float(us.mean()), float(vs.mean())]], float(height_m))[0]
            found.append({"centre": np.round(centre, 4).tolist(), "footprint_xy_m": np.round(hi - lo, 3).tolist(),
                          "footprint_min_xy": np.round(lo, 4).tolist(), "footprint_max_xy": np.round(hi, 4).tolist(),
                          "pixel_box": [int(us.min()), int(vs.min()), int(us.max()), int(vs.max())],
                          "pixels": int(len(us)), "sam3_score": round(float(m.score), 3), "_mask": m.mask})
        if not found:
            raise ValueError(f"SAM3 found nothing for {description!r} in the {camera} image")
        self._last_localize = (camera, rgb, found)
        return {"camera": camera, "description": description, "plane_z_m": float(height_m),
                "candidates": [{k: v for k, v in f.items() if k != "_mask"} for f in found],
                "note": "positions are where each mask meets the plane z = height_m (use the object's mid-height); "
                        "the footprint is the mask's extent on that plane (taller objects look bigger from the side). "
                        "SAM3 always returns its best guesses, even for things not in view: check the overlay."}

    def plan_grasp(self, arm: str, near_xy, color: str | None = None, method: str = "both",
                   description: str | None = None) -> dict:
        """Grasps from depth: hover ``arm``'s wrist camera at 5 points ~9 cm above near_xy (MOVES THE ARM; ends
        above the centre), Depth Anything 3 on those real images (vision server, posed + table fit), the object's
        points (by ``color`` in each image, else everything standing on the table within 6 cm), then
        Contact-GraspNet and/or a geometric top-down grasp, each turned into move_tool targets the arms can reach.
        Measured in the twin (12-03, 6 scenes, executed): DA3+top-down lifted 5/6, DA3+Contact-GraspNet 4/6.
        ``description`` (any words, e.g. "the red cube"): the object's pixels in each view come from SAM3 instead of
        ``color`` (the mask nearest near_xy); the robot's own pixels stay excluded either way."""
        import mujoco

        from .. import depth as D
        from ..grasps import to_so101, top_down
        from ..perception import segment_color

        if arm not in self.enabled:
            raise ValueError(f"the {arm} arm is not enabled in this run")
        if method not in ("graspnet", "top-down", "both"):
            raise ValueError("method must be 'graspnet', 'top-down' or 'both'")
        xy = np.asarray(near_xy, float)[:2]
        t0 = time.time()
        views, drops, objs, skipped = [], [], [], []
        cam = f"{arm}_wrist"
        # Pipelined scan (same hovers, same plans, same images): each hover is planned while the arm is still moving
        # to the previous one (planning starts from the commanded end of that move, exactly as before), and its rows
        # are queued only after the previous hover's image is taken. SAM3 runs on a worker thread, overlapping the
        # next motion (and the last one overlaps the depth call).
        from concurrent.futures import ThreadPoolExecutor

        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="plan_grasp_sam3") if description else None
        pending: list = []                                     # the hover whose image is still to be taken

        def take_view() -> None:
            """Wait for the queued hover to finish, then take its image (called before any new rows are queued)."""
            if not pending:
                return
            pending.clear()
            self.drain()
            # a frame taken after the arm settled (a posed view: it is placed by the commanded joints)
            wait_fresh_frames(self.grabber, (cam,), cap_s=0.4, floor_s=0.2)
            pipeline, self.pipeline = self.pipeline, False     # drained already: no second drain + wait in frames()
            try:
                rgb = self.frames().get(cam)
            finally:
                self.pipeline = pipeline
            if rgb is None:
                raise ValueError(f"no image from {cam}")
            model = self._camera(cam)                          # the camera posed at the commanded joints
            mujoco.mj_forward(self.twin.model, self.twin.data)
            v = D.undistort(model, rgb)
            views.append(v)
            drops.append(D.self_mask(self.twin.model, self.twin.data, v))
            if description:
                objs.append(pool.submit(self._sam3_mask_near, v, description, xy))
            else:
                ms = segment_color(v.rgb, color) if color else []
                objs.append(ms[0] if ms else None)

        enqueue = self._enqueue

        def enqueue_after_view(rows):
            take_view()
            return enqueue(rows)

        pipeline, self.pipeline = self.pipeline, True
        self._enqueue = enqueue_after_view                     # instance attribute: only this scan's motions
        try:
            for dx, dy in GRASP_SCAN_OFFSETS:                 # centre last: the arm ends right above the object
                out = self._move_tool(arm, xy[0] + dx, xy[1] + dy, GRASP_SCAN_HEIGHT_M, 90.0, None)
                if str(out).startswith("REFUSED"):             # tilt the camera there instead (still a posed view)
                    out = self._move_tool_any_pitch(arm, xy[0] + dx, xy[1] + dy, GRASP_SCAN_HEIGHT_M, 75.0, None)
                if str(out).startswith("REFUSED"):
                    skipped.append([round(dx, 3), round(dy, 3)])
                    continue
                pending.append((dx, dy))
            take_view()
        except BaseException:
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
            raise
        finally:
            del self._enqueue
            self.pipeline = pipeline
        if len(views) < 2:
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
            raise ValueError(f"wrist scan: the {arm} arm could hover at only {len(views)} of 5 points above "
                             f"{np.round(xy, 3).tolist()} (too far, or blocked): try the other arm or move closer")
        t_scan = time.time() - t0
        payload = {"n": np.int32(len(views))}
        for i, (v, m) in enumerate(zip(views, drops)):
            payload.update({f"rgb_{i}": v.rgb, f"K_{i}": v.K, f"pose_{i}": v.world_from_camera, f"exclude_{i}": m})
        try:
            dep = _vision_call("/depth", payload)
        finally:
            if pool is not None:
                objs = [f.result() for f in objs]              # SAM3 errors surface here, as they did per view
                pool.shutdown()
        depths = [dep[f"depth_{i}"] for i in range(len(views))]
        scene = np.concatenate([D.points(v, z, mask=~m, stride=2) for v, z, m in zip(views, depths, drops)])
        near = np.linalg.norm(scene[:, :2] - xy, axis=1)
        scene = scene[(near < 0.12) & (scene[:, 2] > -0.01) & (scene[:, 2] < 0.15)]
        if (color or description) and any(o is not None for o in objs):
            target = np.concatenate([D.points(v, z, mask=o & ~m, stride=1)
                                     for v, z, m, o in zip(views, depths, drops, objs) if o is not None])
            target = target[np.linalg.norm(target[:, :2] - xy, axis=1) < 0.06]
            seg_by = (f"SAM3 masks of {description!r} in {sum(o is not None for o in objs)} of {len(objs)} views"
                      if description else f"its {color} pixels")
        else:
            target = scene[(scene[:, 2] > 0.005) & (np.linalg.norm(scene[:, :2] - xy, axis=1) < 0.06)]
            what = f"SAM3 found no {description!r} near near_xy" if description else (
                f"no {color} pixels found" if color else "")
            seg_by = "everything standing on the table within 6 cm" + (f" ({what})" if what else "")
        if len(target) < 20:
            raise ValueError(f"only {len(target)} object points from depth around {np.round(xy, 3).tolist()} "
                             f"(segmented by {seg_by}): is the object there? check near_xy and color")
        lo, hi = np.percentile(target, 5, axis=0), np.percentile(target, 95, axis=0)
        result = {"object": {"points": int(len(target)), "segmented_by": seg_by,
                             "centre": np.round(np.median(target, axis=0), 4).tolist(),
                             "size_xyz_m": np.round(hi - lo, 3).tolist(), "top_z": round(float(hi[2]), 4)},
                  "scan": {"views": len(views), "skipped_offsets": skipped, "scan_s": round(t_scan, 1),
                           "depth_s": round(float(dep.get("seconds", 0.0)), 1)}}
        enabled = tuple(a for a in SIDES if a in self.enabled)

        def pack(gs):
            gs = [g for g in gs if g.arm in enabled]
            gs.sort(key=lambda g: (g.arm != arm, -g.score))  # the asked arm first
            return [g.as_dict() for g in gs[:3]]

        if method in ("graspnet", "both"):
            try:
                gn = _vision_call("/graspnet", {"scene": scene, "target": target,
                                                "view_pose": views[-1].world_from_camera})
                cands = to_so101(gn["G"], gn["S"], gn["W"], self.twin.kinematics, arms=enabled)
                result["graspnet"] = pack(cands) or f"Contact-GraspNet gave {len(gn['S'])} grasps, none reachable"
                result["scan"]["graspnet_s"] = round(float(gn.get("seconds", 0.0)), 1)
            except Exception as exc:
                result["graspnet"] = f"failed: {exc}"
        if method in ("top-down", "both"):
            td = top_down(target)
            if td is not None and td.arm is None:
                ok = self.twin.kinematics[arm].solve(Pose5D(tuple(td.position), td.pitch_deg, td.yaw_deg),
                                                     q_init=self.q[arm], random_restarts=4).ok
                td.arm = arm if ok else None
            result["top_down"] = pack([td]) if td is not None and td.arm else "no reachable top-down grasp"
        result["how_to_use"] = ("Each grasp: position = the tool point between the fingertips at the grasp, pitch_deg, "
                                "yaw_deg (jaw axis), width_m (opening at the contacts), arm. To use one: gripper(arm, "
                                "a bit wider than width_m / 0.09), move_tool above position (+6 cm, same pitch/yaw), "
                                "then move_tool to position, gripper(arm, 0), lift. Depth is from a single RGB model: "
                                "heights can be ~1 cm off, so look() before closing.")
        for s in enabled:                     # the grasps the "#pg" gate accepts: this call's, per arm
            got = [dict(g, source=src) for src in ("graspnet", "top_down")
                   for g in (result.get(src) if isinstance(result.get(src), list) else []) if g.get("arm") == s]
            if got or s == arm:
                self.planned_grasps[s] = got
        return result

    def grasp_gate(self, arm: str) -> str | None:
        """None if ``arm`` may close here; else why not. Only when require_plan_grasp (the "#pg" runs): the commanded
        tool point must be within GRASP_GATE_M of a grasp position from the latest plan_grasp for that arm. Every
        decision is logged (grasp_gate_log), so a run says which grasp source each close used."""
        if not self.require_plan_grasp:
            return None
        p = np.asarray(self.twin.kinematics[arm].fk(self.q[arm])[0], float)
        best = min(((float(np.linalg.norm(p - np.asarray(g["position"], float))), g)
                    for g in self.planned_grasps.get(arm, [])), key=lambda t: t[0], default=None)
        ok = best is not None and best[0] <= GRASP_GATE_M
        self.grasp_gate_log.append({"t": round(time.time(), 2), "arm": arm, "tool_xyz": np.round(p, 4).tolist(),
                                    "allowed": ok, "dist_m": None if best is None else round(best[0], 4),
                                    "source": None if best is None else best[1]["source"]})
        if ok:
            return None
        if best is None:
            return (f"in this run the {arm} gripper closes only at a grasp from plan_grasp, and there is no plan_grasp "
                    f"result for the {arm} arm yet: call plan_grasp first")
        return (f"in this run the {arm} gripper closes only at a grasp from plan_grasp: the tool point "
                f"{np.round(p, 3).tolist()} is {best[0] * 100:.1f} cm from the nearest one ({best[1]['source']} at "
                f"{best[1]['position']}); move_tool there (within {GRASP_GATE_M * 100:.0f} cm) or call plan_grasp again")

    def _beyond_reach(self, arm: str, point, slack: float) -> bool:
        """True if NO joint angles put ``arm``'s tool point within ``slack`` of ``point``, so every IK there fails
        (and its position error exceeds ``slack``). Bound by the triangle inequality: each joint's anchor is fixed in
        the previous joint's link, and the tool point in the last one, so the tool point is never further from the
        pan anchor (fixed: its parent is the base) than the sum of those fixed anchor-to-anchor lengths. Joint
        limits are ignored: a lower bound on the miss, never more. Lets the search skip solves that must fail."""
        cache = self.__dict__.setdefault("_reach_bound", {})
        kin = self.twin.kinematics[arm]
        off = tuple(np.asarray(kin.tool_offset, float).tolist())
        if cache.get(arm, (None,))[0] != off:
            import mujoco

            d = mujoco.MjData(kin.model)
            rng, ends = np.random.default_rng(0), []
            for q in [np.zeros(5)] + [rng.uniform(-3.0, 3.0, 5) for _ in range(2)]:
                d.qpos[kin.qpos_ids] = q
                mujoco.mj_kinematics(kin.model, d)
                tool = d.site_xpos[kin.site_id] + d.site_xmat[kin.site_id].reshape(3, 3) @ np.asarray(off)
                pts = np.vstack([d.xanchor[kin.joint_ids], tool])
                ends.append((pts[0].copy(), float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())))
            c, r = ends[0]
            if any(np.linalg.norm(c2 - c) > 1e-9 or abs(r2 - r) > 1e-9 for c2, r2 in ends[1:]):
                c, r = c, math.inf               # not a fixed serial chain as assumed: never skip anything
            cache[arm] = (off, c, r)
        _, c, r = cache[arm]
        return float(np.linalg.norm(np.asarray(point, float) - c)) > r + float(slack) + 1e-3

    def _camera_out(self, arm: str, q) -> bool:
        """Rule (user, 2026-12-04): the left arm's wrist camera mount is LEFT of its gripper, the right arm's RIGHT of
        its gripper (world x: the left arm stands at -x, the right at +x). Checked from where the camera really is
        at joints q (its fixed offset from the tool point, measured once in the station model), at any pitch/yaw.
        Replaces a wrist-roll window that did not wrap angles (it called right-arm roll +120..+180 "inside")."""
        if not hasattr(self, "_cam_off"):
            self._cam_off = {}
            for s in SIDES:
                self.twin.set_arm_joints(s, self.q[s], gripper=self.g[s])
            for s in SIDES:
                p, R = self.twin.kinematics[s].fk(self.q[s])
                c = np.asarray(self.twin.camera(f"{s}_wrist").world_from_camera, float)[:3, 3]
                self._cam_off[s] = R.T @ (c - p)
        p, R = self.twin.kinematics[arm].fk(q)
        cam_x = float((p + R @ self._cam_off[arm])[0])
        return cam_x < float(p[0]) if arm == "left" else cam_x > float(p[0])

    def _yaw_options(self, arm: str, goal, pitch_deg: float, yaw_deg: float) -> list[tuple[float, bool, str]]:
        """(yaw, symmetric_jaw, note) options for move_tool, best first. Of the two wrist flips of a jaw yaw
        (yaw / yaw+180: same grasp), the one that keeps the wrist camera on the outer side. When the other gripper is
        within NEAR_OTHER_M, also yaws up to YAW_GIVE_DEG away that do. Last: the yaw as asked, either flip."""
        kin = self.twin.kinematics[arm]
        other = "left" if arm == "right" else "right"
        near = np.linalg.norm((self.twin.kinematics[other].fk(self.q[other])[0] - goal)[:2]) < NEAR_OTHER_M
        if self._beyond_reach(arm, goal, _solve_default(kin, "position_tolerance_m", 0.004)):  # all would fail
            return [(yaw_deg, True, "")]
        offsets = [0.0] + ([d for k in (10.0, 20.0, 30.0, YAW_GIVE_DEG) for d in (k, -k)] if near else [])
        hint = self.q[arm].copy()
        hint[4] = self.camera_out_roll[arm]
        out = []
        for d in offsets:
            res = kin.solve(Pose5D(tuple(goal), float(pitch_deg), yaw_deg + d), q_init=hint, random_restarts=6)
            if res.ok and self._camera_out(arm, res.q):
                note = (f"; jaw yaw {yaw_deg + d:.0f} instead of {yaw_deg:.0f} so the {arm} wrist camera stays away "
                        f"from the {other} arm" if d else "")
                out.append((pose5d_from_matrix(*kin.fk(res.q)).yaw_deg, False, note))
                if len(out) == 3:
                    break
        return out + [(yaw_deg, True, "")]

    def _solve(self, arm: str, target: Pose5D, q_init, sym: bool):
        """IK that keeps the wrist camera on the outer side: warm start first (smooth paths), then a seed at the
        camera-out roll, then fresh seeds from there. A pose only reachable with the camera inside is refused (rule in
        _camera_out), never used."""
        kin = self.twin.kinematics[arm]
        if self._beyond_reach(arm, target.position, _solve_default(kin, "position_tolerance_m", 0.004)):
            # every solve below fails: only the last one's answer (the reason) is used
            return kin.solve(target, q_init=q_init, random_restarts=6, symmetric_jaw=sym)
        res = kin.solve(target, q_init=q_init, random_restarts=0, symmetric_jaw=sym)
        if res.ok and self._camera_out(arm, res.q):
            return res
        # Seeds at the camera-out roll: the current arm, then the solver's own posture seeds (they start at roll 0,
        # which converges to the camera-inside flip).
        seeds = [np.asarray(q_init, float).copy()] + [np.asarray(q, float).copy() for q in kin._seeds(target, None)]
        for seed in seeds:
            seed[4] = self.camera_out_roll[arm]
            alt = kin.solve(target, q_init=seed, random_restarts=0, symmetric_jaw=sym)
            if alt.ok and self._camera_out(arm, alt.q):
                return alt
        last = kin.solve(target, q_init=q_init, random_restarts=6, symmetric_jaw=sym)
        if last.ok and self._camera_out(arm, last.q):
            return last
        if res.ok or last.ok:                  # reachable, but only with the camera on the inner side
            from dataclasses import replace
            side = "left" if arm == "left" else "right"
            return replace(res if res.ok else last, ok=False,
                           reason=f"the {arm} wrist camera must stay on the {side} of its gripper and this pose is only "
                                  f"reachable with it on the inner side (turn the jaw yaw 30-60 deg, or try another pitch "
                                  f"or the other arm)")
        return last

    def moving_tip_offset(self, arm: str, grip: float | None = None) -> np.ndarray:
        """Where the motorized (moving) jaw's tip is relative to the tool point, in the TOOL frame (columns: approach,
        y, jaw axis), at gripper opening ``grip`` (default: the current one). From the station model's Fin-Ray hulls:
        the moving-jaw vertices furthest along the approach, averaged over the last mm, plus MOVING_TIP_EXTRA_SHORT_M
        back along the approach for what the model misses on the real jaw."""
        import mujoco

        g = self.g[arm] if grip is None else float(grip)
        key = (arm, round(g, 2))
        cache = self.__dict__.setdefault("_tip_cache", {})
        if key not in cache:
            m, d, rig = self.rig.m, self.rig.d, self.rig
            gb = m.body(f"{arm}_gripper").id
            jb = m.body(f"{arm}_moving_jaw_so101_v1").id
            rig.set_q(arm, self.q[arm], g * 100.0)
            mujoco.mj_forward(m, d)
            Rg, pg = d.xmat[gb].reshape(3, 3), d.xpos[gb]
            verts = []
            for geom in rig.arm[arm]["fingers"]:
                if int(m.geom_bodyid[geom]) != jb or int(m.geom_dataid[geom]) < 0:
                    continue
                mid = int(m.geom_dataid[geom])
                v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                verts.append((d.geom_xpos[geom] + v @ d.geom_xmat[geom].reshape(3, 3).T - pg) @ Rg)  # gripper frame
            v = np.concatenate(verts)
            tip = v[v[:, 2] <= v[:, 2].min() + 0.001].mean(axis=0)     # the approach is -z of the gripper body
            tip[2] += MOVING_TIP_EXTRA_SHORT_M
            off_g = tip - np.asarray(rig.tcp_in_gripper(arm), float)
            cache[key] = GRIPPER_TO_TOOL.T @ off_g
        return cache[key]

    def move_tool(self, arm: str, x: float, y: float, z: float, pitch_deg: float = 90.0,
                  yaw_deg: float | None = None, tip: str = "center") -> str:
        """``tip="moving"``: (x, y, z) is where the motorized jaw's tip goes (it is slightly shorter than the fixed
        jaw, so on thin or flat things it is the one that must touch); the tool point is placed to put it there."""
        if tip not in ("center", "moving"):
            raise ValueError("tip must be 'center' or 'moving'")
        if tip == "center" or arm not in self.enabled:
            return self._move_tool_any_pitch(arm, x, y, z, pitch_deg, yaw_deg)
        kin, goal = self.twin.kinematics[arm], np.array([x, y, z], float)
        off = self.moving_tip_offset(arm)
        tcp = goal.copy()
        for _ in range(3):                                     # the offset depends on the hand's orientation
            res = kin.solve(Pose5D(tuple(tcp), float(pitch_deg), yaw_deg), q_init=self.q[arm], random_restarts=2)
            R = kin.fk(res.q)[1]
            tcp = goal - R @ off
        out = self._move_tool_any_pitch(arm, *tcp.tolist(), pitch_deg, yaw_deg)
        if str(out).startswith("REFUSED"):
            return out
        return f"{out} [motorized jaw tip aimed at {np.round(goal, 3).tolist()}]"

    # ---------------------------------------------------------------------------- preview (nothing moves)
    def hand_pieces(self, arm: str, q=None, grip: float | None = None) -> list[np.ndarray]:
        """World points of each shape of ``arm``'s hand (gripper body, moving jaw, wrist camera) in the station model
        at joints ``q`` and opening ``grip`` (defaults: the commanded ones). Uses whatever gripper the model was built
        with (its STL hulls)."""
        import mujoco

        m, d, rig = self.rig.m, self.rig.d, self.rig
        rig.set_q(arm, self.q[arm] if q is None else q, (self.g[arm] if grip is None else float(grip)) * 100.0)
        mujoco.mj_forward(m, d)
        hand = {m.body(f"{arm}_gripper").id, m.body(f"{arm}_moving_jaw_so101_v1").id}
        geoms = set(self._arm_geoms[arm]) | set(rig.arm[arm]["fingers"])
        out = []
        for g in sorted(geoms):
            if int(m.geom_bodyid[g]) not in hand and "wrist_camera" not in (m.geom(g).name or ""):
                continue
            R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
            mid = int(m.geom_dataid[g])
            if int(m.geom_type[g]) == mujoco.mjtGeom.mjGEOM_MESH and mid >= 0:
                v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            else:                                            # primitives: their bounding box corners
                s = np.asarray(m.geom_size[g], float)
                t = int(m.geom_type[g])
                if t == mujoco.mjtGeom.mjGEOM_SPHERE:
                    s = np.array([s[0]] * 3)
                elif t in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
                    s = np.array([s[0], s[0], s[1] + (s[0] if t == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0)])
                v = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float) * s
            out.append(p + np.asarray(v, float) @ R.T)
        return out

    def preview_move(self, arm: str, x: float, y: float, z: float, pitch_deg: float = 90.0,
                     yaw_deg: float | None = None, tip: str = "center", opening: float | None = None) -> dict:
        """Plan move_tool exactly as it would run (same IK, fallbacks and safety checks) WITHOUT moving, and measure
        the hand at the end: fingertips and hand to the table, to the other arm, its own links, all along the path.
        ``opening``: also check the gripper set to this at the goal (e.g. open for a grasp approach).
        Returns {"ok", "would", "end", "clearance_mm", "path_min_fingers_table_mm", ...}; the drawing comes from
        preview_images()."""
        import mujoco

        if arm not in SIDES:
            raise ValueError("arm must be 'left' or 'right'")
        self._capture = []
        try:
            out = self.move_tool(arm, x, y, z, pitch_deg, yaw_deg, tip)
        finally:
            cap, self._capture = self._capture, None
        self._preview = None
        text = str(out)
        if text.startswith("REFUSED") or not cap:
            return {"ok": False, "would": text.replace("REFUSED", "would be REFUSED", 1), "moved": False}
        rows = list(cap[-1][1])
        q_end, g_end = {s: np.asarray(v).copy() for s, v in rows[-1][0].items()}, dict(rows[-1][1])
        res: dict = {"ok": True, "would": text.replace("planned: ", "would run: ", 1), "moved": False}
        if opening is not None:
            g_end[arm] = float(np.clip(opening, 0.0, 1.0))
            q_save, g_save = {s: self.q[s].copy() for s in SIDES}, dict(self.g)
            self.q, self.g = {s: q_end[s].copy() for s in SIDES}, dict(rows[-1][1])
            try:
                why = self._clear([(q_end, g_end)])     # the jaw's whole sweep to that opening, at the goal
            finally:
                self.q, self.g = q_save, g_save
            if why:
                res.update(ok=False, would=res["would"] + f"; but setting the gripper to {g_end[arm]:.2f} there "
                                                          f"would be refused: {why}")
        for qd, gd in rows:                                  # the station's own bound on every hand pose
            pose = self._pose_row(qd, gd)
            far = max(float(np.abs(pose[s][0]).max()) for s in SIDES)
            if far > STATION_POSE_LIMIT_M:
                res.update(ok=False, would=res["would"] + f"; but the station would refuse a hand pose {far:.3f} m "
                                                          f"from its base (limit {STATION_POSE_LIMIT_M} m)")
                break
        path_min = 1.0
        for i, (qd, gd) in enumerate(rows):
            if i % 3 and i != len(rows) - 1:
                continue
            for s in SIDES:
                self.rig.set_q(s, qd[s], gd[s] * 100.0)
            mujoco.mj_forward(self.rig.m, self.rig.d)
            path_min = min(path_min, self._table_gaps(arm)[0])
        for s in SIDES:
            self.rig.set_q(s, q_end[s], g_end[s] * 100.0)
        mujoco.mj_forward(self.rig.m, self.rig.d)
        fingers, hand = self._table_gaps(arm)
        self_gap, which = self._self_gap(arm)
        other = self._gap(q_end, g_end)
        kin = self.twin.kinematics[arm]
        pose = pose5d_from_matrix(*kin.fk(q_end[arm]))
        xyz_b, _ = self.rig.fk(arm, q_end[arm])
        station_xyz = np.asarray(self.rig.to_world(arm, xyz_b), float)
        res.update(
            end={"tool_xyz_m": np.round(pose.position, 4).tolist(), "pitch_deg": round(float(pose.pitch_deg), 1),
                 "yaw_deg": None if pose.yaw_deg is None else round(float(pose.yaw_deg), 1),
                 "gripper": round(g_end[arm], 2), "seconds": round(len(rows) * DT, 1)},
            clearance_mm={"fingertips_to_table": round(fingers * 1000, 1), "hand_to_table": round(hand * 1000, 1),
                          "to_other_arm": round(other * 1000, 1) if other < SLOW_ZONE_M + 0.02 else
                          f">{(SLOW_ZONE_M + 0.02) * 1000:.0f}",
                          **({"own_links": round(self_gap * 1000, 1), "own_links_which": which}
                             if self_gap < 0.02 else {})},
            path_min_fingers_table_mm=round(path_min * 1000, 1))
        off = float(np.linalg.norm(station_xyz - np.asarray(pose.position, float)))
        if off > 0.003:
            res["note"] = (f"the station's model of this arm (with its measured placement correction) puts the tool "
                           f"point at {np.round(station_xyz, 4).tolist()}, {off * 1000:.0f} mm from the planned point: "
                           f"the drawing shows the station model")
        self._preview = (arm, rows, q_end, g_end, np.array([float(x), float(y), float(z)]))
        return res

    def preview_images(self) -> list[tuple[str, np.ndarray]]:
        """The last preview_move drawn on the overhead image (planned hand cyan, current hand orange, tool path white,
        target red), plus a 3x zoom around the planned hand."""
        from ..tools.preview import draw_ghost

        if not getattr(self, "_preview", None):
            return []
        arm, rows, q_end, g_end, target = self._preview
        rgb = self.frames().get("overhead")
        if rgb is None:
            return []
        planned = self.hand_pieces(arm, q_end[arm], g_end[arm])
        current = self.hand_pieces(arm)
        path = [self.rig.to_world(arm, self.rig.fk(arm, qd[arm])[0]) for qd, _ in rows[::2] + rows[-1:]]
        over, zoom = draw_ghost(rgb, self._camera("overhead"), planned, current=current, path=path, target=target)
        return [("overhead with the planned hand", over)] + ([("zoom x3 around the planned hand", zoom)]
                                                            if zoom is not None else [])

    def _move_tool_any_pitch(self, arm: str, x: float, y: float, z: float, pitch_deg: float = 90.0,
                             yaw_deg: float | None = None) -> str:
        """As _move_tool, with pitch_deg as a preference: refused at that pitch, it tries the nearest other pitches
        (PITCH_STEP_DEG steps over 0..90) and uses the first that passes every check; the result says which."""
        asked = float(np.clip(pitch_deg, 0.0, 90.0))
        out = self._move_tool_lifted(arm, x, y, z, asked, yaw_deg)
        if not str(out).startswith("REFUSED") or arm not in self.enabled:
            return out
        grid = np.arange(90.0, -0.1, -PITCH_STEP_DEG)
        kin, goal = self.twin.kinematics[arm], np.array([x, y, max(float(z), MIN_TOOL_Z)])
        tol = _solve_default(kin, "position_tolerance_m", 0.004)
        # Beyond reach (a sure bound, see _beyond_reach): every pitch's goal IK fails, so each pitch below is refused
        # for that alone (never lifted) and is skipped; past REACH_SHORT_OK_M the last resort cannot succeed either.
        far = self._beyond_reach(arm, goal, tol)
        for p in sorted((float(g) for g in grid if abs(g - asked) > 1.0 and not far), key=lambda g: (abs(g - asked), -g)):
            alt = self._move_tool_lifted(arm, x, y, z, p, yaw_deg)
            if not str(alt).startswith("REFUSED"):
                return f"{alt} [pitch {asked:.0f} not possible there: used pitch {p:.0f}; use pitch_deg={p:.0f} for the " \
                       f"moves around this point too]"
        # Slightly beyond reach: go to the closest reachable point (any pitch) if it is within REACH_SHORT_OK_M.
        best = None
        for p in ([] if far and self._beyond_reach(arm, goal, REACH_SHORT_OK_M) else grid):
            res = kin.solve(Pose5D(tuple(goal), float(p), None if yaw_deg is None else float(yaw_deg)),
                            q_init=self.q[arm], random_restarts=2)
            if best is None or res.position_error_m < best.position_error_m:
                best = res
        if best is not None and best.position_error_m <= REACH_SHORT_OK_M:
            near = np.asarray(best.achieved.position, float)
            near[2] = max(near[2], float(goal[2]))          # never lower than asked
            alt = self._move_tool(arm, *near.tolist(), float(round(best.achieved.pitch_deg)), yaw_deg)
            if not str(alt).startswith("REFUSED"):
                return f"{alt} [the goal is {best.position_error_m * 1000:.0f} mm beyond this arm's reach: moved to " \
                       f"the closest point it reaches, {np.round(near, 3).tolist()}]"
        return f"{out} No pitch from 90 to 0 works for this point either: it is out of this arm's reach (or blocked) " \
               f"at this height; try the other arm, a different height, or move the object."

    def _move_tool_lifted(self, arm, x, y, z, pitch_deg, yaw_deg) -> str:
        """_move_tool; refused only because the fingertips would go too deep into the table, it aims just high enough
        (up to MAX_AUTO_LIFT_M) and says so: the fingertips then rest on the table instead of the move failing."""
        out = self._move_tool(arm, x, y, z, pitch_deg, yaw_deg)
        m = re.search(r"fingertips would (press|come) ([\d.]+) mm (into|from) the table", str(out))
        if not (str(out).startswith("REFUSED") and m):
            return out
        gap = float(m.group(2)) / 1000.0 * (-1.0 if m.group(1) == "press" else 1.0)
        lift = max(0.001, MIN_FINGERS_TABLE_M - gap + 0.001)
        while lift <= MAX_AUTO_LIFT_M + 1e-9:      # near the edge of reach the pose shifts as it rises: step up
            alt = self._move_tool(arm, x, y, float(z) + lift, pitch_deg, yaw_deg)
            if not str(alt).startswith("REFUSED"):
                return f"{alt} [aimed {lift * 1000:.0f} mm higher than asked so the fingertips rest on the table]"
            if "fingertips would" not in str(alt):
                break                               # blocked for another reason: higher will not help
            lift += 0.003
        return out

    def _move_tool(self, arm: str, x: float, y: float, z: float, pitch_deg: float = 90.0,
                   yaw_deg: float | None = None) -> str:
        self._unreachable = False
        if arm not in SIDES:
            raise ValueError("arm must be 'left' or 'right'")
        goal = np.array([x, y, max(float(z), MIN_TOOL_Z)])
        kin = self.twin.kinematics[arm]
        start, _ = kin.fk(self.q[arm])
        n = max(1, math.ceil(np.linalg.norm(goal - start) / 0.01))      # straight line in 1 cm steps
        what = f"move_tool {arm} -> {np.round(goal, 3).tolist()} pitch {pitch_deg} yaw {yaw_deg}"
        if arm not in self.enabled:
            return self._commit(arm, [], what)
        options = [(None, True, "")] if yaw_deg is None else self._yaw_options(arm, goal, float(pitch_deg), float(yaw_deg))
        refusal, short, reached = None, None, False
        for yaw, sym, note in options:
            goal_res = self._solve(arm, Pose5D(tuple(goal), float(pitch_deg), yaw), self.q[arm], sym)
            reached = reached or goal_res.ok
            if not goal_res.ok:
                refusal = refusal or (f"REFUSED move_tool({arm}, {np.round(goal, 3).tolist()}, pitch {pitch_deg}, yaw "
                                      f"{yaw_deg}): {goal_res.reason}. Nothing moved. Try a lower hover, another pitch "
                                      f"(75/60/45) or yaw.")
                continue
            # Straight line, the fingers tilting from the current pitch to the target one along the way.
            pitch0 = pose5d_from_matrix(*kin.fk(self.q[arm])).pitch_deg
            q, waypoints = self.q[arm].copy(), []
            for k in range(1, n + 1):
                p = start + (goal - start) * k / n
                target = Pose5D(tuple(p), float(pitch0 + (float(pitch_deg) - pitch0) * k / n), yaw)
                res = self._solve(arm, target, q, sym)
                if not res.ok:                 # no straight line: go joint by joint to the goal (still checked)
                    waypoints = [goal_res.q.copy()]
                    break
                q = res.q
                waypoints.append(q.copy())
            rows, why, slowed, stopped = self._soften(self._joint_rows(arm, waypoints))
            why = why or self._clear(rows)
            if why:
                refusal = f"REFUSED {what}: {why}. Nothing moved."
                continue
            if slowed > 0.05:
                note += f" (slowed near the other arm: +{slowed:.1f} s)"
            if stopped:                               # reaches the arms' contact only: try the other options first
                short = short or (rows, what + note + stopped)
                continue
            return self._commit(arm, rows, what + note, checked=True)
        if short:
            return self._commit(arm, short[0], short[1], checked=True)
        self._unreachable = not reached
        return refusal

    def gripper(self, arm: str, opening: float) -> str:
        opening = float(np.clip(opening, 0.0, 1.0))
        start = self.g[arm]
        if opening <= CLOSE_AT and opening < start:
            why = self.grasp_gate(arm)
            if why:
                return f"REFUSED gripper {arm} -> {opening:.2f}: {why}. Nothing moved."
        rows = []
        for k in range(1, 13):                              # 0.6 s ramp, then 0.5 s to settle
            g = dict(self.g)
            g[arm] = start + (opening - start) * k / 12
            rows.append(({s: self.q[s].copy() for s in SIDES}, g))
        rows += [rows[-1]] * 10
        out = self._commit(arm, rows, f"gripper {arm} -> {opening:.2f}")
        if out.startswith("REFUSED") or opening > CLOSE_AT or opening >= start or self._planning():
            return out
        # Closing: wait until it has run, so a wrist image taken next shows the closed jaws. Whether something is
        # held is judged from that image, never from the opening (a held towel read like empty jaws, 12-03 18:34).
        self.fresh_measurement()
        wait_fresh_frames(self.grabber, (f"{arm}_wrist",), cap_s=0.3)   # a wrist frame from after the close
        return out

    def home(self, arm: str) -> str:
        return self._commit(arm, self._joint_rows(arm, [self.start_q(arm)]), f"home {arm}")   # = the start pose

    # ---------------------------------------------------------------------------- both arms together
    def move_arms(self, left: dict, right: dict) -> str:
        """Both arms in ONE motion: each arm's move is planned as move_tool plans it (same fallbacks), the two paths
        are stretched to the same duration, and the joined motion is checked (arm to arm, table) and run, so both
        start and finish together. `left` / `right`: {x, y, z, pitch_deg=90, yaw_deg=None, tip="center"}."""
        plans, notes = {}, []
        outer = getattr(self, "_capture", None)       # planning inside run_sequence: keep its capture, move nothing
        for side, spec in (("left", left), ("right", right)):
            if side not in self.enabled:
                return f"REFUSED move_arms: the {side} arm is not enabled in this station run. Nothing moved."
            self._capture = []
            try:
                out = self.move_tool(side, float(spec["x"]), float(spec["y"]), float(spec["z"]),
                                     float(spec.get("pitch_deg", 90.0)), spec.get("yaw_deg"), spec.get("tip", "center"))
            finally:
                cap, self._capture = self._capture, outer
            if str(out).startswith("REFUSED") or not cap:
                return f"REFUSED move_arms: {side}: {out}"
            plans[side] = cap[-1][1]
            notes.append(f"{side}: {str(out).replace('planned: ', '', 1)}")
        n = max(len(r) for r in plans.values())
        paths = {side: [self.q[side]] + [r[0][side] for r in rows] for side, rows in plans.items()}
        merged = []
        for i in range(1, n + 1):                              # each arm's path resampled to n even steps
            qd, gd = {s: self.q[s].copy() for s in SIDES}, dict(self.g)
            for side, path in paths.items():
                t = i / n * (len(path) - 1)
                a = min(int(math.floor(t)), len(path) - 1)
                b = min(a + 1, len(path) - 1)
                w = t - a
                qd[side] = np.asarray(path[a]) * (1.0 - w) + np.asarray(path[b]) * w
            merged.append((qd, gd))
        rows, why, slowed, stopped = self._soften(merged)
        why = why or self._clear(rows)
        what = "move_arms together: " + "; ".join(notes)
        if why:
            return f"REFUSED {what}: {why}. Nothing moved."
        if slowed > 0.05:
            what += f" (slowed near each other: +{slowed:.1f} s)"
        return self._commit(SIDES, rows, what + stopped, checked=True)

    def gripper_arms(self, left_opening: float, right_opening: float) -> str:
        """Both grippers in one motion (they open or close at the same time)."""
        goal = {"left": float(np.clip(left_opening, 0.0, 1.0)), "right": float(np.clip(right_opening, 0.0, 1.0))}
        start = dict(self.g)
        for s in SIDES:
            if goal[s] <= CLOSE_AT and goal[s] < start[s]:
                why = self.grasp_gate(s)
                if why:
                    return (f"REFUSED grippers left -> {goal['left']:.2f}, right -> {goal['right']:.2f}: {why}. "
                            "Nothing moved.")
        rows = []
        for k in range(1, 13):
            g = dict(self.g)
            for s in SIDES:
                g[s] = start[s] + (goal[s] - start[s]) * k / 12
            rows.append(({s: self.q[s].copy() for s in SIDES}, g))
        rows += [rows[-1]] * 10
        out = self._commit(SIDES, rows, f"grippers left -> {goal['left']:.2f}, right -> {goal['right']:.2f}")
        if not out.startswith("REFUSED") and not self._planning() and \
                any(goal[s] <= CLOSE_AT and goal[s] < start[s] for s in SIDES):
            self.fresh_measurement()
            wait_fresh_frames(self.grabber, tuple(f"{s}_wrist" for s in SIDES), cap_s=0.3)
        return out

    # ---------------------------------------------------------------------------- several motions, one call
    SEQUENCE_ACTIONS = ("move_tool", "move_arms", "gripper", "gripper_arms", "home")

    def _planning(self) -> bool:
        return getattr(self, "_capture", None) is not None

    def _sequence_step(self, st: dict) -> str:
        a = st.get("action")
        if a == "move_tool":
            return self.move_tool(st["arm"], float(st["x"]), float(st["y"]), float(st["z"]),
                                  float(st.get("pitch_deg", 90.0)), st.get("yaw_deg"), st.get("tip", "center"))
        if a == "move_arms":
            tip = st.get("tip", "center")
            return self.move_arms({**st["left"], "tip": tip}, {**st["right"], "tip": tip})
        if a == "gripper":
            return self.gripper(st["arm"], float(st["opening"]))
        if a == "gripper_arms":
            return self.gripper_arms(float(st["left_opening"]), float(st["right_opening"]))
        if a == "home":
            return self.home(st["arm"])
        raise ValueError(f"unknown sequence action {a!r} (one of {', '.join(self.SEQUENCE_ACTIONS)})")

    def run_sequence(self, steps: list[dict]) -> dict:
        """Several motions in ONE call. Every step is planned and checked first (same IK, fallbacks and safety
        checks as its own tool), each from the state the steps before it leave; if any step is refused, NOTHING
        moves. Then all of them are queued back to back, so the arms do not pause between steps.
        Returns {"ran": bool, "steps": [result text per step], "refused": text or None, "closed": [arms closed]}."""
        if not steps:
            raise ValueError("steps is empty")
        if len(steps) > MAX_SEQUENCE_STEPS:
            raise ValueError(f"at most {MAX_SEQUENCE_STEPS} steps per sequence (got {len(steps)})")
        q0, g0, hold0 = {s: self.q[s].copy() for s in SIDES}, dict(self.g), self._hold
        q_start = {s: self.q[s].copy() for s in SIDES}
        planned, closed = [], []
        try:                                                   # 1. plan + check every step; nothing is queued
            for i, st in enumerate(steps, 1):
                g_before = dict(self.g)
                self._capture = []
                try:
                    out = str(self._sequence_step(st))
                finally:
                    cap, self._capture = self._capture, None
                if out.startswith("REFUSED") or not cap:
                    return {"ran": False, "steps": [p[2] for p in planned],
                            "refused": f"step {i} ({st.get('action')}): {out}. Nothing moved: no step ran."}
                arms, rows, what = cap[-1]
                if st.get("action") in ("gripper", "gripper_arms", "home"):   # these commit unchecked rows
                    rows, why, slowed, stopped = self._soften(rows)
                    why = why or self._clear(rows)
                    if why:
                        return {"ran": False, "steps": [p[2] for p in planned],
                                "refused": f"step {i} ({st.get('action')}): REFUSED {what}: {why}. Nothing moved: "
                                           f"no step ran."}
                    what += stopped
                for a in arms:                                 # the next step plans from where this one ends
                    self.q[a] = np.asarray(rows[-1][0][a]).copy()
                self.g = dict(rows[-1][1])
                closed += [a for a in SIDES if self.g[a] <= CLOSE_AT and self.g[a] < g_before[a]]
                planned.append((arms, rows, out.replace("planned: ", "", 1)))
        finally:
            self.q, self.g, self._hold = q0, g0, hold0
        results = []                                           # 2. queue them all, then wait for the last
        pipeline, self.pipeline = self.pipeline, True
        try:
            for i, (arms, rows, what) in enumerate(planned, 1):
                out = self._commit(arms, rows, what, checked=True)
                results.append(out)
                if out.startswith("REFUSED"):                 # the station's pose bound; earlier steps do run
                    self.drain()
                    return {"ran": True, "steps": results, "refused": f"step {i}: {out} Steps after it did not run.",
                            "closed": []}
        finally:
            self.pipeline = pipeline
        self.drain()
        reach = self._reach_note(q_start)                      # waits for a reading taken after the last step
        if closed:                                             # a wrist frame from after the last close
            wait_fresh_frames(self.grabber, tuple(f"{a}_wrist" for a in set(closed)), cap_s=0.3)
        out = {"ran": True, "steps": [r.replace("queued: ", "done: ", 1) for r in results], "refused": None,
               "closed": sorted(set(closed))}
        if reach:
            out["reach"] = reach.lstrip("; ")
        return out


# ------------------------------------------------------------------------------------------------ ASPIRE agent
def _strict_obj(props: dict) -> dict:
    """An object schema strict tool use accepts: every field required, nothing else allowed."""
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


_ARM = {"type": "string", "enum": list(SIDES)}
_NUM = {"type": "number"}
_POSE = {"x": _NUM, "y": _NUM, "z": _NUM, "pitch_deg": _NUM, "yaw_deg": {"type": ["number", "null"]}}
_TIP = {"type": "string", "enum": ["center", "moving"]}
# move_sequence steps, one exact shape per action (strict mode: no optional fields, no array length limits; the
# 1..MAX_SEQUENCE_STEPS limit is enforced by run_sequence)
_SEQUENCE_STEPS = [
    _strict_obj({"action": {"type": "string", "const": "move_tool"}, "arm": _ARM, **_POSE, "tip": _TIP}),
    _strict_obj({"action": {"type": "string", "const": "move_arms"}, "left": _strict_obj(dict(_POSE)),
                 "right": _strict_obj(dict(_POSE)), "tip": _TIP}),
    _strict_obj({"action": {"type": "string", "const": "gripper"}, "arm": _ARM, "opening": _NUM}),
    _strict_obj({"action": {"type": "string", "const": "gripper_arms"}, "left_opening": _NUM, "right_opening": _NUM}),
    _strict_obj({"action": {"type": "string", "const": "home"}, "arm": _ARM}),
]


TOOLS = [
    {"name": "look", "description": "Fresh camera images, the commanded and measured tool poses and the grippers' "
                                    "measured openings. cameras: which to see, from overhead, left_wrist, "
                                    "right_wrist; an empty list means all three (overhead full size, wrists half "
                                    "size). A single camera on its own comes at full size: e.g. [\"left_wrist\"] to "
                                    "check a grasp up close. Fewer images keep each step cheaper and faster. "
                                    "find: also find an object by description in the same call (exactly "
                                    "localize_object on find_camera's image from this look, default overhead, at the "
                                    "plane z = find_height_m, default 0.01), saving a round trip; null to only look.",
     "input_schema": {"type": "object", "properties": {
         "cameras": {"type": "array", "items": {"type": "string", "enum": ["overhead", "left_wrist", "right_wrist"]}},
         "find": {"type": ["string", "null"]},
         "find_camera": {"type": ["string", "null"], "description": "overhead, left_wrist or right_wrist"},
         "find_height_m": {"type": ["number", "null"]}},
                      "required": ["cameras", "find", "find_camera", "find_height_m"], "additionalProperties": False}},
    {"name": "find_color", "description": "Coloured blobs in one camera's current image (largest first): pixel "
                                          "centroid, box [u0,v0,u1,v1], area. Colours: red, orange, yellow, green, blue, "
                                          "purple, grey/dark.",
     "input_schema": {"type": "object", "properties": {"camera": {"type": "string", "enum": list(CAMS)},
                                                       "color": {"type": "string"}},
                      "required": ["camera", "color"], "additionalProperties": False}},
    {"name": "pixel_to_3d", "description": "World point (m) where pixel (u, v) of a camera's image meets the "
                                           "horizontal plane z = height_m (table top is z = 0).",
     "input_schema": {"type": "object", "properties": {"camera": {"type": "string", "enum": list(CAMS)},
                                                       "u": {"type": "number"}, "v": {"type": "number"},
                                                       "height_m": {"type": "number"}},
                      "required": ["camera", "u", "v", "height_m"], "additionalProperties": False}},
    {"name": "refine", "description": "Re-measure a coloured object with an arm's wrist camera (the arm above it, the "
                                      "camera looking down). Returns [x, y, z] at z = height_m; near_xy picks the blob "
                                      "nearest that point.",
     "input_schema": {"type": "object", "properties": {"arm": {"type": "string", "enum": list(SIDES)},
                                                       "color": {"type": "string"}, "height_m": {"type": "number"},
                                                       "near_xy": {"type": ["array", "null"], "items": {"type": "number"}}},
                      "required": ["arm", "color", "height_m", "near_xy"], "additionalProperties": False}},
    {"name": "plan_grasp", "description": "Plan grasps from DEPTH: hovers the arm's wrist camera at 5 points ~9 cm "
                                          "above near_xy (the arm MOVES, ending above the object), estimates depth "
                                          "with Depth Anything 3, cuts out the object (by SAM3 if description is "
                                          "given, else by color if given), then "
                                          "Contact-GraspNet (method graspnet) and/or a geometric top-down grasp "
                                          "(top-down). Returns the object's measured centre, size and top height and "
                                          "up to 3 reachable grasps per method (position, pitch_deg, yaw_deg, "
                                          "width_m, arm) to feed straight into move_tool. Takes ~10-20 s.",
     "input_schema": {"type": "object", "properties": {"arm": {"type": "string", "enum": list(SIDES)},
                                                       "near_xy": {"type": "array", "items": {"type": "number"}},
                                                       "color": {"type": ["string", "null"]},
                                                       "method": {"type": "string", "enum": ["graspnet", "top-down", "both"]},
                                                       "description": {"type": ["string", "null"]}},
                      "required": ["arm", "near_xy", "color", "method", "description"], "additionalProperties": False}},
    {"name": "localize_object", "description": "Find an object by DESCRIPTION with SAM3 (any words: \"the towel's "
                                               "near-left corner\", \"red cube\", \"blue cup\") in one camera's "
                                               "current image. Returns up to 3 candidates (best first): centre [x, y, z] "
                                               "where the mask meets the plane z = height_m, its footprint on that plane, "
                                               "pixel box, plus an image with the masks drawn on it. SAM3 always returns "
                                               "its best guesses, even when the object is not in view: check the image. "
                                               "~1.5 s.",
     "input_schema": {"type": "object", "properties": {"description": {"type": "string"},
                                                       "camera": {"type": "string", "enum": list(CAMS)},
                                                       "height_m": {"type": "number"}},
                      "required": ["description", "camera", "height_m"], "additionalProperties": False}},
    {"name": "move_tool", "description": "Move one arm's tool point (between the fingertips) in a straight line to "
                                         "(x, y, z) m, world frame. pitch_deg: the finger angle below horizontal "
                                         "(90 = straight down); yaw_deg: the world yaw of the jaw opening axis (null = "
                                         "free). pitch is a preference: if impossible it uses the nearest pitch that "
                                         "works and says which; refused (nothing moves) only if no pitch reaches. Near the "
                                         "other arm it slows down and stops where the arms touch; it may turn the jaw "
                                         "yaw up to 35 deg to keep the wrist camera on the outer side. Rule: the left "
                                         "arm's wrist camera always stays left of its gripper, the right arm's right of "
                                         "its gripper; a pose that needs it on the inner side is refused. The result says "
                                         "when any of this happened. tip: \"center\" puts the point between the "
                                         "fingertips at (x, y, z); \"moving\" puts the motorized jaw's tip there "
                                         "instead (it is slightly shorter than the fixed jaw: use it for thin or flat "
                                         "objects so that jaw touches them; open the gripper only 0.2-0.3 first, wide "
                                         "open that tip is ~9 cm from the fixed jaw).",
     "input_schema": {"type": "object", "properties": {"arm": {"type": "string", "enum": list(SIDES)},
                                                       "x": {"type": "number"}, "y": {"type": "number"},
                                                       "z": {"type": "number"}, "pitch_deg": {"type": "number"},
                                                       "yaw_deg": {"type": ["number", "null"]},
                                                       "tip": {"type": "string", "enum": ["center", "moving"]}},
                      "required": ["arm", "x", "y", "z", "pitch_deg", "yaw_deg", "tip"], "additionalProperties": False}},
    {"name": "gripper", "description": "Set one gripper: opening 0 = closed, 1 = fully open. A close comes back "
                                       "with that arm's wrist camera image taken after the jaws closed: judge from "
                                       "it whether the object is in the jaws.",
     "input_schema": {"type": "object", "properties": {"arm": {"type": "string", "enum": list(SIDES)},
                                                       "opening": {"type": "number"}},
                      "required": ["arm", "opening"], "additionalProperties": False}},
    {"name": "move_arms", "description": "Move BOTH arms in one motion: each tool point goes in a straight line to its "
                                         "own target (same meaning as move_tool: pitch is a preference, yaw null = "
                                         "free, tip for both), and the two motions start and finish together. Use "
                                         "it whenever the arms must act at the same time (lifting or carrying "
                                         "something held by both, two corners of a cloth). Refused as a whole "
                                         "(nothing moves) if either arm cannot make its move or they would collide.",
     "input_schema": {"type": "object", "properties": {"left_x": {"type": "number"}, "left_y": {"type": "number"}, "left_z": {"type": "number"}, "left_pitch_deg": {"type": "number"}, "left_yaw_deg": {"type": ["number", "null"]}, "right_x": {"type": "number"}, "right_y": {"type": "number"}, "right_z": {"type": "number"}, "right_pitch_deg": {"type": "number"}, "right_yaw_deg": {"type": ["number", "null"]},
                                                       "tip": {"type": "string", "enum": ["center", "moving"]}},
                      "required": ["left_x", "left_y", "left_z", "left_pitch_deg", "left_yaw_deg", "right_x",
                                   "right_y", "right_z", "right_pitch_deg", "right_yaw_deg", "tip"],
                      "additionalProperties": False}},
    {"name": "gripper_arms", "description": "Set BOTH grippers in one motion (they open or close at the same time): "
                                            "0 = closed, 1 = fully open. A close comes back with both wrist camera "
                                            "images taken after the jaws closed.",
     "input_schema": {"type": "object", "properties": {"left_opening": {"type": "number"},
                                                       "right_opening": {"type": "number"}},
                      "required": ["left_opening", "right_opening"], "additionalProperties": False}},
    {"name": "home", "description": "Move one arm back to its start pose.",
     "input_schema": {"type": "object", "properties": {"arm": {"type": "string", "enum": list(SIDES)}},
                      "required": ["arm"], "additionalProperties": False}},
    {"name": "move_sequence", "strict": False, "description": "Several motions in ONE call, for a planned series such as hover -> "
                                             "descend -> close -> lift. Each step is planned and checked first "
                                             "(same planning, fallbacks and safety checks as its own tool), each "
                                             "from where the steps before it leave the arms. If ANY step would be "
                                             "refused, NOTHING moves and the result says which step and why. "
                                             "Otherwise all run back to back without pausing. Returns each step's "
                                             "result (text, no images), plus the wrist image of any arm the "
                                             "sequence closed. A step is {\"action\": ...} with the fields of that "
                                             "tool: move_tool {arm, x, y, z, pitch_deg, yaw_deg, tip}, gripper "
                                             "{arm, opening}, home {arm}, gripper_arms {left_opening, "
                                             "right_opening}, move_arms {left: {x, y, z, pitch_deg, yaw_deg}, "
                                             f"right: {{...}}, tip}}. At most {MAX_SEQUENCE_STEPS} steps.",
     "input_schema": {"type": "object", "properties": {"steps": {"type": "array", "items": {"anyOf": _SEQUENCE_STEPS}}},
                      "required": ["steps"], "additionalProperties": False}},
    {"name": "preview_move", "strict": False, "description": "Plan a move_tool WITHOUT moving anything: the same planning and safety "
                                            "checks move_tool runs, then the hand at the goal is measured and drawn. "
                                            "Returns whether move_tool would run or be refused (and why), the pose "
                                            "it would reach, the clearances in mm (fingertips and hand to the table, "
                                            "to the other arm, along the path), and the overhead image with the "
                                            "planned hand drawn in cyan (current hand orange, path white, target "
                                            "red cross) plus a 3x zoom around it. opening: also check the gripper "
                                            "set to this at the goal (e.g. open for a grasp approach), or null. "
                                            "Objects on the table are not in the model: compare the drawn hand with "
                                            "them in the image. ~1-2 s.",
     "input_schema": {"type": "object", "properties": {"arm": {"type": "string", "enum": list(SIDES)},
                                                       "x": {"type": "number"}, "y": {"type": "number"},
                                                       "z": {"type": "number"}, "pitch_deg": {"type": "number"},
                                                       "yaw_deg": {"type": ["number", "null"]},
                                                       "tip": {"type": "string", "enum": ["center", "moving"]},
                                                       "opening": {"type": ["number", "null"]}},
                      "required": ["arm", "x", "y", "z", "pitch_deg", "yaw_deg", "tip", "opening"],
                      "additionalProperties": False}},
    {"name": "locate", "description": "Where an object is: a vision model points at `description` in that camera's "
                                      "image and the pixel is projected to the plane z = height_m. Any object, any "
                                      "camera. Returns [x, y, z] m or an error if it is not visible.",
     "input_schema": {"type": "object", "properties": {"description": {"type": "string"},
                                                       "height_m": {"type": "number"},
                                                       "camera": {"type": "string", "enum": list(CAMS)}},
                      "required": ["description", "height_m", "camera"], "additionalProperties": False}},
    {"name": "done", "description": "Call ONLY when the task is complete, with the evidence from measurements (a "
                                    "fresh image, the gripper's measured opening). The harness checks it; if the check "
                                    "fails you are told why and the session goes on. There is no way to give up: if "
                                    "something does not work, try a different way.",
     "input_schema": {"type": "object", "properties": {"summary": {"type": "string"}},
                      "required": ["summary"], "additionalProperties": False}},
]

# gripper(): a close to <= CLOSE_AT waits for the jaws; the session then shows Claude that arm's wrist image.
# 0.08 is the threshold state()'s note already used (old jaws closed on nothing read 0.06-0.075); not re-measured
# with the Fin-Ray fingers holding the 2 cm cube.
CLOSE_AT = 0.1
GRASP_GATE_M = 0.02    # "#pg" runs: how near a plan_grasp grasp the tool point must be for a close
# The station's own bound on every hand pose it is sent (monitor.py put(): |x|, |y|, |z| <= 0.45 m in the arm's base
# frame). A row past it makes the station refuse the whole answer; on 12-03 20:04 that ended a run (bridge retried).
STATION_POSE_LIMIT_M = 0.45
# The live session has no give-up (user, 12-03 19:5x): done() only claims success, which the harness checks; the run
# ends on success, the step limit, the station's time limit, or the person's Stop.

ROBOT_BRIEF = """You control a real two-arm SO-101 robot on a wooden table. Each arm has 5 joints and a two-jaw gripper
with soft Fin-Ray fingers. The state says which arms you may move ("enabled").
World frame, metres: table top z = 0; x across the table, +y away from the arm bases into the workspace. Arm bases:
left at (-0.116, -0.22), right at (+0.116, -0.22).
Cameras: "overhead" (fixed, above and behind the arms) and "left_wrist" / "right_wrist" (on the grippers), 640 x 480.
There is no depth camera: a position comes from projecting a pixel onto a horizontal plane at a height you choose.
Nothing here says what the arms can reach or how to grasp: find out by trying. Every motion is checked before it
runs; one that is impossible (out of reach, into the table, into the other arm) is refused, nothing moves, and the
refusal says why. Read the results, measurements and fresh images, and adapt.
"""


# What has been learned about this robot lives in skill files (ASPIRE's way), not in the prompt above: every .md in
# skills/ except README.md, read at the start of each run (a promoted note needs no bridge restart). Runs propose new
# notes into skills/proposed/, which only the user promotes. See skills/README.md.
SKILLS_DIR = Path(__file__).resolve().parent / "skills"


def skill_library() -> str:
    files = sorted(f for f in SKILLS_DIR.glob("*.md") if f.name.lower() != "readme.md") if SKILLS_DIR.is_dir() else []
    if not files:
        return ""
    return ("\nSKILL LIBRARY: notes about this robot from earlier runs and measurements, each with its evidence and "
            "status (confirmed = it worked on the real arms; unconfirmed = not yet seen to). Use them where they fit; "
            "what you see and what the robot functions report come first.\n\n"
            + "\n".join(f.read_text().strip() + "\n" for f in files))


SKILL_REPORT_ASK = ("The run is over. For the robot's skill library, write notes from THIS run only: what worked or "
                    "failed on this robot that would help a later run. One bullet each: trigger, what to do, evidence "
                    "(what happened in this run, with the numbers you saw; say what the gripper held beside any reach "
                    "or clearance figure). No universal claims, no limits or give-up rules. If an entry of the skill "
                    "library was used, say whether it held. Reply 'none' if there is nothing new.")


def _without_thinking(messages: list) -> list:
    """The conversation for a call without the session's tools (the skill report): thinking blocks dropped (they are
    bound to the call that made them), tool calls and results as plain text, images kept."""
    def kind(b):
        return b.get("type") if isinstance(b, dict) else getattr(b, "type", None)

    def get(b, k, d=None):
        return b.get(k, d) if isinstance(b, dict) else getattr(b, k, d)

    out = []
    for m in messages:
        c = m.get("content")
        if not isinstance(c, list):
            out.append({"role": m["role"], "content": c})
            continue
        blocks = []
        for b in c:
            k = kind(b)
            if k in ("thinking", "redacted_thinking"):
                continue
            if k == "text":
                blocks.append({"type": "text", "text": get(b, "text", "")})
            elif k == "tool_use":
                blocks.append({"type": "text", "text": f"[called {get(b, 'name')}({json.dumps(get(b, 'input', {}))})]"})
            elif k == "tool_result":
                r = get(b, "content")
                if isinstance(r, str):
                    blocks.append({"type": "text", "text": f"[result: {r[:1500]}]"})
                else:
                    blocks += [x if kind(x) == "image" else {"type": "text", "text": f"[result: {get(x, 'text', '')}]"}
                               for x in (r or [])]
            elif k == "image":
                blocks.append(b)
        if not blocks:
            blocks = [{"type": "text", "text": "(no text)"}]
        if out and out[-1]["role"] == m["role"]:          # keep roles alternating
            out[-1]["content"] += blocks
        else:
            out.append({"role": m["role"], "content": blocks})
    return out


def _propose_skills(coder, system: str, messages: list, result: dict, task: str, log_dir: Path) -> None:
    """The run's model writes skill notes from this run into skills/proposed/<run>.md (never loaded until the user
    promotes them). In a thread after the run, so the arms are not held for it; failures only log."""
    def work():
        try:
            last = str(result.get("output") or "")[-2500:]
            ask = [{"role": "user", "content": [{"type": "text", "text": f"Result: {json.dumps(result.get('done'))}.\n"
                                                                          f"Last program's output:\n{last}\n\n"
                                                                          + SKILL_REPORT_ASK}]}]
            _, text = coder.complete(system, _without_thinking(messages) + ask, label="aspire:skills")
            (SKILLS_DIR / "proposed").mkdir(parents=True, exist_ok=True)
            head = (f"# Proposed from run {log_dir.name}\n\n- task: {task}\n- model: {getattr(coder, 'model', '?')}\n"
                    f"- result: {json.dumps(result.get('done'))}\n- run folder: runs/real/{log_dir.name}\n"
                    f"- status: proposed (not loaded into runs until the user promotes it)\n\n")
            (SKILLS_DIR / "proposed" / f"{log_dir.name}.md").write_text(head + text.strip() + "\n")
        except Exception as e:                                   # budget, network: the run itself is unaffected
            (log_dir / "skill_report_error.txt").write_text(f"{type(e).__name__}: {e}\n")

    if type(coder).__name__ != "MockCoder":
        threading.Thread(target=work, daemon=True, name="skill-report").start()


def _jpeg_block(rgb: np.ndarray) -> dict:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=80)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(buf.getvalue()).decode()}}


def _look_content(ex: RealExecutor, cameras=None, frames: dict | None = None) -> list:
    """Overhead at full size (pixel_to_3d uses its pixels); wrist cameras at half size, enabled arms only.
    ``cameras``: only these (look(cameras=[...])); a single camera asked for alone comes at full size.
    ``frames``: images already taken (else fresh ones)."""
    if cameras:
        bad = [c for c in cameras if c not in CAMS]
        if bad:
            raise ValueError(f"unknown camera {bad}: choose from {list(CAMS)}")
    one = bool(cameras) and len(set(cameras)) == 1
    content = []
    for cam, rgb in (ex.frames() if frames is None else frames).items():
        if cameras and cam not in cameras:
            continue
        if cam != "overhead":
            if cam.split("_")[0] not in ex.enabled and not cameras:
                continue
            if not one:
                rgb = np.ascontiguousarray(rgb[::2, ::2])
        half = cam != "overhead" and not one
        content.append({"type": "text", "text": f"{cam} camera{' (half size)' if half else ''}:"})
        content.append(_jpeg_block(rgb))
    content.append({"type": "text", "text": "commanded state: " + json.dumps(ex.state())})
    return content


def _localize_content(ex: RealExecutor, res: dict) -> list:
    """localize_object's result as tool content: the JSON plus that camera's image with the masks tinted."""
    cam, rgb, found = ex._last_localize
    img = np.asarray(rgb, float).copy()
    tints = ([255, 0, 0], [0, 160, 255], [255, 200, 0])
    for i, f in enumerate(found):                          # candidate 1 red, 2 blue, 3 yellow
        m = np.asarray(f["_mask"], bool)
        img[m] = img[m] * 0.45 + np.array(tints[i % 3], float) * 0.55
    return [{"type": "text", "text": json.dumps(res) + f"\n{cam} with the masks (candidate 1 red, 2 blue, "
                                                       f"3 yellow):"}, _jpeg_block(img.astype(np.uint8))]


def _look_and_find(ex: RealExecutor, args: dict) -> list:
    """look(find=...): one set of fresh frames, shown as look shows them, and SAM3 run on the find camera's frame
    from that same set (one round trip instead of look then localize_object). A failed find does not lose the look."""
    frames = ex.frames()
    content = _look_content(ex, args.get("cameras") or None, frames=frames)
    camera = args.get("find_camera") or "overhead"
    height = args.get("find_height_m")
    try:
        if camera not in CAMS:
            raise ValueError(f"find_camera must be one of {list(CAMS)}")
        if frames.get(camera) is None:
            raise ValueError(f"no frame from camera {camera!r}")
        res = ex.localize_object(args["find"], camera, 0.01 if height is None else float(height), rgb=frames[camera])
        return content + [{"type": "text", "text": f"find {args['find']!r} (localize_object on this {camera} image):"}] \
            + _localize_content(ex, res)
    except Exception as exc:
        return content + [{"type": "text", "text": f"find {args['find']!r} failed: {type(exc).__name__}: {exc}"}]


def run_tool(ex: RealExecutor, name: str, args: dict, locate_fn=None):
    if name == "locate":
        if locate_fn is None:
            raise ValueError("locate is not available in this run")
        return json.dumps(locate_fn(args["description"], args.get("height_m", 0.0), args.get("camera", "overhead")))
    if name == "look":
        if args.get("find"):
            return _look_and_find(ex, args)
        return _look_content(ex, args.get("cameras") or None)
    if name == "find_color":
        return json.dumps(ex.find_color(args["camera"], args["color"]))
    if name == "pixel_to_3d":
        return json.dumps(ex.pixel_to_3d(args["camera"], args["u"], args["v"], args.get("height_m", 0.0)))
    if name == "refine":
        return json.dumps(ex.refine(args["arm"], args["color"], args["height_m"], args.get("near_xy")))
    if name == "plan_grasp":
        return json.dumps(ex.plan_grasp(args["arm"], args["near_xy"], args.get("color"), args.get("method", "both"),
                                        args.get("description")))
    if name == "localize_object":
        res = ex.localize_object(args["description"], args.get("camera", "overhead"), args.get("height_m", 0.01))
        return _localize_content(ex, res)
    if name == "move_tool":
        return ex.move_tool(args["arm"], args["x"], args["y"], args["z"], args.get("pitch_deg", 90.0), args.get("yaw_deg"),
                            args.get("tip", "center"))
    if name == "gripper":
        out = ex.gripper(args["arm"], args["opening"])
        if out.startswith("REFUSED") or args["opening"] > CLOSE_AT:
            return out
        rgb = ex.frames().get(f"{args['arm']}_wrist")
        if rgb is None:
            return out + "; no wrist image from the station"
        return [{"type": "text", "text": out + f"; {args['arm']}_wrist camera after the close (is the object in the "
                                               f"jaws?):"}, _jpeg_block(rgb)]
    if name == "home":
        return ex.home(args["arm"])
    if name == "preview_move":
        res = ex.preview_move(args["arm"], args["x"], args["y"], args["z"], args.get("pitch_deg", 90.0),
                              args.get("yaw_deg"), args.get("tip", "center"), args.get("opening"))
        content = [{"type": "text", "text": "PREVIEW, nothing moved: " + json.dumps(res)}]
        for label, img in (ex.preview_images() if res.get("ok") or res.get("end") else []):
            content += [{"type": "text", "text": label + ":"}, _jpeg_block(img)]
        return content
    if name == "move_sequence":
        res = ex.run_sequence(list(args["steps"]))
        text = json.dumps({k: v for k, v in res.items() if k != "closed"})
        frames = ex.frames() if res.get("closed") else {}
        content = [{"type": "text", "text": text}]
        for a in res.get("closed") or []:
            if frames.get(f"{a}_wrist") is not None:
                content += [{"type": "text", "text": f"{a}_wrist after the close (is the object in the jaws?):"},
                            _jpeg_block(frames[f"{a}_wrist"])]
        return text if len(content) == 1 else content
    if name == "move_arms":
        tip = args.get("tip", "center")
        spec = {a: {"x": args[f"{a}_x"], "y": args[f"{a}_y"], "z": args[f"{a}_z"],
                    "pitch_deg": args.get(f"{a}_pitch_deg", 90.0), "yaw_deg": args.get(f"{a}_yaw_deg"), "tip": tip}
                for a in SIDES}
        return ex.move_arms(spec["left"], spec["right"])
    if name == "gripper_arms":
        out = ex.gripper_arms(args["left_opening"], args["right_opening"])
        closing = [a for a in SIDES if args[f"{a}_opening"] <= CLOSE_AT]
        if out.startswith("REFUSED") or not closing:
            return out
        content = [{"type": "text", "text": out + "; wrist cameras after the close (is the object in the jaws?):"}]
        frames = ex.frames()
        for a in closing:
            if frames.get(f"{a}_wrist") is not None:
                content += [{"type": "text", "text": f"{a}_wrist:"}, _jpeg_block(frames[f"{a}_wrist"])]
        return content
    raise ValueError(f"unknown tool {name!r}")


ASPIRE_SESSION_SYSTEM = (
    "You are the System-2 agent of an ASPIRE robot harness: one continuous session on the real arms, from the task "
    "until done(). Act through the tools one step at a time and keep going from wherever the robot and the objects "
    "are now. The run starts with your first tool call: nothing has been tried in it yet, and where the arms are "
    "at the start says nothing about earlier attempts. Within the run nothing is reset between your attempts and "
    "nothing you found out is forgotten. There is no giving up: done() is only for a completed task (the harness "
    "checks it). When an approach does not work, try a different one: another grasp point, the other arm or both "
    "arms, another way to do the task, or first moving the object to where the arms reach. There is no hidden time, "
    "step or cost budget for you to ration: the person or the harness ends the run, so spend your effort on making "
    "the task work. "
    "After a motion that "
    "matters (a descent, a close, a lift, a release) look() before deciding the next step. When something does not "
    "work, look at why (the wrist camera at that moment, the measured gripper and tool position), change one thing "
    "based on what you saw, and try again; do not redo steps that already worked and do not go home unless an arm "
    "is in the way. The arms can act separately (move_tool, gripper: one arm at a time) or together (move_arms, "
    "gripper_arms: both in one motion, starting and finishing at the same time). When you already know the next "
    "few motions (hover, descend, close, lift), send them as one move_sequence: all are checked before any moves, "
    "and it saves a round trip per motion. Reason briefly between calls.\n\n")


def _show_reasoning(ex, step: int, content, log_dir: Path, *, header: str | None = None,
                    with_text: bool = True, log_name: str = "aspire_reasoning.jsonl") -> None:
    """Claude's summarized thinking (and its text, unless with_text=False: a program's text is the code, shown on its
    own) for one step or program: to the station page's terminal and the run log."""
    say = getattr(ex, "console", None)
    rows = []
    for b in content or []:
        kind = b.get("type") if isinstance(b, dict) else getattr(b, "type", None)
        get = (lambda k: b.get(k, "")) if isinstance(b, dict) else (lambda k: getattr(b, k, ""))
        if kind == "thinking" and (get("thinking") or "").strip():
            rows.append(("thinks", get("thinking").strip()))
        elif with_text and kind == "text" and (get("text") or "").strip():
            rows.append(("says", get("text").strip()))
    if say:
        say(header or f"--- step {step}")
        if not rows:
            say("[thinks] (no thinking returned for this call)")
        for kind, text in rows:
            for i, line in enumerate(text.splitlines()):
                if line.strip():
                    say(f"{'[thinks]' if kind == 'thinks' else '[says]'} {line}" if i == 0 else f"         {line}")
    if rows:
        with open(log_dir / log_name, "a") as f:
            f.write(json.dumps({"step": step, "reasoning": [{"kind": k, "text": t} for k, t in rows]}) + "\n")


def aspire_agent(ex: RealExecutor, task: str, coder, log_dir: Path, *, max_steps: int = 150, status=None,
                 locate_fn=None) -> dict:
    """ASPIRE System-2 session: Claude acts through the tools, seeing the result of each, until a done() that the
    harness check accepts, or max_steps. One conversation for the whole run; skill notes are proposed at the end."""
    system = ASPIRE_SESSION_SYSTEM + ROBOT_BRIEF + skill_library()
    tools = TOOLS if locate_fn else [t for t in TOOLS if t["name"] != "locate"]
    rule = (" (In this run the gripper closes only at a grasp position returned by plan_grasp for that arm, within "
            f"{GRASP_GATE_M * 100:.0f} cm.)" if ex.require_plan_grasp else "")
    messages = [{"role": "user", "content": [{"type": "text", "text": f"Task: {task}{rule}"}] + _look_content(ex)}]
    result: dict = {"success": False, "summary": "", "steps": 0}
    nudged = False
    attempts = 0                                           # grasp closes made in this run
    moved = False
    try:
        for step in range(1, max_steps + 1):
            result["steps"] = step
            if status:
                status(f"aspire: step {step}/{max_steps}")
            content = coder.complete_tools(system, messages, tools, label=f"aspire:step{step}")
            messages.append({"role": "assistant", "content": content})
            _show_reasoning(ex, step, content, log_dir)
            calls = [b for b in content if getattr(b, "type", None) == "tool_use"]
            if not calls:                                  # no giving up by going quiet either: keep it working
                nudged = True
                messages.append({"role": "user", "content": "Keep going: act with the tools. done() is only for a "
                                                            "completed task; if this approach is not working, try "
                                                            "a different one."})
                continue
            nudged = False
            results = []
            for call in calls:
                args = dict(call.input or {})
                if call.name == "done":
                    (log_dir / "aspire_done.json").write_text(json.dumps(args, indent=1))
                    ok, evidence = check_done(ex, task, locate_fn, coder)
                    if getattr(ex, "console", None):
                        ex.console(f"=== harness check of done(): {evidence}")
                    if ok is not False:
                        result.update(success=True, summary=args.get("summary", ""), done=args,
                                      verified={"ok": ok, "evidence": evidence})
                        return result
                    out, err = (f"done() NOT accepted: the harness checked the robot and the task is not done: "
                                f"{evidence}. Work out from the images what happened and carry on."), True
                else:
                    try:
                        out = run_tool(ex, call.name, args, locate_fn)
                        if call.name in ("move_tool", "gripper", "move_arms", "gripper_arms") and \
                                not str(out).startswith("REFUSED"):
                            moved = True
                            if call.name == "gripper" and float(args.get("opening", 1)) <= CLOSE_AT:
                                attempts += 1
                            if call.name == "gripper_arms":
                                attempts += sum(float(args[f"{a}_opening"]) <= CLOSE_AT for a in SIDES)
                        if call.name == "move_sequence" and '"ran": true' in (
                                out if isinstance(out, str) else out[0]["text"]):
                            moved = True
                            for st in args.get("steps", []):
                                if st.get("action") == "gripper" and float(st.get("opening", 1)) <= CLOSE_AT:
                                    attempts += 1
                                if st.get("action") == "gripper_arms":
                                    attempts += sum(float(st.get(f"{a}_opening", 1)) <= CLOSE_AT for a in SIDES)
                        err = False
                    except RunAborted:
                        raise
                    except Exception as exc:
                        out, err = f"error: {type(exc).__name__}: {exc}", True
                text = out if isinstance(out, str) else " ".join(
                    b["text"] for b in out if b.get("type") == "text" and not b["text"].startswith("commanded state"))
                with open(log_dir / "aspire_steps.jsonl", "a") as f:
                    f.write(json.dumps({"step": step, "tool": call.name, "input": args,
                                        "result": text + ("" if isinstance(out, str) else " [+ images]")}) + "\n")
                if getattr(ex, "console", None):
                    ex.console(f"> {call.name}({json.dumps(args)[1:-1]})  ->  {text[:300]}"
                               + ("" if isinstance(out, str) else " [+ images]"))
                results.append({"type": "tool_result", "tool_use_id": call.id, "content": out, "is_error": err})
            messages.append({"role": "user", "content": results})
        result.update(summary=f"step limit ({max_steps}) reached")
        return result
    finally:
        # A run that ends on a tool call (done, abort) leaves it unanswered: answer it, or the skill-notes request
        # that replays this conversation is rejected ("tool_use ids were found without tool_result blocks").
        last = messages[-1] if messages else None
        if last and last["role"] == "assistant":
            ids = [b.id for b in last["content"] if getattr(b, "type", None) == "tool_use"]
            if ids:
                messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": i,
                                                              "content": "the run ended here"} for i in ids]})
        if len(messages) > 1:
            _propose_skills(coder, system, list(messages), {"done": {"success": result.get("success"),
                                                                     "summary": result.get("summary")},
                                                            "output": ""}, task, log_dir)


# ------------------------------------------------------------------------------------------------ CaP-X program
CAPX_API = '''look() -> dict
  Per arm: commanded and measured tool position, commanded and measured gripper opening, "enabled" (no images).
find_color(camera, color) -> list[dict]
  Coloured blobs in a camera's current image, largest first: {"centroid_px": [u, v], "box_px": [u0, v0, u1, v1],
  "area_px"}. Cameras: "overhead", "left_wrist", "right_wrist". Colours: red, orange, yellow, green, blue, purple, grey.
locate(description, height_m, camera="overhead") -> [x, y, z]
  Where an object is: a vision model points at `description` in that camera's image and the pixel is projected to
  the plane z = height_m. Any camera, any object. Raises ValueError if it is not visible.
pixel_to_3d(camera, u, v, height_m) -> [x, y, z]
  World point where a pixel's ray meets the plane z = height_m (table top z = 0).
refine(arm, color, height_m, near_xy=None) -> [x, y, z]
  Re-measure a coloured object with the arm's wrist camera (the arm above it, the camera looking down). near_xy picks
  the blob nearest that point.
localize_object(description, camera="overhead", height_m=0.01) -> dict
  SAM3 finds `description` (any words) in that camera's current image: {"candidates": [{centre [x, y, z] on the plane
  z = height_m, footprint_xy_m, footprint_min_xy, footprint_max_xy, pixel_box, pixels, sam3_score}, ...]} best first.
  SAM3 always returns guesses, even for things not in view: check them against find_color / an image. ~1.5 s.
plan_grasp(arm, near_xy, color=None, method="both", description=None) -> dict
  Grasps from depth: hovers the arm's wrist camera at 5 points ~9 cm above near_xy (the arm MOVES), Depth Anything 3,
  the object cut out by SAM3 with `description` (or by color; else what stands on the table within 6 cm), then
  Contact-GraspNet ("graspnet") and/or
  a geometric top-down grasp ("top-down"). Returns {"object": {centre, size_xyz_m, top_z, ...}, "graspnet": [grasp,
  ...] or a reason, "top_down": [...]}; a grasp is {position, pitch_deg, yaw_deg, width_m, score, arm}: use it as
  move_tool(arm, *position, pitch_deg, yaw_deg) after a hover 6 cm above it. ~10-20 s.
move_tool(arm, x, y, z, pitch_deg=90, yaw_deg=None, tip="center") -> str
  Straight-line move of the tool point (between the fingertips). tip="moving" puts the MOTORIZED jaw's tip at
  (x, y, z) instead: that jaw is slightly shorter than the fixed one, so for thin or flat objects (paper, cloth, a pen
  lying flat) aim the motorized tip onto the object with tip="moving" and close from there. Open only a little first
  (gripper 0.2-0.3): wide open, the motorized tip is ~9 cm from the fixed jaw and sweeps a long arc as it closes. pitch_deg = finger angle below horizontal (90 =
  straight down), yaw_deg = world yaw of the jaw axis or None. Returns "queued: ..." (it runs in order with the other
  motions; look/find_color/locate wait for them to finish first). If the move is impossible it RAISES
  ValueError("REFUSED ...: reason") and nothing moves: catch it and try something else, or let it end the program
  (you then get the trace). pitch_deg is a preference: if that pitch is impossible it uses the nearest pitch that
  works (5-deg steps) and the result says which; it refuses only when no pitch reaches the point.
  Near the other arm it slows and stops where the arms touch; it may turn the jaw yaw up to 35 deg to keep the wrist
  camera on the outer side (the result says when). gripper() and home() raise the same way.
gripper(arm, opening) -> str
  0 = closed, 1 = fully open. A close (opening <= 0.1) waits for the jaws. Whether something is held: look at that
  arm's wrist camera (find_color / locate on "<arm>_wrist", or lift and look again), not at the opening.
home(arm) -> str
  Back to the start pose.
move_arms(left, right) -> str
  BOTH arms in one motion, starting and finishing together: left / right are dicts {"x", "y", "z", "pitch_deg": 90,
  "yaw_deg": None, "tip": "center"} with move_tool's meaning. Raises like move_tool if either arm cannot move or they
  would collide (nothing moves). Use it when the arms must act at the same time.
gripper_arms(left_opening, right_opening) -> str
  Both grippers in one motion.
done(success, summary) -> None
  Call at the end: whether the goal is achieved, judged from measurements (images, gripper), and the evidence.
'''


def capx_prompt(task: str) -> str:
    return (f"\nYou are controlling a real two-arm SO-101 robot with the APIs described below.\n{ROBOT_BRIEF}\n"
            f"Goal: {task}\nWrite one Python program that completes the goal: check every move_tool result and adapt "
            "when it is REFUSED. You may write python code comments for reasoning but "
            "ONLY write the executable Python code and do not write it in code fences. The functions (APIs) below are "
            "already imported to the environment. If you want to use numpy, you need to import it explicitly.\n"
            + skill_library() + "APIs:\n" + CAPX_API)


RPC_STUB = r'''
import json, sys
_out = sys.__stdout__
def _call(name, *args):
    _out.write(json.dumps({"call": name, "args": list(args)}) + "\n"); _out.flush()
    reply = json.loads(sys.stdin.readline())
    if "error" in reply:
        raise ValueError(reply["error"])
    return reply["result"]
def look(): return _call("look")
def find_color(camera, color): return _call("find_color", camera, color)
def refine(arm, color, height_m, near_xy=None): return _call("refine", arm, color, height_m, near_xy)
def plan_grasp(arm, near_xy, color=None, method="both", description=None): return _call("plan_grasp", arm, list(near_xy), color, method, description)
def localize_object(description, camera="overhead", height_m=0.01): return _call("localize_object", description, camera, height_m)
def locate(description, height_m=0.0, camera="overhead"): return _call("locate", description, height_m, camera)
def pixel_to_3d(camera, u, v, height_m=0.0): return _call("pixel_to_3d", camera, u, v, height_m)
def move_tool(arm, x, y, z, pitch_deg=90.0, yaw_deg=None, tip="center"): return _call("move_tool", arm, x, y, z, pitch_deg, yaw_deg, tip)
def gripper(arm, opening): return _call("gripper", arm, opening)
def home(arm): return _call("home", arm)
def move_arms(left, right): return _call("move_arms", left, right)
def gripper_arms(left_opening, right_opening): return _call("gripper_arms", left_opening, right_opening)
def done(success, summary=""): return _call("done", bool(success), str(summary))
'''


def program_sandbox_mode() -> str:
    """Where model-written programs may run: "macos" (sandbox-exec), "wsl" (the Windows laptop: bubblewrap inside
    WSL), "bwrap" (Linux), "none" (only with SO101_ALLOW_UNSANDBOXED=1) or "refuse". Same rule as PyRUA's cells."""
    from .pyrua_agent import sandbox_mode

    return sandbox_mode()


def _program_script(code: str) -> str:
    # print() goes to stderr as it happens (stdout is the robot-call pipe), so the page can show it live.
    return (RPC_STUB + "\nimport contextlib as _cl\nsys.stderr.reconfigure(line_buffering=True)\n"
            "with _cl.redirect_stdout(sys.stderr):\n    exec(compile(" + repr(code) + ", 'program', 'exec'), {**globals()})\n")


def _program_sandbox(code: str) -> tuple[list[str], Path, dict]:
    """(argv, workdir, extra Popen kwargs) that run ``code`` with no network and no access beyond its robot-call
    pipe. Refuses where there is no sandbox: unsandboxed, a program would reach the station on 127.0.0.1:8104 and so
    the arms, past every check."""
    import tempfile
    import uuid

    from .sandbox import PROFILE, _scratch

    mode = program_sandbox_mode()
    if mode == "refuse":
        raise RuntimeError(f"program mode needs a sandbox and there is none for {sys.platform} here "
                           "(SO101_PYRUA_SANDBOX=macos|wsl|bwrap): use ASPIRE steps mode")
    if mode == "wsl":                              # the Windows laptop: bubblewrap inside WSL (no /mnt/c automount)
        from .pyrua_agent import WSL_DISTRO, WSL_USER

        rid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        unc = Path(rf"\\wsl.localhost\{WSL_DISTRO}\home\{WSL_USER}\so101\capx")
        (unc / rid).mkdir(parents=True, exist_ok=True)
        launcher = (Path(__file__).parent / "bwrap_program.sh").read_bytes().replace(b"\r\n", b"\n")
        (unc / "bwrap_program.sh").write_bytes(launcher)
        (unc / rid / "program.py").write_bytes(_program_script(code).encode("utf-8"))
        h = f"/home/{WSL_USER}/so101"
        py = os.environ.get("SO101_PYRUA_WSL_PYTHON", f"{h}/.venv-vision/bin/python")
        cmd = ["wsl.exe", "-d", WSL_DISTRO, "-u", WSL_USER, "--", "sh", f"{h}/capx/bwrap_program.sh",
               f"{h}/bin/bwrap", py, f"{h}/capx/{rid}"]
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONUTF8": "1",
               **({"SYSTEMROOT": os.environ["SYSTEMROOT"]} if "SYSTEMROOT" in os.environ else {})}
        return cmd, unc / rid, {"env": env, "encoding": "utf-8"}
    workdir = Path(tempfile.mkdtemp(prefix="so101-real-", dir=_scratch())).resolve()
    script = workdir / "program.py"
    script.write_text(_program_script(code))
    if mode == "bwrap":
        import shutil

        bwrap = os.environ.get("SO101_BWRAP") or shutil.which("bwrap") or str(Path.home() / "so101/bin/bwrap")
        return (["sh", str(Path(__file__).parent / "bwrap_program.sh"), bwrap, sys.executable, str(workdir)],
                workdir, {"env": {"PATH": "/usr/bin:/bin"}})
    cmd = [sys.executable, "-I", str(script)]
    if mode == "macos":
        cmd = ["/usr/bin/sandbox-exec", "-p", PROFILE.format(workdir=workdir)] + cmd
    return cmd, workdir, {"env": {"PATH": "/usr/bin:/bin"}}


def capx_program(ex: RealExecutor, code: str, locate_fn, log_dir: Path) -> dict:
    """Run a CaP-X program in the no-network sandbox; its robot calls come back over a JSON pipe. ``ex.console(line)``
    (optional, set by the bridge) gets the program's output and each robot call as they happen."""
    import threading

    say = getattr(ex, "console", None) or (lambda line: None)
    cmd, workdir, popen_kw = _program_sandbox(code)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            bufsize=1, **popen_kw)
    err_lines: list[str] = []

    def _read_err():
        for line in proc.stderr:
            err_lines.append(line)
            say(line.rstrip("\n"))

    reader = threading.Thread(target=_read_err, daemon=True)
    reader.start()
    ex.pipeline = True                     # a program queues its motions back to back
    calls, finished = 0, None
    try:
        for line in proc.stdout:
            req = json.loads(line)
            name, args = req["call"], req["args"]
            calls += 1
            try:
                if name == "look":
                    result = ex.state()
                elif name == "done":
                    ex.drain()
                    finished = {"success": bool(args[0]), "summary": args[1] if len(args) > 1 else ""}
                    result = "ok"
                elif name == "locate":
                    result = locate_fn(*args)
                else:
                    result = getattr(ex, name)(*args)
                if isinstance(result, str) and result.startswith("REFUSED"):
                    reply = {"error": result}       # raises ValueError in the program: no blind continuation
                else:
                    reply = {"result": result}
            except RunAborted:
                proc.kill()
                raise
            except Exception as exc:
                reply = {"error": f"{type(exc).__name__}: {exc}"}
            with open(log_dir / "capx_calls.jsonl", "a") as f:
                f.write(json.dumps({"call": name, "args": args, "reply": reply}) + "\n")
            shown = reply["error"] if "error" in reply else reply["result"]
            shown = shown if isinstance(shown, str) else json.dumps(shown)
            say(f"> {name}({', '.join(json.dumps(a) for a in args)})  ->  {'ERROR ' if 'error' in reply else ''}"
                f"{shown[:200]}")
            proc.stdin.write(json.dumps(reply) + "\n")
            proc.stdin.flush()
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
        ex.pipeline = False
    ex.drain()                             # the program's last motions finish before it counts as ended
    reader.join(timeout=5)
    stderr = "".join(err_lines)[-4000:]
    out = {"ok": proc.returncode == 0, "calls": calls, "output": stderr, "done": finished}
    if finished:
        out.update(finished)
    return out


# ------------------------------------------------------------------------------------------------ ASPIRE programs
ASPIRE_PROGRAM_SYSTEM = ("You write Code-as-Policy programs for an ASPIRE robot harness and debug them on the real robot. "
                         "A program is plain Python with the robot functions below already defined; it runs straight "
                         "through on the real arms (no LLM between its steps), so write the WHOLE task: perceive, act, "
                         "check results (move_tool returns 'REFUSED ...' when a move is not possible: adapt), and "
                         "call done(success, summary) at the end. Decide success from a measurement that the goal "
                         "holds (where the object is now in a fresh image, the gripper's measured opening), never "
                         "from whether moves were accepted; the harness checks done(True) the same way and sends the "
                         "task back if it does not hold. print() what you measure: you get the output and the "
                         "call trace back if it fails, to write a fixed program that continues from the robot's current "
                         "state. Reply with ONE complete program in a ```python block.\n\n" + ROBOT_BRIEF +
                         "\nRobot functions:\n" + CAPX_API)


# "Put/place the red cube in(to)/on the grey box": the object's colour and the target, for checking done(True).
_PLACE_TASK = re.compile(r"\b(?:put|place|move|drop|transfer)\s+the\s+(\w+)\s+(.+?)\s+"
                         r"(?:in|into|inside|on|onto|on top of)\s+the\s+(.+?)\s*\.?\s*$", re.I)
TARGET_HALF_M = 0.055       # half the 10 cm box plus ~0.5 cm; the overhead camera is good to ~1 cm (skills/localize.md)
CHECK_HEIGHT_M = 0.015      # project the object and the target at the same height so their biases mostly cancel


JUDGE_SYSTEM = ("You check whether a robot task is finished, from camera images alone. You have not seen how the "
                "robot worked and you are not the robot's agent. Judge only what the images show now; the arms may "
                "block part of the view. Be strict: a partial or half-done result is not done. Reply with the first "
                "line exactly 'DONE: yes', 'DONE: no' or 'DONE: unsure', then one or two sentences on what you see.")


def judge_goal(ex: RealExecutor, task: str, coder) -> tuple[bool | None, str]:
    """A second opinion for any task: a separate Claude call that has not seen the run looks at fresh images."""
    if coder is None or not hasattr(coder, "complete"):
        return None, "no judge: unchecked"
    if getattr(ex, "pipeline", False):
        ex.drain()
    wait_fresh_frames(ex.grabber, CAMS, cap_s=0.5)         # frames from after the last motion
    imgs = [b for b in _look_content(ex) if not (b.get("type") == "text" and b["text"].startswith("commanded"))]
    try:
        _, text = coder.complete(JUDGE_SYSTEM, [{"role": "user", "content": [
            {"type": "text", "text": f"Task: {task}\nIs it done? Current camera images:"}] + imgs}],
            label="aspire:judge")
    except Exception as exc:
        return None, f"judge could not run ({type(exc).__name__}: {exc})"
    m = re.search(r"DONE:\s*(yes|no|unsure)", text or "", re.I)
    why = (text or "").strip().replace("\n", " ")[:400]
    if not m:
        return None, f"judge gave no verdict: {why}"
    verdict = m.group(1).lower()
    if verdict == "unsure":                                # usually the arms block the view: look again
        return False, (f"independent judge could not tell from the images ({why}); move the arms out of the "
                       "overhead camera's view and call done again")
    return verdict == "yes", f"independent judge (fresh images): {why}"


def check_done(ex: RealExecutor, task: str, locate_fn, coder) -> tuple[bool | None, str]:
    """done(True): the measured check where it applies, else (or when it cannot decide) the independent judge.
    With the bridge, the run's own independent check (ex.done_gate: the same one verify.json grades with)."""
    gate = getattr(ex, "done_gate", None)
    if gate is not None:
        return gate()
    ok, evidence = verify_goal(ex, task, locate_fn) if locate_fn else (None, "no locate")
    if ok is not None:
        return ok, evidence
    ok2, evidence2 = judge_goal(ex, task, coder)
    return ok2, evidence2 if ok2 is not None else f"{evidence}; {evidence2}"


def verify_goal(ex: RealExecutor, task: str, locate_fn) -> tuple[bool | None, str]:
    """Check a program's done(True) on the robot itself. True/False with the evidence, or None when this task has
    no check (or it could not be made), and then done(True) stands."""
    m = _PLACE_TASK.search(task.strip())
    if not m or m.group(1).lower() not in COLOR_RANGES:
        return None, "no automatic check for this task"
    color, target = m.group(1).lower(), m.group(3)
    ex.drain()
    wait_fresh_frames(ex.grabber, ("overhead",), cap_s=0.5)   # a camera frame taken after the last motion
    try:
        blobs = ex.find_color("overhead", color)
        goal = locate_fn(target, CHECK_HEIGHT_M, "overhead")
    except Exception as exc:
        return None, f"check could not run ({type(exc).__name__}: {exc})"
    if not blobs:
        return None, f"no {color} blob in the overhead image (hidden by the {target}'s walls or held?): unchecked"
    obj = ex.pixel_to_3d("overhead", *blobs[0]["centroid_px"], CHECK_HEIGHT_M)
    dx, dy = obj[0] - goal[0], obj[1] - goal[1]
    where = (f"overhead: largest {color} blob at pixel {blobs[0]['centroid_px']} -> x={obj[0]:.3f}, y={obj[1]:.3f}; "
             f"{target} at x={goal[0]:.3f}, y={goal[1]:.3f}; {math.hypot(dx, dy) * 100:.1f} cm apart")
    if max(abs(dx), abs(dy)) <= TARGET_HALF_M:
        return True, where + f": inside the {target}"
    return False, where + f": NOT inside the {target}"


def _trace(log_dir: Path, start: int, limit: int = 40) -> str:
    path = log_dir / "capx_calls.jsonl"
    if not path.exists():
        return "(no robot calls)"
    lines = path.read_text().splitlines()[start:]
    return "\n".join(lines[-limit:])


def aspire_program_agent(ex: RealExecutor, task: str, coder, log_dir: Path, locate_fn, *, rounds: int = 3,
                         status=None) -> dict:
    """ASPIRE on the real rig: Claude writes a program, it runs continuously on the arms, and on failure Claude gets
    the call trace, the output and fresh images, and writes the next program from the current state."""
    system = ASPIRE_PROGRAM_SYSTEM + skill_library()           # the library as it is when the run starts
    messages = [{"role": "user", "content": [{"type": "text", "text": f"Task: {task}"}] + _look_content(ex)}]
    result: dict = {}
    try:
        return _aspire_rounds(ex, task, coder, log_dir, locate_fn, rounds, status, system, messages, result)
    finally:
        if len(messages) > 1:
            _propose_skills(coder, system, list(messages), result, task, log_dir)


def _aspire_rounds(ex, task, coder, log_dir, locate_fn, rounds, status, system, messages, result) -> dict:
    from .agents import _python_block

    for r in range(1, rounds + 1):
        if status:
            status(f"aspire: writing program {r}/{rounds}")
        if r > 1 and getattr(ex, "console", None):
            ex.console(f"=== program {r - 1} did not finish the task: Claude is writing program {r}/{rounds}")
        content, text = coder.complete(system, messages, label=f"aspire:program{r}")
        _show_reasoning(ex, r, content, log_dir, header=f"--- Claude's thinking for program {r}", with_text=False)
        messages.append({"role": "assistant", "content": content})
        code = _python_block(text)
        (log_dir / f"aspire_program{r}.py").write_text(code)
        if getattr(ex, "on_program", None):
            ex.on_program(r, code)                 # the bridge shows it on the station page
        calls_before = len((log_dir / "capx_calls.jsonl").read_text().splitlines()) if (log_dir / "capx_calls.jsonl").exists() else 0
        if status:
            status(f"aspire: running program {r}/{rounds}")
        result.clear()
        result.update(capx_program(ex, code, locate_fn, log_dir))
        result["round"] = r
        rejected = ""
        if result.get("done") and result.get("success"):
            ok, evidence = check_done(ex, task, locate_fn, coder)
            result["verified"] = {"ok": ok, "evidence": evidence}
            if getattr(ex, "console", None):
                ex.console(f"=== harness check of done(True): {evidence}")
            if ok is not False:
                return result
            result["success"] = False
            result["summary"] = f"done(True) rejected by the harness check: {evidence}"
            rejected = (f"The program called done(True), but the harness checked the robot and the task is NOT done: "
                        f"{evidence}. Do not trust that program's success; work out from the images what happened "
                        "(missed grasp? dropped on the way?) and continue from here.\n")
        if r < rounds:
            feedback = (rejected + f"Program {r} result: finished={result['ok']}, done() = {result.get('done')}.\n"
                        f"Output / error:\n{result['output'][-2500:]}\nLast robot calls (call, args, reply):\n"
                        f"{_trace(log_dir, calls_before)}\nCurrent camera images and state follow. Write the next "
                        "complete program, continuing from where the robot is now.")
            messages.append({"role": "user", "content": [{"type": "text", "text": feedback}] + _look_content(ex)})
    return result
