"""A station made of the MuJoCo twin, for sim episodes of the live harnesses on the Mac.

It plays the station's part for a RealExecutor: takes the queued rows the way the station does (30 per request),
drives the twin's joints and grippers with them (20 Hz rows, physics stepped in between), renders the three cameras
into the executor's grabber, and reports measured tool poses and openings. Everything above it (planning, safety
checks, the agents, PyRUA's sandboxed cells) is the code that runs on the real arms. Ground truth stays host-side:
``success()`` is the twin task's own predicate, never shown to the agent.
"""

from __future__ import annotations

import io
import threading
import time

import numpy as np

from ..twin import So101Twin
from .live_agent import CAMS, DT, ROWS_PER_REQUEST, SIDES


class Grabber:
    def __init__(self):
        self.latest: dict = {}


class TwinStation:
    def __init__(self, task: str = "pick_place", seed: int = 0):
        # Every twin call (build, physics, rendering) happens on the station thread: macOS CGL renders only on the
        # thread that made its GL context, and a render from another thread hangs.
        self.task_name, self.seed = task, seed
        self.twin = None
        self.grabber = Grabber()
        self.ex = None
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self.lock = threading.Lock()
        self.error: str | None = None
        self.language = ""
        self._success = False

    def attach(self, ex, start_q: dict, start_grip: dict | None = None) -> "TwinStation":
        """Start the station thread: it builds the twin, puts its arms where the executor thinks they start and
        serves the executor's rows. Returns once the first frames are in the grabber."""
        self.ex, self._start = ex, (start_q, start_grip or {})
        self._thread = threading.Thread(target=self._serve, daemon=True, name="twin-station")
        self._thread.start()
        if not self._ready.wait(timeout=120) or self.error:
            raise RuntimeError(f"twin station did not start: {self.error}")
        return self

    def _setup(self) -> None:
        self.twin = So101Twin(self.task_name)
        self.twin.reset(seed=self.seed)
        self.language = self.twin.task.language
        start_q, start_grip = self._start
        for s in SIDES:
            self.twin.set_arm_joints(s, start_q[s], gripper=start_grip.get(s, 1.0))
            self.twin.command(s, start_q[s], start_grip.get(s, 1.0))
        self.twin.step(int(0.5 * self.twin.control_hz))
        self.render()
        self._ready.set()

    def render(self) -> None:
        from PIL import Image

        with self.lock:
            for cam in CAMS:
                buf = io.BytesIO()
                Image.fromarray(self.twin.render(cam)).save(buf, format="JPEG", quality=90)
                self.grabber.latest[cam] = (time.time(), buf.getvalue())

    def _reading(self) -> dict:
        out = {}
        for s in SIDES:
            p_world = self.ex.twin.kinematics[s].fk(self.twin.q(s))[0]
            out[f"state.{s}_eef_xyz"] = np.asarray(self.ex.rig.to_base(s, p_world), float).tolist()
            out[f"state.{s}_grip"] = [float(self.twin.gripper_opening(s))]
        return out

    def _serve(self) -> None:
        try:
            self._setup()
            self._loop()
        except Exception:
            import traceback

            self.error = traceback.format_exc()
            self._ready.set()
            print("twin station stopped:\n" + self.error, flush=True)

    def _loop(self) -> None:
        ticks = max(1, int(round(DT * self.twin.control_hz)))
        while not self._stop.is_set():
            ex = self.ex
            with ex.cv:
                entries = list(ex.queue)[:ROWS_PER_REQUEST]
            ex.on_request(self._reading())
            ex.accepted()
            with self.lock:
                for q, g, _pose in entries:
                    for s in SIDES:
                        self.twin.command(s, np.asarray(q[s], float), float(g[s]))
                    self.twin.step(ticks)
                if not entries:
                    self.twin.step(ticks)
            self._success = bool(self.twin.task.success_now(self.twin))
            self.render()
            if not entries:
                time.sleep(0.02)

    def success(self) -> bool:
        """The twin task's predicate at the station's last step (host-side ground truth)."""
        return self._success

    def close(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        if self.ex is not None:                    # the executor's last request is answered: nothing waits on it
            with self.ex.cv:
                self.ex.consumed = self.ex.enqueued
                self.ex.cv.notify_all()
