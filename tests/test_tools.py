"""The harness-agnostic toolkit (so101_adapter.tools): no harness imports, neutral specs, twin and station robots,
and the SAM3 wire format. No LLM calls, no network beyond a localhost fake."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from so101_adapter import So101Twin
from so101_adapter.tools import (ColorSegmenter, Sam3Segmenter, Toolkit, TwinRobot, call, make_segmenter,
                                 python_api_doc)

HARNESS_MODULES = ("cap_harness", "capx", "harness")


def test_toolkit_imports_no_harness():
    code = ("import sys, so101_adapter.tools, so101_adapter.tools.toolkit; "
            f"bad = [m for m in sys.modules if m.split('.')[0] in {HARNESS_MODULES!r}]; print(bad); "
            "assert not bad, bad")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


@pytest.fixture(scope="module")
def kit():
    twin = So101Twin("pick_place")
    twin.reset(seed=0)
    return Toolkit(TwinRobot(twin), objects=Toolkit.objects_from_task(twin.task))


def test_specs_are_neutral(kit):
    specs = kit.specs()
    names = {s.name for s in specs}
    assert {"look", "locate", "plan_grasps", "move_tool", "gripper", "segment", "solve_ik"} <= names
    for s in specs:
        assert s.description and s.parameters["type"] == "object"
        json.dumps(s.anthropic()), json.dumps(s.openai())
    assert "move_tool(arm, x, y, z, pitch_deg=90.0, yaw_deg=None)" in python_api_doc(specs)
    assert call(specs, "get_robot_info", "{}")["joints_per_arm"] == 5


def test_toolkit_pick_and_place_on_twin(kit):
    twin = kit.robot.twin
    kit.look()
    cube, disk = kit.locate("red cube"), kit.locate("green disk")
    assert abs(cube["position"][2] - 0.016) < 0.004
    g = kit.plan_grasps("cube", arm="left")[0]               # by name: the known colour is added for segmentation
    x, y, z = g["position"]
    kit.gripper("left", 1.0)
    for dz in (0.06, 0.0):
        kit.move_tool("left", x, y, z + dz, 90, g["yaw_deg"])
    assert kit.gripper("left", 0.0)["opening"] > 0.04
    kit.move_tool("left", x, y, z + 0.08, 90, g["yaw_deg"])
    dx, dy, _ = disk["position"]
    kit.move_tool("left", dx, dy, z + 0.08, 90, g["yaw_deg"])
    kit.move_tool("left", dx, dy, z + 0.01, 90, g["yaw_deg"])
    kit.gripper("left", 1.0)
    kit.move_tool("left", dx, dy, z + 0.08, 90, g["yaw_deg"])
    twin.step(25)
    assert twin.task_success()


def test_refusals_are_valueerrors(kit):
    with pytest.raises(ValueError, match="off by|unreachable"):
        kit.move_tool("left", 0.45, 0.35, 0.02)
    with pytest.raises(ValueError, match="colour word"):
        kit.segment("overhead", "the mug")


class _FakeSam3(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        from PIL import Image

        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        rgb = np.asarray(Image.open(io.BytesIO(base64.b64decode(body["image_base64"]))).convert("RGB"))
        mask = np.zeros(rgb.shape[:2], np.uint8)
        mask[10:20, 30:50] = 1
        if self.path == "/segment":
            out = {"results": [{"mask_base64": base64.b64encode(mask.tobytes()).decode(), "shape": list(mask.shape),
                                "box": [30, 10, 49, 19], "score": 0.9, "label": body["text_prompt"]}]}
        else:
            m = mask[None].astype(np.float32)
            out = {"scores": [0.8], "masks_base64": base64.b64encode(m.tobytes()).decode(), "masks_shape": list(m.shape),
                   "masks_dtype": "float32"}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def test_sam3_client_wire_format():
    server = HTTPServer(("127.0.0.1", 0), _FakeSam3)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        seg = Sam3Segmenter(f"http://127.0.0.1:{server.server_port}")
        rgb = np.zeros((48, 64, 3), np.uint8)
        (m,) = seg.segment(rgb, "a coffee mug")
        assert m.mask.shape == (48, 64) and m.area_px == 200 and m.label == "a coffee mug" and m.score == 0.9
        (p,) = seg.segment_point(rgb, 35, 15)
        assert p.area_px == 200
    finally:
        server.shutdown()
    with pytest.raises(ConnectionError, match="not reachable"):
        Sam3Segmenter("http://127.0.0.1:9", timeout_s=1).segment(np.zeros((4, 4, 3), np.uint8), "x")


def test_make_segmenter_from_env(monkeypatch):
    monkeypatch.setenv("SO101_SEGMENTER", "sam3")
    assert isinstance(make_segmenter(), Sam3Segmenter)
    monkeypatch.setenv("SO101_SEGMENTER", "color")
    assert isinstance(make_segmenter(), ColorSegmenter)


@pytest.mark.skipif(importlib.util.find_spec("harness") is None, reason="station model (harness.real) not installed")
def test_station_robot_offline():
    """StationRobot over a RealExecutor with a fake station consuming rows: tools work, unsafe moves are refused."""
    from PIL import Image

    from so101_adapter.realrun import gripper
    from so101_adapter.realrun.live_agent import START_Q_DEG, RealExecutor
    from so101_adapter.realrun.station_robot import StationRobot

    scene = So101Twin("pick_place")
    scene.reset(seed=0)

    class Grabber:
        latest = {}

    for cam in ("overhead", "left_wrist", "right_wrist"):
        b = io.BytesIO()
        Image.fromarray(scene.render(cam)).save(b, format="JPEG")
        Grabber.latest[cam] = (time.time(), b.getvalue())
    ex = RealExecutor(gripper.rig_model(), Grabber(), start_q={s: np.radians(v) for s, v in START_Q_DEG.items()})
    stop = threading.Event()

    def station():
        while not stop.is_set():
            ex.on_request()
            time.sleep(0.002)

    threading.Thread(target=station, daemon=True).start()
    try:
        kit = Toolkit(StationRobot(ex), objects=Toolkit.objects_from_task(scene.task))
        assert kit.segment("overhead", "red cube")
        assert kit.move_tool("right", 0.10, 0.05, 0.08)["ok"]
        with pytest.raises(ValueError, match="REFUSED"):
            kit.move_tool("right", 0.10, 0.60, 0.02)      # 0.78 m out: no pitch reaches it
        assert kit.gripper("right", 0.5)["ok"]
    finally:
        stop.set()
