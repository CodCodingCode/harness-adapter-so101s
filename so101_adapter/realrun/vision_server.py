"""Vision server for the live bridge: Depth Anything 3 (posed, table-fitted) and Contact-GraspNet, kept loaded.

The bridge runs in .venv-capx (no torch); these models need .venv-vision. So they live here, on localhost only:

    CONTACT_GRASPNET_ROOT=../ASPIRE/third_party/contact_graspnet_pytorch \\
        .venv-vision/bin/python -m so101_adapter.realrun.vision_server        # 127.0.0.1:8107

POST /depth     npz: n, rgb_i (H,W,3 uint8), K_i (3,3), pose_i (4,4 world_from_camera), exclude_i (H,W bool)
                -> npz: depth_i (H,W float32, camera-z metres, NaN unknown), table_i (rms of the table fit)
POST /graspnet  npz: scene (N,3), target (M,3), view_pose (4,4) -> npz: G (K,4,4), S (K,), W (K,)
GET  /health    -> {"ok": true, "loaded": [...]}
The recipe is the one measured in benchmarks/grasp_compare.py (posed DA3, table fit excluding the robot's pixels).
"""

from __future__ import annotations

import io
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

PORT = int(os.environ.get("SO101_VISION_PORT", "8107"))
DA3_MODEL = os.environ.get("SO101_DEPTH_MODEL", "depth-anything/DA3-BASE")
_lock = threading.Lock()                       # one model call at a time (GPU/MPS memory)
_models: dict = {}


def _da3():
    if "da3" not in _models:
        from so101_adapter import depth as D
        _models["da3"] = D.DA3(DA3_MODEL)
    return _models["da3"]


def _net():
    if "graspnet" not in _models:
        from so101_adapter.grasps import GraspNet
        _models["graspnet"] = GraspNet()
    return _models["graspnet"]


def depth(npz) -> dict:
    from so101_adapter import depth as D

    n = int(npz["n"])
    views = [D.View(f"v{i}", npz[f"rgb_{i}"], npz[f"K_{i}"], npz[f"pose_{i}"]) for i in range(n)]
    raw = _da3().posed(views)
    out = {}
    for i, (v, z) in enumerate(zip(views, raw)):
        fit = D.fit_table(v, z, "depth", exclude=npz[f"exclude_{i}"])
        out[f"depth_{i}"] = fit.apply(z).astype(np.float32)
        out[f"table_{i}"] = np.float32(getattr(fit, "rms", np.nan))
    return out


def graspnet(npz) -> dict:
    # no voxel thinning: the measured recipe (benchmarks/grasp_compare.py) feeds the clouds as they are; 3 mm voxels
    # left Contact-GraspNet with no grasps at all on a 3 cm cube (12-03)
    G, S, _, W = _net().predict(npz["scene"], npz["target"], npz["view_pose"], voxel_m=0.0, passes=3)
    return {"G": np.asarray(G, float), "S": np.asarray(S, float), "W": np.asarray(W, float)}


class H(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, json.dumps({"ok": True, "loaded": sorted(_models)}).encode(), "application/json")
        else:
            self._send(404, b"{}", "application/json")

    def do_POST(self):
        fn = {"/depth": depth, "/graspnet": graspnet}.get(self.path)
        if fn is None:
            return self._send(404, b"{}", "application/json")
        try:
            data = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            t0 = time.time()
            with _lock:
                out = fn(np.load(io.BytesIO(data), allow_pickle=False))
            buf = io.BytesIO()
            np.savez(buf, **out, seconds=np.float32(time.time() - t0))
            self._send(200, buf.getvalue(), "application/octet-stream")
        except Exception as exc:                     # the bridge shows this to Claude as the tool's error
            self._send(500, json.dumps({"error": f"{type(exc).__name__}: {exc}"}).encode(), "application/json")

    def log_message(self, *a):
        pass


def main() -> None:
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    print(f"vision server on 127.0.0.1:{PORT}: loading Depth Anything 3 and Contact-GraspNet...", flush=True)
    _da3()
    _net()
    print(f"vision server ready ({DA3_MODEL}, Contact-GraspNet)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
