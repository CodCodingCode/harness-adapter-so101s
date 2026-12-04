"""SAM3 segmentation service for the live bridge, on this Mac (Apple GPU / MPS), kept loaded.

Same HTTP wire format as ASPIRE's own service (cap_harness.providers.sam3.service), so tools/segment.Sam3Segmenter
talks to either. ASPIRE's service assumes CUDA; SAM3's code hard-codes "cuda" in a few places and imports triton
(an NVIDIA-only compiler, used only by its video tracker). Both are handled here, inside this process only:
"cuda" device arguments are redirected to DEVICE and triton gets an inert stub. ASPIRE's copy of SAM3 is untouched.

    .venv-sam3/bin/python -m so101_adapter.realrun.sam3_server            # 127.0.0.1:8115

POST /segment        {"image_base64": PNG/JPEG b64, "text_prompt": "..."} -> {"results": [{mask_base64 (uint8 bool),
                     shape, box [x0,y0,x1,y1], score, label}]}  (best first, at most 5)
POST /segment_point  {"image_base64", "point_coords": [u, v]} -> {scores, masks_base64, masks_shape, masks_dtype}
GET  /health, /docs  -> {"ok": true, "device": ..., "loaded": bool}
Weights: facebook/sam3 from the Hugging Face cache (gated model; already downloaded on this Mac).
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

PORT = int(os.environ.get("SO101_SAM3_PORT", "8115"))
MAX_RESULTS = 5


def _stub_triton() -> None:
    """SAM3's only triton user is sam3.model.edt (a distance transform for its video tracker, unused for images).
    Give it a plain-PyTorch module instead, so triton itself is never imported (torch would then try to use it)."""
    import torch

    m = types.ModuleType("sam3.model.edt")

    def edt_triton(data):                                  # same contract: EDT of a (B, H, W) bool tensor
        import cv2  # noqa: F401 - only reached by the video tracker
        out = []
        for img in data.detach().to("cpu").numpy().astype("uint8"):
            out.append(torch.from_numpy(cv2.distanceTransform(img, cv2.DIST_L2, 0)))
        return torch.stack(out).to(data.device)

    m.edt_triton = edt_triton
    sys.modules["sam3.model.edt"] = m
    # decord (video decoding, no macOS build) is imported by SAM3's video I/O only: a placeholder that fails if used.
    if "decord" not in sys.modules:
        d = types.ModuleType("decord")

        def _missing(attr):
            if attr.startswith("__"):
                raise AttributeError(attr)

            def _no(*a, **k):
                raise RuntimeError("decord is not available here (SAM3 video input is not supported)")
            return _no
        d.__getattr__ = _missing                                 # type: ignore[attr-defined]
        sys.modules["decord"] = d


def _redirect_cuda(torch, device: str):
    """While SAM3 is being built, "cuda" device arguments go to `device` instead (its constructors precompute caches
    on "cuda"). Returns a function that restores torch's own factories: wrapped factories must not stay in place,
    because TorchScript (used by SAM3's preprocessing) cannot compile calls to Python wrappers."""
    if device.startswith("cuda"):
        return lambda: None

    def fix(dev):
        if isinstance(dev, str) and dev.startswith("cuda"):
            return device
        if isinstance(dev, torch.device) and dev.type == "cuda":
            return torch.device(device)
        return dev

    saved = {}
    for fname in ("zeros", "ones", "empty", "full", "arange", "linspace"):
        orig = saved[fname] = getattr(torch, fname)

        def wrapped(*a, _orig=orig, **k):
            if "device" in k:
                k["device"] = fix(k["device"])
            return _orig(*a, **k)
        setattr(torch, fname, wrapped)
    # .cuda() calls (SAM3's I/O helpers) move to `device`; these are methods, not compiled, so they can stay.
    torch.Tensor.cuda = lambda self, *a, **k: self.to(device)              # type: ignore[assignment]
    torch.nn.Module.cuda = lambda self, *a, **k: self.to(device)           # type: ignore[assignment]

    def restore():
        for fname, orig in saved.items():
            setattr(torch, fname, orig)
    return restore


class Model:
    def __init__(self):
        self.lock = threading.Lock()
        self.ready = False
        self.device = os.environ.get("SO101_SAM3_DEVICE") or None
        self.error = None

    def load(self):
        import torch

        self.device = self.device or ("mps" if torch.backends.mps.is_available() else "cpu")
        _stub_triton()
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        t0 = time.time()
        restore = _redirect_cuda(torch, self.device)
        try:
            model = build_sam3_image_model(device="cpu", enable_inst_interactivity=True)
        finally:
            restore()
        self.model = model.to(self.device).eval()
        self.proc = Sam3Processor(self.model, device=self.device, confidence_threshold=0.0)
        self.torch = torch
        self.ready = True
        print(f"SAM3 loaded on {self.device} in {time.time() - t0:.0f} s", flush=True)

    @staticmethod
    def _np(v):
        if hasattr(v, "detach"):
            v = v.detach().float().cpu().numpy()
        return np.asarray(v)

    def segment(self, image, prompt: str) -> dict:
        with self.lock, self.torch.inference_mode():
            state = self.proc.set_image(image)
            out = self.proc.set_text_prompt(state=state, prompt=prompt)
        masks, boxes, scores = out.get("masks"), out.get("boxes"), out.get("scores")
        if masks is None or boxes is None or scores is None:
            return {"results": []}
        m, b, s = self._np(masks), self._np(boxes), self._np(scores).reshape(-1)
        if m.ndim == 4 and m.shape[1] == 1:
            m = m[:, 0]
        res = [{"mask_base64": base64.b64encode(np.ascontiguousarray(m[i] > 0).astype(np.uint8).tobytes()).decode(),
                "shape": list(m[i].shape), "box": b[i].astype(float).tolist(), "score": float(s[i]), "label": prompt}
               for i in range(len(s))]
        res.sort(key=lambda r: -r["score"])
        return {"results": res[:MAX_RESULTS]}

    def segment_point(self, image, u: float, v: float) -> dict:
        with self.lock, self.torch.inference_mode():
            state = self.proc.set_image(image)
            masks, scores, _ = self.model.predict_inst(state, point_coords=np.asarray([[u, v]], np.float32),
                                                       point_labels=np.ones(1, np.int64), multimask_output=True)
        masks, scores = np.asarray(masks), np.asarray(scores).reshape(-1)
        if masks.size == 0:
            return {"scores": [], "masks_base64": "", "masks_shape": [0, 0, 0], "masks_dtype": "float32"}
        order = np.argsort(scores)[::-1][:MAX_RESULTS]
        masks = np.ascontiguousarray(masks[order])
        return {"scores": scores[order].astype(float).tolist(), "masks_base64": base64.b64encode(masks.tobytes()).decode(),
                "masks_shape": list(masks.shape), "masks_dtype": str(masks.dtype)}


MODEL = Model()


def _image(b64: str):
    from PIL import Image

    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code: int, obj: dict):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/health", "/docs"):
            return self._send(200, {"ok": MODEL.ready, "device": MODEL.device, "loaded": MODEL.ready,
                                    "error": MODEL.error})
        self._send(404, {"detail": "not found"})

    def do_POST(self):
        if not MODEL.ready:
            return self._send(503, {"detail": f"model not loaded ({MODEL.error or 'loading'})"})
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            t0 = time.time()
            if self.path == "/segment":
                out = MODEL.segment(_image(req["image_base64"]), str(req["text_prompt"]))
            elif self.path == "/segment_point":
                u, v = req["point_coords"]
                out = MODEL.segment_point(_image(req["image_base64"]), float(u), float(v))
            else:
                return self._send(404, {"detail": "not found"})
            print(f"{self.path} {req.get('text_prompt', req.get('point_coords'))!r}: {time.time() - t0:.2f} s",
                  flush=True)
            self._send(200, out)
        except Exception as exc:                                 # the caller gets the reason
            self._send(500, {"detail": f"{type(exc).__name__}: {exc}"})


def main() -> None:
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"SAM3 server on http://127.0.0.1:{PORT} (loading the model...)", flush=True)
    try:
        MODEL.load()
    except Exception as exc:
        MODEL.error = f"{type(exc).__name__}: {exc}"
        print("SAM3 load FAILED:", MODEL.error, flush=True)
    threading.Event().wait()


if __name__ == "__main__":
    main()
