"""Video of every bridge run: the overhead and wrist cameras, sampled from the bridge's FrameGrabber.

While a run is going, a thread saves the newest JPEG of each camera FPS times a second (the last one again when a
camera has nothing new, so the video keeps real time). When the run ends, ffmpeg writes <run>/video/<cam>.mp4 and a
side-by-side <run>/video/all.mp4, which is also copied to ~/Downloads/<run>.mp4. The JPEGs are removed after a good
encode. Recording never affects the run: every failure only logs.
"""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from pathlib import Path

FPS = 5
DOWNLOADS = Path.home() / "Downloads"


class RunRecorder:
    def __init__(self, grabber, log_dir: Path, cams=("overhead", "left_wrist", "right_wrist"), fps: int = FPS,
                 say=None):
        self.grabber, self.log_dir, self.cams, self.fps = grabber, Path(log_dir), tuple(cams), fps
        self.say = say or (lambda *a: None)
        self.frames_dir = self.log_dir / "video" / "frames"
        self.n = 0
        self._last: dict[str, bytes] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="run-recorder")

    def start(self) -> "RunRecorder":
        for c in self.cams:
            (self.frames_dir / c).mkdir(parents=True, exist_ok=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        period = 1.0 / self.fps
        nxt = time.monotonic()
        while not self._stop.is_set():
            for c in self.cams:
                item = self.grabber.latest.get(c)
                if item is not None:
                    self._last[c] = item[1]
            if all(c in self._last for c in self.cams):     # start once every camera has sent a frame
                for c in self.cams:
                    (self.frames_dir / c / f"{self.n:06d}.jpg").write_bytes(self._last[c])
                self.n += 1
            nxt += period
            self._stop.wait(max(0.0, nxt - time.monotonic()))

    def stop(self) -> None:
        """Stop sampling and encode in the background (the bridge goes on at once)."""
        self._stop.set()
        threading.Thread(target=self._encode, daemon=True, name="run-encode").start()

    def _encode(self) -> None:
        try:
            self._thread.join(timeout=5)
            if self.n < 2:
                self.say(f"recording: no camera frames for {self.log_dir.name}, no video")
                return
            vdir = self.frames_dir.parent
            for c in self.cams:
                self._ffmpeg(["-framerate", str(self.fps), "-i", str(self.frames_dir / c / "%06d.jpg")],
                             [], vdir / f"{c}.mp4")
            ins = []
            for c in self.cams:
                ins += ["-i", str(vdir / f"{c}.mp4")]
            # every camera scaled to 480 high, side by side: overhead | left wrist | right wrist
            scale = ";".join(f"[{i}:v]scale=-2:480[v{i}]" for i in range(len(self.cams)))
            stack = "".join(f"[v{i}]" for i in range(len(self.cams))) + f"hstack=inputs={len(self.cams)}[out]"
            self._ffmpeg(ins, ["-filter_complex", f"{scale};{stack}", "-map", "[out]"], vdir / "all.mp4")
            dst = DOWNLOADS / f"{self.log_dir.name}.mp4"
            shutil.copyfile(vdir / "all.mp4", dst)
            shutil.rmtree(self.frames_dir, ignore_errors=True)
            self.say(f"recording: {self.n / self.fps:.0f} s of video -> {dst}")
        except Exception as exc:                                   # the run's result is unaffected
            self.say(f"recording failed for {self.log_dir.name}: {type(exc).__name__}: {exc} "
                     f"(frames kept in {self.frames_dir})")

    @staticmethod
    def _ffmpeg(inputs: list, filters: list, out: Path) -> None:
        exe = shutil.which("ffmpeg")
        if exe is None:                     # the robot laptop has no ffmpeg on PATH: imageio-ffmpeg's bundled one
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [exe, "-y", "-loglevel", "error", *inputs, *filters, "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-vf" if not filters else "-an", *(["pad=ceil(iw/2)*2:ceil(ih/2)*2"] if not filters else []), str(out)]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if p.returncode != 0:
            raise RuntimeError(f"ffmpeg ({out.name}): {p.stderr.strip()[-300:]}")
