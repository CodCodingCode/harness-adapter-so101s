"""Start the live stack ON A REMOTE ROBOT LAPTOP (Windows + WSL): perception in WSL, then the bridge on Windows,
detached. Nothing here names a machine: start_bridge.sh passes everything as arguments (from SO101_* in .env).

Run it through start_bridge.sh, which does (Windows' own Python, stdlib only):
    ssh $SO101_LAPTOP "$SO101_LAPTOP_PYTHON -u - --root <dir> [...]" < scripts/laptop_start.py
and then opens the 8104/8105/8106 tunnels.

1. In the WSL distro (GPU, sandboxed): Depth Anything 3 + Contact-GraspNet (vision_server, :8107) and SAM3
   (ASPIRE's own CUDA service, :8115). Servers already answering are reused.
2. Waits until DA3, Contact-GraspNet and SAM3 are all loaded; if any is not up in 5 minutes, the bridge is NOT
   started (so a bridge never runs without its grasp tools).
3. Restarts the bridge (Windows venv, so it reaches the station on 127.0.0.1:8104 directly; WSL cannot):
   the old one is stopped first, exactly one runs. The Claude key is read from --key-file (default: the WSL
   user's ~/.config/amp/anthropic_key) and passed in the bridge's environment only; it is never written out.
Logs: <root>/<repo>/runs/real/bridge.log; <wsl-home>/*_server.log in WSL.
Unknown arguments go to the bridge.
"""
print("@@", flush=True)
import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, help="Windows folder holding the checkout and .venv-bridge")
ap.add_argument("--repo", default=r"robots\harness\harness-adapter-so101s", help="checkout, relative to --root")
ap.add_argument("--venv", default=".venv-bridge", help="Windows venv for the bridge, relative to --root")
ap.add_argument("--distro", default="Ubuntu-22.04", help="WSL distro that runs perception")
ap.add_argument("--wsl-user", required=True, help="WSL user that runs perception")
ap.add_argument("--wsl-home", default="~/so101", help="WSL folder with the checkout, .venv-vision and logs")
ap.add_argument("--wsl-aspire", default="~/ASPIRE", help="WSL ASPIRE checkout (SAM3 service, Contact-GraspNet)")
ap.add_argument("--key-file", default="", help="Claude key file (default: WSL user's ~/.config/amp/anthropic_key)")
args, BRIDGE_ARGS = ap.parse_known_args()

DISTRO = args.distro
WSL_USER = args.wsl_user
ROOT = Path(args.root)
REPO = ROOT / args.repo
VPY = ROOT / args.venv / "Scripts" / "python.exe"
KEY_FILE = args.key_file or rf"\\wsl.localhost\{DISTRO}\home\{WSL_USER}\.config\amp\anthropic_key"
DETACHED = 0x00000008 | 0x00000200 | 0x01000000      # detached, own process group, outlives the SSH session
NO_WINDOW = 0x08000000

H, A = args.wsl_home, args.wsl_aspire
VISION_CMD = (f"cd {H}/harness-adapter-so101s && export CONTACT_GRASPNET_ROOT={A}/third_party/"
              f"contact_graspnet_pytorch HF_HUB_OFFLINE=1 && exec {H}/.venv-vision/bin/python -u -m "
              f"so101_adapter.realrun.vision_server >> {H}/vision_server.log 2>&1")
SAM3_CMD = (f"cd {A} && export HF_HUB_OFFLINE=1 && exec .venv-sam3/bin/python -u -m "
            f"cap_harness.providers.sam3.service --port 8115 >> {H}/sam3_server.log 2>&1")


def listening(port: int) -> bool:
    s = socket.socket()
    s.settimeout(0.5)
    ok = s.connect_ex(("127.0.0.1", port)) == 0
    s.close()
    return ok


def get(url: str) -> str:
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            return r.read().decode("utf-8", "replace")
    except Exception:
        return ""


def vision_ok() -> bool:
    try:
        return {"da3", "graspnet"} <= set(json.loads(get("http://127.0.0.1:8107/health") or "{}").get("loaded", []))
    except ValueError:
        return False


def sam3_ok() -> bool:              # ASPIRE's service loads the model before it starts listening
    return "openapi" in get("http://127.0.0.1:8115/openapi.json")


def wsl(cmd: str, log: str) -> None:
    subprocess.Popen(["wsl.exe", "-d", DISTRO, "-u", WSL_USER, "--", "bash", "-lc", cmd],
                     stdout=open(ROOT / log, "ab"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                     creationflags=DETACHED | NO_WINDOW, close_fds=True)


def pids_on(port: int) -> set[str]:
    out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True).stdout
    return {l.split()[-1] for l in out.splitlines() if f"127.0.0.1:{port} " in l and "LISTENING" in l}


# 1. perception
if not vision_ok() and not listening(8107):
    print("starting Depth Anything 3 + Contact-GraspNet in WSL on :8107", flush=True)
    wsl(VISION_CMD, "wsl_vision.out")
if not sam3_ok() and not listening(8115):
    print("starting SAM3 in WSL on :8115", flush=True)
    wsl(SAM3_CMD, "wsl_sam3.out")

# 2. wait for all three models
t0 = time.time()
while not (vision_ok() and sam3_ok()):
    if time.time() - t0 > 300:
        print("NOT READY after 5 min:", "" if vision_ok() else f"vision (DA3/GraspNet, {H}/vision_server.log)",
              "" if sam3_ok() else f"SAM3 ({H}/sam3_server.log)", "-> bridge NOT started", flush=True)
        sys.exit(1)
    time.sleep(2)
print(f"DA3 + Contact-GraspNet (:8107) and SAM3 (:8115) ready ({time.time() - t0:.0f} s)", flush=True)

# 3. exactly one bridge
def alive(pid: str) -> bool:
    r = subprocess.run(["powershell", "-NoProfile", "-Command", "Get-Process -Id " + pid + " -ErrorAction SilentlyContinue | "
                        "Select -Expand Id"], capture_output=True, text=True)
    return pid in r.stdout.split()


# taskkill answers "Access denied" for a bridge started from another SSH logon; TerminateProcess (os.kill) works.
# A bridge that survives would keep answering the station next to the new one, so never start in that case.
for p in pids_on(8106):
    try:
        os.kill(int(p), 9)
    except OSError as exc:
        print("could not stop old bridge pid", p, exc, flush=True)
    for _ in range(20):
        if not alive(p):
            break
        time.sleep(0.25)
    if alive(p):
        print("old bridge pid", p, "is still running -> new bridge NOT started (two bridges fight over the station)")
        sys.exit(1)
    print("stopped old bridge pid", p, flush=True)
try:
    key = Path(KEY_FILE).read_text().strip()
except OSError as exc:
    key = ""
    if not args.key_file:   # some ssh logons cannot open \\wsl.localhost paths: ask WSL itself (stdout only)
        r = subprocess.run(["wsl.exe", "-d", DISTRO, "-u", WSL_USER, "--", "cat",
                            f"/home/{WSL_USER}/.config/amp/anthropic_key"], capture_output=True, timeout=60)
        key = r.stdout.decode(errors="replace").strip() if r.returncode == 0 else ""
    if not key:
        print("cannot read the Claude key from the WSL key file:", exc, "-> bridge NOT started")
        sys.exit(1)
env = {**os.environ, "ANTHROPIC_API_KEY": key, "SO101_VISION_URL": "http://127.0.0.1:8107",
       "SO101_SAM3_URL": "http://127.0.0.1:8115", "PYTHONUTF8": "1"}
(REPO / "runs" / "real").mkdir(parents=True, exist_ok=True)
log = open(REPO / "runs" / "real" / "bridge.log", "ab")
subprocess.Popen([str(VPY), "-u", "-m", "so101_adapter.realrun.bridge", *BRIDGE_ARGS], cwd=REPO, env=env,
                 stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                 creationflags=DETACHED | NO_WINDOW, close_fds=True)
for _ in range(60):
    if listening(8106):
        break
    time.sleep(0.5)
print("bridge UP on the laptop (panel :8106)" if listening(8106) else
      "bridge did not open :8106: see runs\\real\\bridge.log", flush=True)
