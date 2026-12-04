"""Start-pose teach page: torque on, go to the normal start pose, adjust joints, Record; the bridge's runs start there.

    python3 -m so101_adapter.realrun.start_pose_page        # then open http://localhost:8171

Talks to the station (localhost:8104, the ssh tunnel): read-only GETs (/api/history, /api/start_pose, the camera
streams) and the teach / start-pose / stop POSTs, all started by the person on the page. Teach mode (station
Runner.start_teach) holds the arms with the torque on and has its own deadman: the open page pings /api/teach/ping;
this server never pings on its own and never calls /api/state (the run deadman). Recording saves the held targets in
teach mode, or the measured joints when the station is idle (posed by hand). ASPIRE / CaP-X runs
([aspire...] / [capx...]) then move to that pose first (station go_start_pose) and plan from it (bridge.py);
Dream-1 and Async-based keep the station's SIM_HOME.
"""

from __future__ import annotations

import argparse
import http.server
import json
import threading
import time
import urllib.error
import urllib.request

STATION = "http://127.0.0.1:8104"

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Start pose: teach</title>
<style>
  :root { --bg:#f6f5f2; --card:#fff; --ink:#1d1d1b; --mute:#6b6a66; --line:#e3e1dc; --ok:#1f7a4d; --bad:#b3261e;
          --accent:#1f4fd1; --warn:#9a5b00; }
  * { box-sizing:border-box; }
  body { margin:0; font:15px/1.45 -apple-system, system-ui, "Segoe UI", sans-serif; background:var(--bg); color:var(--ink); }
  header { padding:14px 20px 4px; display:flex; align-items:center; gap:12px; flex-wrap:wrap; }
  h1 { font-size:20px; margin:0 8px 0 0; }
  h2 { font-size:14px; margin:0 0 8px; color:var(--mute); font-weight:600; text-transform:uppercase; letter-spacing:.04em; }
  .pill { font-size:13px; padding:2px 10px; border-radius:999px; background:#ecebe7; color:var(--mute); }
  .pill.ok { background:#e3f3ea; color:var(--ok); } .pill.bad { background:#fbe7e5; color:var(--bad); }
  .pill.warn { background:#fdf1dc; color:var(--warn); }
  #stop { margin-left:auto; background:var(--bad); color:#fff; border:0; font-weight:700; padding:10px 22px; font-size:16px; }
  main { padding:8px 20px 28px; display:grid; gap:14px; grid-template-columns: minmax(0,1fr) minmax(0,1.1fr); }
  @media (max-width: 1100px) { main { grid-template-columns: 1fr; } }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 14px; }
  .col { display:grid; gap:14px; align-content:start; }
  .cams { display:grid; gap:8px; grid-template-columns: 1fr 1fr; }
  .cams figure { margin:0; } .cams figure.wide { grid-column: 1 / -1; }
  .cams img { width:100%; display:block; border-radius:6px; background:#ddd; aspect-ratio: 4 / 3; object-fit:cover; }
  .cams figcaption { font-size:12px; color:var(--mute); margin-top:2px; }
  .row { display:flex; gap:10px; align-items:center; flex-wrap:wrap; }
  select, button { font:inherit; padding:7px 12px; border-radius:8px; border:1px solid var(--line); background:#fff; }
  button { cursor:pointer; } button:disabled { opacity:.4; cursor:not-allowed; }
  button.primary { background:var(--accent); color:#fff; border-color:var(--accent); font-weight:600; }
  .arms { display:grid; gap:12px; grid-template-columns: 1fr 1fr; }
  @media (max-width: 700px) { .arms { grid-template-columns: 1fr; } }
  table { width:100%; border-collapse:collapse; font-variant-numeric: tabular-nums; }
  th, td { padding:3px 4px; border-bottom:1px solid var(--line); text-align:right; white-space:nowrap; }
  th:first-child, td:first-child { text-align:left; }
  thead th { font-size:12px; color:var(--mute); font-weight:600; }
  td.tgt { font-weight:700; } td.now { color:var(--mute); } td.far { color:var(--bad); }
  td.jog { text-align:center; } td.jog button { padding:2px 7px; font-size:13px; min-width:34px; border-radius:6px; }
  #msg { margin-top:10px; min-height:1.3em; white-space:pre-wrap; } #msg.bad { color:var(--bad); } #msg.ok { color:var(--ok); }
  .small { font-size:13px; color:var(--mute); }
</style></head>
<body>
<header>
  <h1>Start pose: teach</h1>
  <span id="station" class="pill">station …</span>
  <span id="saved" class="pill">recorded pose …</span>
  <button id="stop" title="Esc">STOP</button>
</header>
<main>
  <div class="col">
    <section class="card cams">
      <figure class="wide"><img src="STATION/cam/overhead.mjpg" alt="overhead camera"><figcaption>overhead</figcaption></figure>
      <figure><img src="STATION/cam/left_wrist.mjpg" alt="left wrist camera"><figcaption>left wrist</figcaption></figure>
      <figure><img src="STATION/cam/right_wrist.mjpg" alt="right wrist camera"><figcaption>right wrist</figcaption></figure>
    </section>
  </div>
  <div class="col">
    <section class="card">
      <h2>1 · Go to a start pose (torque on)</h2>
      <div class="row">
        <select id="from">
          <option value="default">the normal start pose (grippers 20 open)</option>
          <option value="recorded">the last recorded pose</option>
        </select>
        <label class="small"><input type="checkbox" id="confirm"> workspace clear, hand on the stop</label>
        <button class="primary" id="go">Go</button>
      </div>
      <div class="small" id="phase" style="margin-top:6px"></div>
    </section>
    <section class="card">
      <h2>2 · Adjust (bold = held target, grey = measured)</h2>
      <div class="arms">
        <div><b>Left arm</b><table><thead><tr><th>joint</th><th>target</th><th>now</th><th></th></tr></thead>
          <tbody id="left"></tbody></table></div>
        <div><b>Right arm</b><table><thead><tr><th>joint</th><th>target</th><th>now</th><th></th></tr></thead>
          <tbody id="right"></tbody></table></div>
      </div>
      <div class="row" style="margin-top:10px">
        <button id="release">Torque off</button>
        <span class="small">hold the arms first: they go limp where they are. Then move them by hand and Record.</span>
      </div>
    </section>
    <section class="card">
      <h2>3 · Save</h2>
      <div class="row">
        <button class="primary" id="record">Record this pose</button>
        <button id="finish">Finish (fold to rest, torque off)</button>
        <button id="clear">Clear recorded pose</button>
      </div>
      <div id="msg"></div>
      <div class="small" id="recline" style="margin-top:6px"></div>
    </section>
    <p class="small">ASPIRE and CaP-X runs start at the recorded pose; Dream-1 and Async-based keep the station's own.
      Jogs stay inside each joint's limits, wrist roll inside left −135…75° / right −175…60°, and at most 15° ahead of
      where a joint really is. STOP or Esc folds the arms to rest; closing this page does the same after 5 s.
      Record saves the held targets while the torque is on, and the measured joints once the torque is off.</p>
    <p class="small"><a href="#" id="drop">Torque off now</a> (emergency: the arms go limp and drop where they are)</p>
  </div>
</main>
<script>
const NAMES = ["shoulder pan", "shoulder lift", "elbow", "wrist flex", "wrist roll", "gripper"];
const STEPS = [[-5, -1, 1, 5], [-5, -1, 1, 5], [-5, -1, 1, 5], [-5, -1, 1, 5], [-5, -1, 1, 5], [-10, -2, 2, 10]];
let info = null, live = null;
const $ = id => document.getElementById(id);
const fmt = v => v == null ? "–" : v.toFixed(1);
const busy = () => info && (info.state === "teach" || info.state === "teach_moving");
function buildTables() {
  for (const side of ["left", "right"]) {
    let h = "";
    for (let j = 0; j < 6; j++) {
      const btns = STEPS[j].map(d => `<button data-side="${side}" data-j="${j}" data-d="${d}">${d > 0 ? "+" : "−"}${Math.abs(d)}</button>`).join("");
      h += `<tr><td>${NAMES[j]}</td><td class="tgt" id="t-${side}-${j}">–</td><td class="now" id="n-${side}-${j}">–</td><td class="jog">${btns}</td></tr>`;
    }
    $(side).innerHTML = h;
  }
  document.querySelectorAll("td.jog button").forEach(b => b.onclick = () => jog(b.dataset.side, +b.dataset.j, +b.dataset.d));
}
function render() {
  const m = live ? live.m : null, T = info && info.targets;
  const teaching = !!(info && info.teaching);
  for (const [k, side] of [[0, "left"], [6, "right"]]) for (let j = 0; j < 6; j++) {
    const now = m ? m[k + j] : null, tgt = T && T[side] ? T[side][j] : null;
    $(`t-${side}-${j}`).textContent = teaching || busy() ? fmt(tgt) : "–";
    const n = $(`n-${side}-${j}`); n.textContent = fmt(now);
    n.className = "now" + (teaching && tgt != null && now != null && j < 5 && Math.abs(now - tgt) > 4 ? " far" : "");
  }
  document.querySelectorAll("td.jog button").forEach(b => b.disabled = !teaching);
  const st = $("station");
  if (!info) { st.textContent = "station unreachable"; st.className = "pill bad"; }
  else if (info.state === "teach_moving") { st.textContent = "moving to the start pose…"; st.className = "pill warn"; }
  else if (info.state === "teach") { st.textContent = "torque on: holding, adjust away"; st.className = "pill warn"; }
  else if (info.state === "stopping") { st.textContent = "folding to rest…"; st.className = "pill warn"; }
  else if (!info.idle) { st.textContent = "a run is going"; st.className = "pill bad"; }
  else { st.textContent = "idle, torque off"; st.className = "pill ok"; }
  const sv = $("saved"), rec = info && info.recorded;
  if (rec) { sv.textContent = "recorded " + rec.recorded; sv.className = "pill ok"; }
  else if (info && info.error) { sv.textContent = info.error; sv.className = "pill bad"; }
  else { sv.textContent = "no recorded pose yet"; sv.className = "pill"; }
  $("recline").textContent = rec ? `recorded (${rec.how || ""}) — left ${rec.units.left.map(v => v.toFixed(1)).join(", ")} · right ${rec.units.right.map(v => v.toFixed(1)).join(", ")}` : "";
  $("go").disabled = !(info && info.idle && $("confirm").checked);
  $("record").disabled = !(info && (teaching || (info.idle && !info.engaged)));
  $("finish").disabled = !busy();
  $("release").disabled = !busy();
  $("clear").disabled = !(info && info.idle && rec);
  $("phase").textContent = info ? [info.msg, info.run_error ? "error: " + info.run_error : ""].filter(Boolean).join(" · ") : "";
}
async function pollLive() {
  try { const r = await fetch("/api/live"); live = r.ok ? await r.json() : null; } catch (e) { live = null; }
  render(); setTimeout(pollLive, 250);
}
async function pollInfo() {
  try { const r = await fetch("/api/start_pose"); info = r.ok ? await r.json() : null; } catch (e) { info = null; }
  render(); setTimeout(pollInfo, 400);
}
async function ping() {                       // teach mode's deadman: only while this page is open
  if (busy()) { try { await fetch("/api/teach/ping", { method: "POST" }); } catch (e) {} }
  setTimeout(ping, 300);
}
async function post(path, body, label) {
  const msg = $("msg"); if (label) { msg.className = ""; msg.textContent = label + "…"; }
  try {
    const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
    const d = await r.json();
    if (label || !d.ok) { msg.className = d.ok ? "ok" : "bad"; msg.textContent = d.msg || (d.ok ? "ok" : JSON.stringify(d)); }
    return d;
  } catch (e) { msg.className = "bad"; msg.textContent = "station unreachable: " + e; return null; }
}
async function jog(side, joint, delta) {
  const d = await post("/api/teach/jog", { side, joint, delta });
  if (d && d.ok && info && info.targets && info.targets[side]) { info.targets[side][joint] = d.value; render(); }
}
$("go").onclick = () => post("/api/teach/start", { start: $("from").value, confirmed: $("confirm").checked }, "Starting");
$("confirm").onchange = render;
$("record").onclick = async () => {
  const d = await post("/api/record", {}, "Recording");
  if (d && d.ok && d.recorded) { const u = d.recorded.units;
    $("msg").textContent = `Recorded at ${d.recorded.recorded}. ASPIRE / CaP-X runs start here.`; }
};
$("release").onclick = () => {
  if (confirm("Torque off now? Hold the arms: they go limp where they are.")) post("/api/torque_off", {}, "Torque off");
};
$("finish").onclick = () => post("/api/stop", {}, "Folding to rest");
$("clear").onclick = () => { if (confirm("Clear the recorded start pose?")) post("/api/clear", {}, "Clearing"); };
$("stop").onclick = () => post("/api/stop", {}, "STOP");
document.addEventListener("keydown", e => { if (e.key === "Escape") post("/api/stop", {}, "STOP"); });
$("drop").onclick = e => { e.preventDefault(); if (confirm("Torque off now? The arms drop where they are.")) post("/api/torque_off", {}, "Torque off"); };
buildTables(); pollLive(); pollInfo(); ping();
</script>
</body></html>
"""


class Live:
    """Latest measured joints from the station's history (incremental: ?since=<last seq>)."""

    def __init__(self, station: str):
        self.station, self.seq, self.row, self.lock = station, 0, None, threading.Lock()

    def latest(self) -> dict | None:
        with self.lock:
            # the first read returns the station's whole history (~3 min); after that only the new rows. A restarted
            # station numbers its rows from 0 again: nothing new for 2 s means read it all again.
            with urllib.request.urlopen(f"{self.station}/api/history?since={self.seq}", timeout=10) as r:
                d = json.loads(r.read())
            if not d["rows"] and self.row is not None and float(d["t"]) - float(self.row["t"]) > 2.0 and self.seq:
                self.seq = 0
                with urllib.request.urlopen(f"{self.station}/api/history?since=0", timeout=10) as r:
                    d = json.loads(r.read())
            if d["rows"]:
                self.row = d["rows"][-1]
                self.seq = self.row["seq"]
            if self.row is None:
                return None
            return {"m": self.row["m"], "seq": self.row["seq"], "age_s": round(float(d["t"]) - float(self.row["t"]), 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8171)
    ap.add_argument("--station", default=STATION)
    a = ap.parse_args()
    live = Live(a.station)
    page = PAGE.replace("STATION", a.station.replace("127.0.0.1", "localhost")).encode()

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send(self, data, ctype="application/json", code=200):
            if not isinstance(data, bytes):
                data = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _station(self, method: str, path: str, body: bytes = b"{}"):
            req = urllib.request.Request(a.station + path, data=(body or b"{}") if method == "POST" else None,
                                         method=method, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    return self._send(r.read(), code=r.status)
            except urllib.error.HTTPError as e:
                body = e.read()
                if e.code == 404:
                    body = json.dumps({"ok": False, "msg": "the station has no start-pose support yet (needs the "
                                                           "new monitor.py and a restart)"}).encode()
                return self._send(body, code=e.code)
            except Exception as e:
                return self._send({"ok": False, "msg": f"station unreachable: {e}"}, code=502)

        def do_GET(self):
            path = self.path.partition("?")[0]
            if path in ("/", "/index.html"):
                return self._send(page, "text/html; charset=utf-8")
            if path == "/api/live":
                try:
                    return self._send(live.latest())
                except Exception as e:
                    return self._send({"error": str(e)}, code=502)
            if path == "/api/start_pose":
                return self._station("GET", "/api/start_pose")
            self.send_error(404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n else b"{}"
            route = {"/api/record": "/api/start_pose/record", "/api/clear": "/api/start_pose/clear",
                     "/api/teach/start": "/api/teach/start", "/api/teach/jog": "/api/teach/jog",
                     "/api/teach/ping": "/api/teach/ping",          # sent only by the open page (deadman)
                     "/api/stop": "/api/run/stop", "/api/torque_off": "/api/torque_off"}.get(self.path)
            if route is None:
                return self.send_error(404)
            return self._station("POST", route, body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    server.daemon_threads = True
    print(f"start pose recorder: http://localhost:{a.port}  (station {a.station})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
