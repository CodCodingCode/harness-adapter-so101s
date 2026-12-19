"""Gripper servo calibration for any gripper profile (runs ON the robot laptop, with the station STOPPED: it needs the
COM ports). From your machine:

    ssh $SO101_LAPTOP "<station python.exe> -u - probe" < station/gripper_calib.py
    ssh $SO101_LAPTOP "... - measure left" < station/gripper_calib.py
    ssh $SO101_LAPTOP "... - apply left <raw>" < station/gripper_calib.py
    ssh $SO101_LAPTOP "... - fullcal left <target_closed> [down|up] --gripper <name> --closed-rad <rad> [--open-rad <rad>]" < station/gripper_calib.py
    ssh $SO101_LAPTOP "... - restore left" < station/gripper_calib.py

--closed-rad / --open-rad: the profile's gripper angles at 0 and 100 in the station model (closed_rad in
grippers/<name>/gripper.json or its geometry.json; open defaults to the station model's open limit, 1.745 rad).
--out: where the records go (default C:\robot\real\calib_gripper). Copy the fullcal result's closed_rad/open_rad
into so101_adapter/realrun/gripper_calibration.json with "gripper": "<name>".

Why: the station's gripper 0..100 is the gripper servo's own Min..Max position limit (EEPROM regs 9/11;
so101_real.Arm.to_units). Min was set for the stock jaws. A gripper whose fingers meet further closed (the Fin-Ray
blades: ~6 deg) never shuts, because the servo refuses goals past Min ("closed" left a 4-9 mm V between the tips).

  probe    no writes: finds both arms on any COM port by the station's fingerprints (shoulder_lift limits), prints
           the ports and each gripper's limits, position, load, temperature and torque flags.
  measure  gripper servo (id 6) only, every other servo untouched (torque must be off on all six): temporarily
           lowers Min by WIDEN counts, turns torque on for the gripper alone with a 35% torque limit, closes it in
           small steps (~13 deg/s) until the blades stop it (position lags the goal), reads that point, opens ~9 deg,
           torque off, and ALWAYS puts the old Min back. Saves <out>\\grip_<side>_measure.json.
  apply    writes Min = <raw> (the measured stall point) and keeps the old value in grip_<side>_apply_<time>.json.
  restore  writes back the Min saved by the last apply.

Writes are whitelisted per register and only ever go to servo 6.
"""
from __future__ import annotations

import json
import socket
import sys
import time
from pathlib import Path

OPTS = {"--gripper": "", "--closed-rad": None, "--open-rad": "1.745329", "--out": r"C:\robot\real\calib_gripper"}
_argv = sys.argv[1:]
ARGS = []
while _argv:                                    # stdlib only (runs from stdin on the station's Python): --flag value
    a = _argv.pop(0)
    if a in OPTS:
        OPTS[a] = _argv.pop(0) if _argv else sys.exit(f"{a} needs a value")
    else:
        ARGS.append(a)
OUT = Path(OPTS["--out"])
FINGERPRINTS = {"left": (841, 3147), "right": (782, 3176)}       # so101_real.FINGERPRINTS: shoulder_lift Min, Max
GRIP = 6
REG_MIN, REG_MAX, REG_TORQUE, REG_ACC, REG_GOAL, REG_SPEED, REG_TLIMIT = 9, 11, 40, 41, 42, 46, 48
REG_LOCK, REG_PRESENT, REG_LOAD, REG_VOLT, REG_TEMP = 55, 56, 60, 62, 63
WRITABLE = {REG_MIN, REG_MAX, REG_TORQUE, REG_ACC, REG_GOAL, REG_SPEED, REG_TLIMIT, REG_LOCK}
WIDEN = 160              # counts (~14 deg) below the old Min, room for the blades to meet (sim: ~70 counts)
TORQUE_LIMIT = 350       # 35 %: enough to press the TPU ridges together, not enough to hurt anything
STEP, STEP_S = 3, 0.02   # goal step (counts) per tick: ~150 counts/s
STALL_LAG = 25           # position this far behind the goal for STALL_N reads = the blades stopped it
STALL_N = 5
BACKOFF = 100            # counts to open after the stall (~9 deg)


class Bus:
    def __init__(self, port):
        import serial
        self.port, self.sp = port, serial.Serial(port, 1_000_000, timeout=0.02)

    def _txn(self, sid, instr, params, n):
        body = [sid, len(params) + 2, instr, *params]
        pkt = bytes([0xFF, 0xFF, *body, (~sum(body)) & 0xFF])
        for _ in range(4):
            self.sp.reset_input_buffer()
            self.sp.write(pkt)
            raw = self.sp.read(6 + n)
            for i in range(len(raw) - 5 - n):
                if raw[i] == 0xFF and raw[i + 1] == 0xFF and raw[i + 2] == sid and raw[i + 3] == n + 2:
                    frame = raw[i + 2:i + 5 + n]
                    if ((~sum(frame)) & 0xFF) == raw[i + 5 + n]:
                        return raw[i + 5:i + 5 + n]
        raise IOError(f"{self.port}: servo {sid} did not answer (instr {instr}, reg {params[0]})")

    def u16(self, sid, addr):
        b = self._txn(sid, 0x02, [addr, 2], 2)
        return b[0] | (b[1] << 8)

    def u8(self, sid, addr):
        return self._txn(sid, 0x02, [addr, 1], 1)[0]

    def w8(self, sid, addr, v):
        assert sid == GRIP and addr in WRITABLE, f"refusing to write servo {sid} register {addr}"
        self._txn(sid, 0x03, [addr, v & 0xFF], 0)

    def w16(self, sid, addr, v):
        assert sid == GRIP and addr in WRITABLE, f"refusing to write servo {sid} register {addr}"
        self._txn(sid, 0x03, [addr, v & 0xFF, (v >> 8) & 0xFF], 0)

    def close(self):
        self.sp.close()


def signed_load(v):
    return -(v & 0x3FF) / 10 if v & 0x400 else (v & 0x3FF) / 10     # percent, bit 10 = direction


def station_up():
    s = socket.socket()
    s.settimeout(0.5)
    up = s.connect_ex(("127.0.0.1", 8104)) == 0
    s.close()
    return up


def find_arms():
    from serial.tools import list_ports

    found, notes = {}, []
    for p in list_ports.comports():
        try:
            bus = Bus(p.device)
        except Exception as e:                                   # noqa: BLE001
            notes.append(f"{p.device}: cannot open ({e})")
            continue
        try:
            fp = (bus.u16(2, REG_MIN), bus.u16(2, REG_MAX))
            side = next((s for s, f in FINGERPRINTS.items() if f == fp), None)
            notes.append(f"{p.device} ({p.description}): shoulder_lift limits {fp} -> {side or 'UNKNOWN arm'}")
            if side:
                found[side] = p.device
        except Exception as e:                                   # noqa: BLE001
            notes.append(f"{p.device} ({p.description}): no servo answer ({e})")
        finally:
            bus.close()
    return found, notes


def grip_state(bus):
    return dict(min=bus.u16(GRIP, REG_MIN), max=bus.u16(GRIP, REG_MAX), pos=bus.u16(GRIP, REG_PRESENT),
                load=signed_load(bus.u16(GRIP, REG_LOAD)), temp_c=bus.u8(GRIP, REG_TEMP),
                volt=bus.u8(GRIP, REG_VOLT) / 10, tlimit=bus.u16(GRIP, REG_TLIMIT))


def write_min(bus, v):
    bus.w8(GRIP, REG_LOCK, 0)
    bus.w16(GRIP, REG_MIN, v)
    bus.w8(GRIP, REG_LOCK, 1)
    got = bus.u16(GRIP, REG_MIN)
    if got != v:
        raise IOError(f"Min read back {got}, wrote {v}")


def open_side(side):
    if station_up():
        sys.exit("the station is running (port 8104): it holds the COM ports. Stop it first. Nothing done.")
    found, notes = find_arms()
    if side not in found:
        sys.exit("\n".join(notes + [f"{side} arm not found. Nothing done."]))
    bus = Bus(found[side])
    torque = [bus.u8(i, REG_TORQUE) for i in range(1, 7)]
    if any(torque):
        bus.close()
        sys.exit(f"{side}: torque is ON {torque}; bring the arm to rest / torque off first. Nothing done.")
    return bus, found[side]


def cmd_probe():
    found, notes = find_arms()
    print("\n".join(notes) or "no COM ports")
    for side, port in found.items():
        bus = Bus(port)
        try:
            torque = [bus.u8(i, REG_TORQUE) for i in range(1, 7)]
            print(f"{side} on {port}: torque {torque}; gripper {grip_state(bus)}")
        finally:
            bus.close()


def cmd_measure(side):
    bus, port = open_side(side)
    OUT.mkdir(parents=True, exist_ok=True)
    s0 = grip_state(bus)
    old_min, old_max, p0 = s0["min"], s0["max"], s0["pos"]
    print(f"{side} on {port}: gripper Min {old_min} Max {old_max} position {p0} ({100 * (p0 - old_min) / (old_max - old_min):.1f} units)")
    if old_min - WIDEN < 0 or old_max <= old_min:
        sys.exit("unexpected limits (would wrap below 0): nothing done")
    acc0, speed0 = bus.u8(GRIP, REG_ACC), bus.u16(GRIP, REG_SPEED)
    trace, stall = [], None
    try:
        write_min(bus, old_min - WIDEN)
        bus.w16(GRIP, REG_TLIMIT, TORQUE_LIMIT)
        bus.w8(GRIP, REG_ACC, 0)
        bus.w16(GRIP, REG_SPEED, 0)
        bus.w16(GRIP, REG_GOAL, p0)
        bus.w8(GRIP, REG_TORQUE, 1)
        goal, lag_n = p0, 0
        while goal > old_min - WIDEN + 5:
            goal -= STEP
            bus.w16(GRIP, REG_GOAL, goal)
            time.sleep(STEP_S)
            p, load = bus.u16(GRIP, REG_PRESENT), signed_load(bus.u16(GRIP, REG_LOAD))
            trace.append((goal, p, load))
            lag_n = lag_n + 1 if p - goal > STALL_LAG else 0
            if lag_n >= STALL_N:
                break
        time.sleep(0.4)                                          # let it settle against the other blades
        reads = [bus.u16(GRIP, REG_PRESENT) for _ in range(5)]
        stall = round(sum(reads) / len(reads))
        load = signed_load(bus.u16(GRIP, REG_LOAD))
        print(f"blades stopped the gripper at {stall} (goal {goal}, load {load:.0f} %): {old_min - stall} counts "
              f"({(old_min - stall) * 360 / 4096:.1f} deg) past the old Min" if lag_n >= STALL_N else
              f"NOT stopped: reached {stall} at the widened limit; something is off, nothing to apply")
        bus.w16(GRIP, REG_GOAL, stall + BACKOFF)
        time.sleep(0.6)
    finally:
        try:
            bus.w8(GRIP, REG_TORQUE, 0)
        finally:
            write_min(bus, old_min)
            bus.w16(GRIP, REG_TLIMIT, s0["tlimit"])
            bus.w8(GRIP, REG_ACC, acc0)
            bus.w16(GRIP, REG_SPEED, speed0)
            end = grip_state(bus)
            bus.close()
    stalled = stall is not None and len(trace) and trace[-1][1] - trace[-1][0] > STALL_LAG
    rec = dict(side=side, port=port, time=time.strftime("%Y-%m-%d %H:%M:%S"), old_min=old_min, old_max=old_max,
               start=p0, stall=stall if stalled else None, stalled=bool(stalled), end=end,
               trace=trace[::3] + trace[-10:])
    (OUT / f"grip_{side}_measure.json").write_text(json.dumps(rec, indent=1))
    print(f"torque off, Min back to {end['min']}; position {end['pos']}. Saved {OUT / f'grip_{side}_measure.json'}")


REG_OFS = 31                       # homing offset (EEPROM, sign-magnitude, bit 11 = negative): present = encoder - ofs
WRITABLE.add(REG_OFS)
OPEN_CAP = 1750                    # temporary Max: never more than this past the closed point (~154 deg)
# 100 = the model's open angle unless the jaws stop earlier: gripper 0..100 = closed_rad..open_rad in the station
# model. (Fin-Ray, 2026-12-02: no open stop within 153 deg; -0.283..1.745 rad = 1322 counts of the servo.)


def model_span(closed_rad, open_rad):
    return round((float(open_rad) - float(closed_rad)) * 4096 / (2 * 3.141592653589793))


SPAN_MIN = 1000                    # an open stop (or obstruction) earlier than this aborts


def ofs_decode(v):
    return -(v & 0x7FF) if v & 0x800 else v & 0x7FF


def ofs_encode(x):
    x = int(x)
    x = (x + 2048) % 4096 - 2048          # same reading mod 4096, within the +-2047 the register holds
    if abs(x) > 2047:
        raise ValueError(x)
    return (0x800 | -x) if x < 0 else x


def sweep(bus, direction, limit, log):
    """Step the gripper goal from its position toward `limit` (direction -1 closes, +1 opens) until the position lags
    the goal by STALL_LAG for STALL_N reads. Returns (stopped, settled position, load %)."""
    p = bus.u16(GRIP, REG_PRESENT)
    goal, lag_n = p, 0
    while (goal - limit) * direction < -STEP:
        goal += direction * STEP
        bus.w16(GRIP, REG_GOAL, goal)
        time.sleep(STEP_S)
        p = bus.u16(GRIP, REG_PRESENT)
        log.append((goal, p, signed_load(bus.u16(GRIP, REG_LOAD))))
        lag_n = lag_n + 1 if (goal - p) * direction > STALL_LAG else 0
        if lag_n >= STALL_N:
            break
    time.sleep(0.4)
    reads = [bus.u16(GRIP, REG_PRESENT) for _ in range(5)]
    return lag_n >= STALL_N, round(sum(reads) / 5), signed_load(bus.u16(GRIP, REG_LOAD))


def cmd_fullcal(side, target_closed, closes="down", closed_rad=None, open_rad=1.745329, gripper=""):
    """The jaw went back on the gripper servo's horn at another angle: re-zero and re-measure both ends.
    1. torque off, no motion: homing offset so the (hand-closed) blades read ~target_closed (keeps the range off the
       encoder's 4095/0 wrap); 2. temporary limits; 3. close to the stall (also checks the direction: it must stall
       within 250 counts, the blades are already closed); 4. open to the stall at the mechanical stop (capped);
    5. back to just open, torque off; 6. Min = closed stall, Max = open stall - 20. Old values saved for restore."""
    if closed_rad is None:
        sys.exit("fullcal needs --closed-rad (the gripper profile's closed angle in the station model)")
    SPAN = model_span(closed_rad, open_rad)
    bus, port = open_side(side)
    OUT.mkdir(parents=True, exist_ok=True)
    s0 = grip_state(bus)
    ofs0 = bus.u16(GRIP, REG_OFS)
    acc0, speed0 = bus.u8(GRIP, REG_ACC), bus.u16(GRIP, REG_SPEED)
    rec = dict(side=side, port=port, time=time.strftime("%Y-%m-%d %H:%M:%S"), old=dict(s0, ofs_reg=ofs0),
               gripper=gripper, closed_rad=float(closed_rad), open_rad=float(open_rad))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (OUT / f"grip_{side}_fullcal_{stamp}_before.json").write_text(json.dumps(rec, indent=1))
    print(f"{side} on {port}: before {rec['old']}")
    log, result = [], None
    try:
        # 1. re-zero (EEPROM, torque off): present = encoder - ofs, checked by reading back
        shift = target_closed - s0["pos"]
        for sign in (1, -1):
            new = ofs_encode(ofs_decode(ofs0) - sign * shift)
            bus.w8(GRIP, REG_LOCK, 0)
            bus.w16(GRIP, REG_OFS, new)
            bus.w8(GRIP, REG_LOCK, 1)
            time.sleep(0.05)
            p = bus.u16(GRIP, REG_PRESENT)
            if abs(p - target_closed) < 30:
                break
            print(f"  offset sign {sign}: position read {p}, not ~{target_closed}; trying the other sign")
        else:
            raise IOError("homing offset did not move the reading as expected")
        print(f"  homing offset {ofs0} -> {bus.u16(GRIP, REG_OFS)}: closed blades now read {p}")
        # 2. temporary limits around it, gentle drive settings. d = the raw direction that closes the jaws
        # (left arm: down; a mirror-build arm's gripper turns the other way: up)
        d = -1 if closes == "down" else 1
        room = 450                                               # how far it may close looking for the blades
        lo_t, hi_t = sorted((p + d * room, p - d * OPEN_CAP))
        if lo_t < 0 or hi_t > 4095:
            raise IOError(f"temporary limits {lo_t}..{hi_t} would cross the encoder wrap: pick another target")
        bus.w8(GRIP, REG_LOCK, 0)
        bus.w16(GRIP, REG_MIN, lo_t)
        bus.w16(GRIP, REG_MAX, hi_t)
        bus.w8(GRIP, REG_LOCK, 1)
        bus.w16(GRIP, REG_TLIMIT, TORQUE_LIMIT)
        bus.w8(GRIP, REG_ACC, 0)
        bus.w16(GRIP, REG_SPEED, 0)
        bus.w16(GRIP, REG_GOAL, p)
        bus.w8(GRIP, REG_TORQUE, 1)
        # 3. close
        ok_c, closed, load_c = sweep(bus, d, p + d * (room - 5), log)
        if not ok_c:
            raise IOError(f"closing did not stall within {room} counts (reached {closed}): direction or blades not "
                          f"as expected; stopped")
        print(f"  closed: blades meet at {closed} (load {load_c:.0f} %)")
        # 4. open
        ok_o, opened, load_o = sweep(bus, -d, closed - d * (SPAN + 60), log)   # check the range is free
        span = (abs(opened - closed) - 20) if ok_o else SPAN
        print(f"  open: {'stopped' if ok_o else 'free'} up to {opened} (load {load_o:.0f} %); "
              f"span {span} counts ({span * 360 / 4096:.0f} deg)")
        # 5. back near closed, torque off
        sweep(bus, d, closed - d * 150, log)                     # slowly, not one jump back
        bus.w8(GRIP, REG_TORQUE, 0)
        if span < SPAN_MIN:
            raise IOError(f"stopped only {span} counts open: something is in the way; limits not written")
        result = dict(min=closed, max=closed + span) if d < 0 else dict(min=closed - span, max=closed)
    except Exception as e:                                       # noqa: BLE001
        print(f"  ABORTED: {e}")
    finally:
        def safe(fn, *a):                                        # every clean-up step runs even if one fails
            try:
                fn(*a)
            except Exception as e:                               # noqa: BLE001
                print(f"  CLEAN-UP STEP FAILED {fn.__name__}{a}: {e}")
        safe(bus.w8, GRIP, REG_TORQUE, 0)
        safe(bus.w16, GRIP, REG_TLIMIT, s0["tlimit"])
        safe(bus.w8, GRIP, REG_ACC, acc0)
        safe(bus.w16, GRIP, REG_SPEED, speed0)
        safe(bus.w8, GRIP, REG_LOCK, 0)
        if result:
            safe(bus.w16, GRIP, REG_MIN, result["min"])
            safe(bus.w16, GRIP, REG_MAX, result["max"])
        else:                                                    # put everything back as it was
            safe(bus.w16, GRIP, REG_OFS, ofs0)
            safe(bus.w16, GRIP, REG_MIN, s0["min"])
            safe(bus.w16, GRIP, REG_MAX, s0["max"])
        safe(bus.w8, GRIP, REG_LOCK, 1)
        end = dict(grip_state(bus), ofs_reg=bus.u16(GRIP, REG_OFS))
        bus.close()
    rec.update(result=result, end=end, trace=log[::4] + log[-10:])
    (OUT / f"grip_{side}_fullcal_{stamp}.json").write_text(json.dumps(rec, indent=1))
    print(f"  {'WRITTEN' if result else 'RESTORED (nothing changed)'}: now {end}")


def cmd_apply(side, raw):
    bus, port = open_side(side)
    try:
        s0 = grip_state(bus)
        if not (s0["min"] - 2 * WIDEN < raw < s0["min"] + 50):
            sys.exit(f"{raw} is not near the current Min {s0['min']}: nothing done")
        OUT.mkdir(parents=True, exist_ok=True)
        rec = dict(side=side, port=port, time=time.strftime("%Y-%m-%d %H:%M:%S"), old_min=s0["min"], new_min=raw,
                   max=s0["max"])
        (OUT / f"grip_{side}_apply_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(rec, indent=1))
        write_min(bus, raw)
        print(f"{side}: gripper Min {s0['min']} -> {raw} (Max {s0['max']}); gripper 0 is now where the blades meet")
    finally:
        bus.close()


def cmd_restore(side):
    recs = sorted(OUT.glob(f"grip_{side}_apply_*.json"))
    if not recs:
        sys.exit("no apply record")
    rec = json.loads(recs[-1].read_text())
    bus, _ = open_side(side)
    try:
        write_min(bus, rec["old_min"])
        print(f"{side}: gripper Min back to {rec['old_min']} (from {recs[-1].name})")
    finally:
        bus.close()


if __name__ == "__main__":
    a = ARGS
    if a[:1] == ["probe"]:
        cmd_probe()
    elif a[:1] == ["measure"] and len(a) == 2 and a[1] in FINGERPRINTS:
        cmd_measure(a[1])
    elif a[:1] == ["apply"] and len(a) == 3 and a[1] in FINGERPRINTS:
        cmd_apply(a[1], int(a[2]))
    elif a[:1] == ["fullcal"] and len(a) in (3, 4) and a[1] in FINGERPRINTS:
        cmd_fullcal(a[1], int(a[2]), *(a[3:] or ["down"]), closed_rad=OPTS["--closed-rad"], open_rad=OPTS["--open-rad"],
                    gripper=OPTS["--gripper"])
    elif a[:1] == ["restore"] and len(a) == 2 and a[1] in FINGERPRINTS:
        cmd_restore(a[1])
    else:
        sys.exit(__doc__)
