"""Phone lab: a local HTTPS server that turns phones on the same Wi-Fi into loudspeakers and microphones for A1
real-room runs.

Each phone opens ``https://<this computer's LAN address>:<port>/`` in its browser and taps *Join* (this grants the
microphone, unlocks audio playback and holds a screen wake lock). The control page ``/admin`` (served to this
computer only) lists the phones, sets each one's role (mic, speaker, both, off), checks levels with a short sweep and
runs a playlist set:

  * single: one chosen phone plays the set's ``playlist.wav``; every other phone with a mic role records;
  * rotate: every phone with role speaker or both plays the set in turn while the others record, giving a
    speaker x microphone matrix of recordings.

Phones download the whole playlist before a run (no network stalls during playback) and stream their microphone as
16-bit PCM over the websocket (browser echo cancellation, noise suppression and gain control off). Each run is written
to ``$A1_ROOM_DIR/<set>__<run tag>/``: ``manifest.json`` (copied), ``run.json``, ``raw_<phone>.wav`` at the phone's
rate and ``recording_<phone>.wav`` at 16 kHz mono, the format real_ota.py scores.

usage: A1_ROOM_DIR=<room sets dir> python server.py      (optional: PHONE_LAB_PORT, default 8443)
"""
from __future__ import annotations

import asyncio
import datetime
import ipaddress
import json
import math
import os
import re
import shutil
import socket
import ssl
import time
import wave

import numpy as np
import scipy.signal as ss
from aiohttp import WSMsgType, web

ROOM = os.environ["A1_ROOM_DIR"]
PORT = int(os.environ.get("PHONE_LAB_PORT", "8443"))
HOST = os.environ.get("PHONE_LAB_HOST", "0.0.0.0")
HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(ROOM, "_phone_lab")
SR_OUT = 16000
os.makedirs(STATE, exist_ok=True)


def now():
    return datetime.datetime.now().strftime("%H:%M:%S")


def safe(s):
    return re.sub(r"[^A-Za-z0-9_-]+", "-", s).strip("-")[:32] or "phone"


# ---------------------------------------------------------------- TLS (browsers only give the mic to secure pages)
def lan_addresses():
    ips = {"127.0.0.1"}
    for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
        ips.add(info[4][0])
    try:                                                        # the address of the default route
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(("192.0.2.1", 9)); ips.add(s.getsockname()[0]); s.close()
    except OSError:
        pass
    return sorted(ips)


def ensure_cert():
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    crt, key, ipf = (os.path.join(STATE, n) for n in ("cert.pem", "key.pem", "cert_ips.json"))
    ips = lan_addresses()
    if os.path.exists(crt) and os.path.exists(ipf) and json.load(open(ipf)) == ips:
        return crt, key
    k = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "phone-lab")])
    san = [x509.DNSName("localhost")] + [x509.IPAddress(ipaddress.ip_address(i)) for i in ips]
    t = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(k.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(t - datetime.timedelta(days=1))
            .not_valid_after(t + datetime.timedelta(days=825))
            .add_extension(x509.SubjectAlternativeName(san), critical=False).sign(k, hashes.SHA256()))
    open(crt, "wb").write(cert.public_bytes(serialization.Encoding.PEM))
    open(key, "wb").write(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                          serialization.NoEncryption()))
    json.dump(ips, open(ipf, "w"))
    return crt, key


# ---------------------------------------------------------------- audio files
def make_test_wav(path):
    """1 s silence, 4 s log sweep 150 Hz - 7 kHz at -12 dBFS, 1 s silence (16 kHz)."""
    t = np.arange(4 * SR_OUT) / SR_OUT
    f0, f1, T = 150.0, 7000.0, 4.0
    x = np.sin(2 * np.pi * f0 * T / math.log(f1 / f0) * (np.exp(t / T * math.log(f1 / f0)) - 1))
    x *= 10 ** (-12 / 20) * np.minimum(1, np.minimum(t, T - t) / 0.05)
    y = np.concatenate([np.zeros(SR_OUT), x, np.zeros(SR_OUT)])
    write_wav(path, (y * 32767).astype(np.int16), SR_OUT)


def write_wav(path, x, sr):
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(x.astype("<i2").tobytes())


def to_16k(raw_path, sr, out_path):
    """Resample a raw int16 file to 16 kHz in chunks (polyphase, outputs aligned on the chunk grid)."""
    x = np.memmap(raw_path, dtype="<i2", mode="r") if os.path.getsize(raw_path) else np.zeros(0, np.int16)
    g = math.gcd(SR_OUT, sr); up, down = SR_OUT // g, sr // g
    K, pad = 4000, 40                                           # chunk = K * down input samples, pad = pad * down
    out = []
    for i in range(0, len(x), K * down):
        lo, hi = max(0, i - pad * down), min(len(x), i + (K + pad) * down)
        y = ss.resample_poly(x[lo:hi].astype(np.float32) / 32768, up, down)
        a = (i - lo) // down * up
        n = (min(len(x), i + K * down) - i) * up // down
        out.append(y[a:a + n])
    y = np.concatenate(out) if out else np.zeros(0, np.float32)
    write_wav(out_path, (np.clip(y, -1, 1) * 32767).astype(np.int16), SR_OUT)
    return len(y) / SR_OUT, float(20 * np.log10(np.sqrt(np.mean(y.astype(np.float64) ** 2)) + 1e-12)) if len(y) else -999.0


# ---------------------------------------------------------------- devices
class Device:
    def __init__(self, did):
        self.id, self.name, self.model, self.role = did, "", "", "both"
        self.ws, self.sr, self.state, self.level, self.battery = None, 0, "offline", None, None
        self.ready_set, self.prog, self.play_pos, self.vol = None, None, None, 1.0
        self.rec = None                                         # {"f": file, "path", "n", "t0"} while recording
        self.capture, self.mic_lost = "", 0.0                   # capture path the device reports; seconds it lost

    def view(self):
        return {"id": self.id, "name": self.name, "model": self.model, "role": self.role, "online": self.ws is not None,
                "sr": self.sr, "state": self.state, "level": self.level, "battery": self.battery,
                "ready_set": self.ready_set, "prog": self.prog, "play_pos": self.play_pos, "vol": self.vol,
                "rec_s": round(self.rec["n"] / self.sr, 1) if self.rec and self.sr else None}

    async def send(self, **msg):
        if self.ws is not None:
            try:
                await self.ws.send_json(msg)
            except (ConnectionError, RuntimeError):
                pass


class Lab:
    def __init__(self):
        self.devs: dict[str, Device] = {}
        self.admins: set[web.WebSocketResponse] = set()
        self.task: asyncio.Task | None = None
        self.run_info: dict | None = None
        self.log_lines: list[str] = []
        self.names_path = os.path.join(STATE, "devices.json")
        saved = json.load(open(self.names_path)) if os.path.exists(self.names_path) else {}
        for did, v in saved.items():
            d = self.devs[did] = Device(did); d.name, d.role, d.model, d.vol = v["name"], v["role"], v.get("model", ""), v.get("vol", 1.0)

    def save(self):
        json.dump({d.id: {"name": d.name, "role": d.role, "model": d.model, "vol": d.vol} for d in self.devs.values()},
                  open(self.names_path, "w"), indent=1)

    def log(self, *a):
        line = f"{now()} " + " ".join(str(x) for x in a)
        print(line, flush=True); self.log_lines = (self.log_lines + [line])[-300:]
        asyncio.get_event_loop().create_task(self.broadcast({"type": "log", "line": line}))

    async def broadcast(self, msg):
        for ws in list(self.admins):
            try:
                await ws.send_json(msg)
            except (ConnectionError, RuntimeError):
                self.admins.discard(ws)

    async def push_state(self):
        await self.broadcast({"type": "state", "devices": [d.view() for d in sorted(self.devs.values(), key=lambda d: d.name)],
                              "run": self.run_info, "sets": list_sets()})

    def unique_name(self, base, did):
        taken = {d.name for d in self.devs.values() if d.id != did}
        n, i = base, 2
        while n in taken:
            n, i = f"{base}-{i}", i + 1
        return n

    # ------------------------------------------------ recording
    def rec_open(self, d, run_dir):
        path = os.path.join(run_dir, f"raw_{d.name}.pcm")
        d.rec = {"f": open(path, "wb"), "path": path, "n": 0, "t0": None, "t_last": None, "gaps": 0.0, "sr": d.sr,
                 "lost0": d.mic_lost or 0.0}

    def rec_audio(self, d, data):
        r = d.rec
        if r is None or not r["sr"]:
            return
        t = time.monotonic()
        if r["t0"] is None:
            r["t0"] = t - len(data) / 2 / r["sr"]
        r["f"].write(data); r["n"] += len(data) // 2; r["t_last"] = t

    def rec_resume(self, d):
        """After a reconnect, fill the lost time with zeros so the recording keeps wall-clock time."""
        r = d.rec
        if r is None or r["t0"] is None:
            return
        missing = int((time.monotonic() - r["t0"]) * r["sr"]) - r["n"]
        if missing > 0:
            r["f"].write(np.zeros(missing, "<i2").tobytes()); r["n"] += missing; r["gaps"] += missing / r["sr"]
            self.log(f"{d.name}: reconnected, {missing / r['sr']:.1f} s of silence inserted")

    def rec_close(self, d):
        r, d.rec = d.rec, None
        if r is None:
            return None
        r["f"].close()
        return r


LAB = Lab()


def list_sets():
    out = []
    for n in sorted(os.listdir(ROOM)):
        p = os.path.join(ROOM, n)
        if "__" in n or n.startswith("_") or not os.path.isfile(os.path.join(p, "playlist.wav")):
            continue
        try:
            m = json.load(open(os.path.join(p, "manifest.json")))
            dur = float(m.get("duration_s", 0))
        except (OSError, ValueError):
            with wave.open(os.path.join(p, "playlist.wav")) as w:
                dur = w.getnframes() / w.getframerate()
        out.append({"name": n, "duration_s": round(dur), "mb": round(os.path.getsize(os.path.join(p, "playlist.wav")) / 2 ** 20)})
    return out


def set_duration(set_name):
    return next(s["duration_s"] for s in list_sets() + [{"name": "_test", "duration_s": 6}] if s["name"] == set_name)


# ---------------------------------------------------------------- runs
class Abort(Exception):
    pass


async def wait_for(cond, timeout, what):
    t = time.monotonic()
    while not cond():
        if LAB.run_info and LAB.run_info.get("abort"):
            raise Abort()
        if time.monotonic() - t > timeout:
            raise TimeoutError(what)
        await asyncio.sleep(0.25)


def playlist_url(set_name):
    return "/test.wav" if set_name == "_test" else f"/sets/{set_name}/playlist.wav"


async def prepare(plays):
    """plays: [(device, set name)]; every device downloads its own set."""
    for d, set_name in plays:
        if d.ready_set != set_name:
            await d.send(type="prepare", set=set_name, url=playlist_url(set_name))
    await LAB.push_state()
    await wait_for(lambda: all(d.ready_set == s or d.ws is None for d, s in plays), 1800, "playlist download")
    missing = [d.name for d, s in plays if d.ready_set != s]
    if missing:
        raise RuntimeError(f"not ready: {missing}")


async def run_one(plays, mics, tag, delays=None):
    """plays: [(device, set name)] started together (delays: seconds added before each one's play command)."""
    set_name = plays[0][1]
    spk_names = "+".join(d.name for d, _ in plays)
    dur = max(set_duration(s) for _, s in plays)
    run_dir = os.path.join(ROOM, "_phone_lab", "tests", tag) if set_name == "_test" else os.path.join(ROOM, f"{set_name}__{tag}")
    os.makedirs(run_dir, exist_ok=True)
    if set_name != "_test":
        shutil.copy(os.path.join(ROOM, set_name, "manifest.json"), run_dir)
        for s in {s for _, s in plays} - {set_name}:
            shutil.copy(os.path.join(ROOM, s, "manifest.json"), os.path.join(run_dir, f"manifest_{s}.json"))
    meta = {"set": set_name, "speaker": spk_names, "speaker_model": plays[0][0].model,
            "speakers": [{"name": d.name, "model": d.model, "set": s, "vol": d.vol,
                          "delay_s": (delays or {}).get(d.id, 0)} for d, s in plays],
            "mics": {}, "start": now()}
    LAB.run_info.update({"current": tag, "speaker": spk_names, "mics": [m.name for m in mics], "dur": dur, "t_play": None})
    LAB.log(f"run {tag}: {spk_names} plays {'/'.join(dict.fromkeys(s for _, s in plays))} ({dur} s), "
            f"mics {', '.join(m.name for m in mics) or 'none'}")
    for m in mics:
        LAB.rec_open(m, run_dir); await m.send(type="rec_start")
    try:
        await wait_for(lambda: all(m.rec and m.rec["n"] > m.sr for m in mics if m.ws is not None), 20, "mics starting")
        await asyncio.sleep(2)
        async def start(d, s):
            await asyncio.sleep((delays or {}).get(d.id, 0))
            d.play_pos = 0; d.state = "starting"
            await d.send(type="play", set=s, vol=d.vol)
        await asyncio.gather(*(start(d, s) for d, s in plays))
        LAB.run_info["t_play"] = time.time()
        await wait_for(lambda: all(d.state == "ended" for d, _ in plays), dur + 120, "playback end")
        await asyncio.sleep(3)
    finally:
        for m in mics:
            await m.send(type="rec_stop")
        await asyncio.sleep(1.5)
        for m in mics:
            r = LAB.rec_close(m)
            if r is None:
                continue
            raw_wav = os.path.join(run_dir, f"raw_{m.name}.wav")
            loop = asyncio.get_event_loop()
            s16, db = await loop.run_in_executor(None, to_16k, r["path"], r["sr"], os.path.join(run_dir, f"recording_{m.name}.wav"))
            await loop.run_in_executor(None, pcm_to_wav, r["path"], raw_wav, r["sr"])
            meta["mics"][m.name] = {"model": m.model, "sr": r["sr"], "seconds": round(s16, 1), "rms_db": round(db, 1),
                                    "gaps_s": round(r["gaps"], 1), "capture": m.capture,
                                    "mic_lost_s": round((m.mic_lost or 0.0) - r["lost0"], 3)}
            LAB.log(f"  {m.name}: {s16:.0f} s, {db:.1f} dBFS, gaps {r['gaps']:.1f} s")
        meta["end"] = now()
        json.dump(meta, open(os.path.join(run_dir, "run.json"), "w"), indent=1)
        await LAB.push_state()
    return run_dir, meta


def pcm_to_wav(pcm, wav_path, sr):
    with open(pcm, "rb") as f, wave.open(wav_path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        while chunk := f.read(1 << 22):
            w.writeframes(chunk)
    os.remove(pcm)


def level_report(run_dir, mics):
    """Sweep level vs. the silence before it, per mic (recordings are aligned by the sweep's envelope)."""
    import scipy.io.wavfile as wf
    rep = {}
    for m in mics:
        p = os.path.join(run_dir, f"recording_{m}.wav")
        if not os.path.exists(p):
            continue
        _, x = wf.read(p); x = x.astype(np.float32) / 32768
        fr = 1600
        e = np.array([np.mean(x[i:i + fr] ** 2) for i in range(0, len(x) - fr, fr)]) + 1e-12
        db = 10 * np.log10(e)
        loud = np.sort(db)[-int(3.5 * SR_OUT / fr):]               # the 4 s sweep -> top 3.5 s of 0.1 s frames
        quiet = np.sort(db)[:int(1.5 * SR_OUT / fr)]
        rep[m] = {"sweep_db": round(float(np.mean(loud)), 1), "floor_db": round(float(np.mean(quiet)), 1),
                  "snr_db": round(float(np.mean(loud) - np.mean(quiet)), 1), "clipped": bool(np.mean(np.abs(x) > 0.99) > 1e-4)}
    return rep


async def orchestrate(mode, set_name, speaker_id=None, plays=None, delays=None):
    online = lambda d: d.ws is not None
    try:
        if mode == "multi":                                     # several speakers at once, each with its own set
            groups = [[(LAB.devs[p["id"]], p.get("set") or set_name) for p in plays]]
            delays = {p["id"]: float(p.get("delay_s", 0)) for p in plays}
        elif mode == "single":
            groups = [[(LAB.devs[speaker_id], set_name)]]
        else:
            groups = [[(d, set_name)] for d in LAB.devs.values() if online(d) and d.role in ("speaker", "both")]
        if not groups or not groups[0]:
            raise RuntimeError("no speaker")
        if any(not online(d) for g in groups for d, _ in g):
            raise RuntimeError("a speaker is offline")
        LAB.run_info = {"mode": mode, "set": set_name, "queue": ["+".join(d.name for d, _ in g) for g in groups],
                        "done": [], "abort": False}
        await prepare([x for g in groups for x in g])
        stamp = datetime.datetime.now().strftime("%m%d-%H%M")
        for g in groups:
            playing = {d.id for d, _ in g}
            mics = [d for d in LAB.devs.values() if online(d) and d.id not in playing and d.role in ("mic", "both")]
            names = "+".join(d.name for d, _ in g)
            tag = f"{stamp}-spk-{names}" if set_name != "_test" else f"{stamp}-{names}"
            run_dir, meta = await run_one(g, mics, tag, delays)
            if set_name == "_test":
                rep = level_report(run_dir, [m.name for m in mics])
                LAB.log(f"level check, {names} playing: " + "; ".join(
                    f"{k} sweep {v['sweep_db']} dBFS, floor {v['floor_db']}, SNR {v['snr_db']} dB{' CLIPPED' if v['clipped'] else ''}"
                    for k, v in rep.items()))
                meta["levels"] = rep
                json.dump(meta, open(os.path.join(run_dir, "run.json"), "w"), indent=1)
            LAB.run_info["done"].append(tag)
        LAB.log(f"{mode} {set_name}: all runs done")
    except Abort:
        LAB.log("aborted")
    except Exception as e:                                       # noqa: BLE001 (report anything to the control page)
        LAB.log(f"run failed: {type(e).__name__}: {e}")
    finally:
        for d in LAB.devs.values():
            if d.rec:
                LAB.rec_close(d)
            await d.send(type="stop_all")
        LAB.run_info = None
        await LAB.push_state()


# ---------------------------------------------------------------- web
def local_only(request):
    # A local port forward makes LAN clients arrive from 127.0.0.1, so also require a local Host header.
    host = (request.host or "").rsplit(":", 1)[0].strip("[]").lower()
    if request.remote not in ("127.0.0.1", "::1") or host not in ("localhost", "127.0.0.1", "::1"):
        raise web.HTTPForbidden(text="the control page is only served to this computer")


async def page_phone(request):
    return web.FileResponse(os.path.join(HERE, "phone.html"), headers={"Cache-Control": "no-store"})


async def page_admin(request):
    local_only(request)
    return web.FileResponse(os.path.join(HERE, "admin.html"), headers={"Cache-Control": "no-store"})


async def playlist(request):
    s = request.match_info["set"]
    if s not in {x["name"] for x in list_sets()}:
        raise web.HTTPNotFound()
    return web.FileResponse(os.path.join(ROOM, s, "playlist.wav"))


async def test_wav(request):
    p = os.path.join(STATE, "test.wav")
    if not os.path.exists(p):
        make_test_wav(p)
    return web.FileResponse(p)


async def ws_phone(request):
    ws = web.WebSocketResponse(heartbeat=10, max_msg_size=16 * 2 ** 20)
    await ws.prepare(request)
    d = None
    async for msg in ws:
        if msg.type == WSMsgType.BINARY:
            if d is not None:
                LAB.rec_audio(d, msg.data)
            continue
        if msg.type != WSMsgType.TEXT:
            continue
        m = json.loads(msg.data)
        t = m.get("type")
        if t == "hello":
            did = safe(m["id"])
            d = LAB.devs.get(did) or Device(did)
            LAB.devs[did] = d
            if d.ws is not None:
                await d.ws.close()
            d.ws, d.sr, d.state = ws, int(m.get("sr", 48000)), "idle"
            d.model = m.get("model") or d.model
            d.capture = m.get("capture", "")
            if not d.name:
                d.name = LAB.unique_name(safe(d.model or "phone"), did)
            d.ready_set = None
            LAB.save()
            LAB.log(f"{d.name} joined ({d.model}, {d.sr} Hz)")
            await d.send(type="welcome", name=d.name, role=d.role)
            if d.rec is not None:                               # reconnected during a run: keep recording
                if d.rec["sr"] != d.sr:
                    LAB.log(f"{d.name}: rate changed on reconnect, recording stopped"); LAB.rec_close(d)
                else:
                    LAB.rec_resume(d); await d.send(type="rec_start")
        elif d is None:
            continue
        elif t == "status":
            for k in ("state", "level", "battery", "prog", "play_pos", "mic_lost"):
                if k in m:
                    setattr(d, k, m[k])
            if m.get("ready_set"):
                d.ready_set = m["ready_set"]
            if m.get("state") == "error":
                LAB.log(f"{d.name}: {m.get('error')}")
        await LAB.push_state()
    if d is not None and d.ws is ws:
        d.ws, d.state = None, "offline"
        LAB.log(f"{d.name} left")
        await LAB.push_state()
    return ws


async def ws_admin(request):
    local_only(request)
    ws = web.WebSocketResponse(heartbeat=10)
    await ws.prepare(request)
    LAB.admins.add(ws)
    await ws.send_json({"type": "init", "log": LAB.log_lines})
    await LAB.push_state()
    async for msg in ws:
        if msg.type != WSMsgType.TEXT:
            continue
        m = json.loads(msg.data)
        t = m.get("type")
        d = LAB.devs.get(m.get("id", ""))
        if t == "set" and d is not None:
            if "name" in m:
                d.name = LAB.unique_name(safe(m["name"]), d.id)
            if m.get("role") in ("mic", "speaker", "both", "off"):
                d.role = m["role"]
            if "vol" in m:
                d.vol = max(0.0, min(1.0, float(m["vol"])))
                await d.send(type="vol", vol=d.vol)
            LAB.save()
            await d.send(type="welcome", name=d.name, role=d.role)
        elif t == "forget" and d is not None and d.ws is None:
            del LAB.devs[d.id]; LAB.save()
        elif t in ("run", "rotate", "level", "multi") and (LAB.task is None or LAB.task.done()):
            if t == "multi":                                    # {"plays": [{"id", "set", "delay_s"}], "set": default set}
                ps = [p for p in m.get("plays", []) if p.get("id") in LAB.devs]
                if ps:
                    LAB.task = asyncio.create_task(orchestrate("multi", m.get("set") or ps[0].get("set"), plays=ps))
            elif t == "level":
                LAB.task = asyncio.create_task(orchestrate("rotate" if not m.get("id") else "single", "_test", m.get("id")))
            elif t == "run" and d is not None:
                LAB.task = asyncio.create_task(orchestrate("single", m["set"], d.id))
            elif t == "rotate":
                LAB.task = asyncio.create_task(orchestrate("rotate", m["set"]))
        elif t == "abort" and LAB.run_info:
            LAB.run_info["abort"] = True
            for x in LAB.devs.values():
                await x.send(type="stop_all")
            LAB.log("abort requested")
        elif t == "beep" and d is not None:
            await d.send(type="beep")
        elif t == "reload" and d is not None:                   # phone page reloads itself (picks up a new page version)
            await d.send(type="reload")
        await LAB.push_state()
    LAB.admins.discard(ws)
    return ws


def main():
    crt, key = ensure_cert()
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH); ctx.load_cert_chain(crt, key)
    app = web.Application(client_max_size=2 ** 24)
    app.add_routes([web.get("/", page_phone), web.get("/admin", page_admin), web.get("/ws", ws_phone),
                    web.get("/admin_ws", ws_admin), web.get("/sets/{set}/playlist.wav", playlist),
                    web.get("/test.wav", test_wav)])
    ips = [i for i in lan_addresses() if not i.startswith("127.")]
    print("phones:  " + "  ".join(f"https://{i}:{PORT}/" for i in ips), flush=True)
    print(f"control: https://localhost:{PORT}/admin", flush=True)
    web.run_app(app, host=HOST, port=PORT, ssl_context=ctx, print=None)


if __name__ == "__main__":
    main()
