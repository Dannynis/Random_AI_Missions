"""A computer as a phone-lab device, without a browser: its sound card plays and records directly.

usage: python pc_client.py [--url https://localhost:8443] [--name PC] [--in-api "Windows WDM-KS"]
                           [--in-name "Microphone Array"] [--in-rate 48000] [--in-channels 2]
                           [--out-api MME] [--out-name Headphones] [--no-play]
Joins the lab like a phone: streams the first mic channel as Int16 at the input rate while a run records, and plays a
set's playlist on the output device when told to. The input stream is one continuous device stream, so the recording
has no dropped buffers (overflows are counted and reported). Needs numpy, scipy, sounddevice, aiohttp.
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import time

import aiohttp
import numpy as np
import scipy.io.wavfile as wf
import sounddevice as sd


def find(api, name, kind):
    for i, d in enumerate(sd.query_devices()):
        if (sd.query_hostapis(d["hostapi"])["name"] == api and name.lower() in d["name"].lower()
                and d[f"max_{kind}_channels"] > 0):
            return i
    raise SystemExit(f"no {kind} device matching {name!r} on {api!r}")


class Client:
    def __init__(self, a):
        self.a = a
        self.rec = False
        self.ws = None
        self.loop = None
        self.q: asyncio.Queue = None
        self.level = -120.0
        self.overflows = 0
        self.pl = None                                          # int16 playlist at its own rate
        self.pl_sr = 16000
        self.ready = None
        self.out = None
        self.pos = 0
        self.vol = 1.0
        self.state = "idle"

    # ---- audio callbacks (sound card threads)
    def cb_in(self, indata, frames, t, status):
        if status:
            self.overflows += 1
        x = indata[:, 0]
        self.level = max(self.level, 10 * np.log10(float(np.mean(x * x)) + 1e-12))
        if self.rec:
            b = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
            self.loop.call_soon_threadsafe(self.q.put_nowait, b)

    def cb_out(self, outdata, frames, t, status):
        p = self.pos
        chunk = self.pl[p:p + frames].astype(np.float32) * (self.vol / 32768)
        outdata[:len(chunk), 0] = chunk
        outdata[len(chunk):] = 0
        self.pos = p + frames
        if p >= len(self.pl):
            raise sd.CallbackStop

    # ---- lab protocol
    async def send(self, **m):
        if self.ws is not None and not self.ws.closed:
            try:
                await self.ws.send_json(m)
            except (ConnectionError, RuntimeError):
                pass

    async def set_state(self, s):
        self.state = s
        await self.send(type="status", state=s)

    async def prepare(self, session, set_name, url):
        if self.ready != set_name:
            await self.set_state("downloading")
            async with session.get(self.a.url + url, ssl=False) as r:
                data = await r.read()
            sr, x = wf.read(io.BytesIO(data))
            self.pl, self.pl_sr = (x if x.ndim == 1 else x[:, 0]).astype(np.int16), sr
            self.ready = set_name
        await self.send(type="status", ready_set=set_name, prog=100)
        await self.set_state("idle")

    def stop_play(self):
        if self.out is not None:
            self.out.abort(); self.out.close(); self.out = None

    async def play(self, vol):
        self.stop_play()
        self.vol, self.pos = vol, 0
        done = asyncio.Event()
        self.out = sd.OutputStream(samplerate=self.pl_sr, channels=1, dtype="float32", device=self.a.out_dev,
                                   callback=self.cb_out,
                                   finished_callback=lambda: self.loop.call_soon_threadsafe(done.set))
        out = self.out
        out.start()
        await self.set_state("playing")

        async def watch():
            while not done.is_set():
                await asyncio.sleep(2)
                await self.send(type="status", play_pos=round(self.pos / self.pl_sr))
            if self.out is out and self.pos >= len(self.pl):    # finished on its own (not stopped)
                await self.set_state("ended")
        asyncio.create_task(watch())

    async def pump(self):
        while True:
            b = await self.q.get()
            while not self.q.empty() and len(b) < 2 * self.a.in_rate // 5:
                b += self.q.get_nowait()
            if self.rec and self.ws is not None and not self.ws.closed:
                try:
                    await self.ws.send_bytes(b)
                except (ConnectionError, RuntimeError):
                    pass

    async def levels(self):
        while True:
            await asyncio.sleep(1)
            await self.send(type="status", level=round(self.level, 1), mic_lost=self.overflows)
            self.level = -120.0

    async def run(self):
        a = self.a
        self.loop, self.q = asyncio.get_running_loop(), asyncio.Queue()
        stream = sd.InputStream(samplerate=a.in_rate, channels=a.in_channels, dtype="float32", device=a.in_dev,
                                callback=self.cb_in)
        stream.start()
        asyncio.create_task(self.pump()); asyncio.create_task(self.levels())
        async with aiohttp.ClientSession() as session:
            while True:
                try:
                    async with session.ws_connect(a.url + "/ws", ssl=False, heartbeat=10, max_msg_size=0) as ws:
                        self.ws = ws
                        await ws.send_json({"type": "hello", "id": "native-" + a.name, "model": "native sound card",
                                            "sr": a.in_rate, "capture": "native"})
                        await self.send(type="status", state=self.state)
                        print(time.strftime("%H:%M:%S"), "connected", flush=True)
                        async for msg in ws:
                            if msg.type != aiohttp.WSMsgType.TEXT:
                                continue
                            m = json.loads(msg.data); t = m["type"]
                            if t == "prepare":
                                asyncio.create_task(self.prepare(session, m["set"], m["url"]))
                            elif t == "play" and not a.no_play:
                                await self.play(float(m.get("vol", 1)))
                            elif t == "rec_start":
                                self.rec = True
                                if self.state != "playing":
                                    await self.set_state("recording")
                            elif t == "rec_stop":
                                self.rec = False
                                if self.state == "recording":
                                    await self.set_state("idle")
                            elif t == "stop_all":
                                self.rec = False; self.stop_play(); await self.set_state("idle")
                            elif t == "vol":
                                self.vol = float(m["vol"])
                except (aiohttp.ClientError, OSError) as e:
                    print(time.strftime("%H:%M:%S"), "connection lost:", e, flush=True)
                self.ws = None
                await asyncio.sleep(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="https://localhost:8443")
    ap.add_argument("--name", default="PC")
    ap.add_argument("--in-api", default="Windows WDM-KS")
    ap.add_argument("--in-name", default="Microphone Array")
    ap.add_argument("--in-rate", type=int, default=48000)
    ap.add_argument("--in-channels", type=int, default=2)
    ap.add_argument("--out-api", default="MME")
    ap.add_argument("--out-name", default="Headphones")
    ap.add_argument("--no-play", action="store_true")
    a = ap.parse_args()
    a.in_dev, a.out_dev = find(a.in_api, a.in_name, "input"), find(a.out_api, a.out_name, "output")
    print("in", sd.query_devices(a.in_dev)["name"], "| out", sd.query_devices(a.out_dev)["name"], flush=True)
    asyncio.run(Client(a).run())


if __name__ == "__main__":
    main()
