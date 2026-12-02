"""A small fake simulator speaking the protocol over a real WebSocket, in this process.

Not a physics model: a boat sails at a speed that depends only on the true
wind angle, turns with its rudder, and "passes" a course element by coming
within PASS_RADIUS of its point. Enough to test the client and the Gymnasium
environment without Unity. Every request it receives is checked with
sim_protocol.parse_client, and every message it sends with parse_sim.
"""

from __future__ import annotations

import base64
import io
import json
import math
import threading
import time

from pydantic import ValidationError
from websockets.sync.server import serve

from sim_protocol import PROTOCOL_VERSION, parse_client, parse_sim

PASS_RADIUS = 15.0
LIMITS = {"rudder_max": 35, "boom_range": [5, 85], "rudder_rate": 70, "sheet_rate": 60}

#: Island Sprint's course as the spec's example has it.
SPRINT_COURSE = {
    "marks": {"committee": [0, -25], "pin": [0, 25], "m1": [145, 32], "m2": [48, -120],
              "m3": [185, -208], "finish-boat": [62, -337], "finish-pin": [34, -303]},
    "sequence": [{"start": ["committee", "pin"], "time": 10},
                 {"round": "m1", "side": "starboard", "via": [[78, 72]]},
                 {"round": "m2", "side": "port"},
                 {"round": "m3", "side": "starboard"},
                 {"finish": ["finish-boat", "finish-pin"], "via": [[132, -224], [108, -268]]}],
}
SPRINT_SLOTS = [(-45.0, 0.0), (-45.0, -14.0), (-45.0, 14.0)]
#: Static hazards on the map (loaded.hazards) while the hazards option is on, as Unity's sprint has some.
HAZARDS = [{"kind": "rock", "east": 72.5, "north": -133.9, "radius": 1.9},
           {"kind": "barrel", "east": 88.0, "north": 19.0, "radius": 1.6}]


class Refuse(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code, self.message = code, message


def _point(course, i):
    names = course["sequence"][i]
    kind = next(k for k in ("start", "round", "gate", "finish") if k in names)
    ms = names[kind] if isinstance(names[kind], list) else [names[kind]]
    pts = [course["marks"][m] for m in ms]
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


class Session:
    def __init__(self, sim: FakeSim, ws):
        self.sim, self.ws = sim, ws
        self.mode = None
        self.realtime_factor = 1.0
        self.observe_hz = 0.0
        self.scenario = None
        self.boats = {}          # id -> spec
        self.state = {}          # id -> dict
        self.commands = {}
        self.time = 0.0
        self.seed = 0
        self.wind_dir, self.wind_speed = 0.0, 8.0
        self.course = None
        self.start_time = None
        self.pending_events = []
        self.ready = False
        self.lock = threading.RLock()
        self.running = True

    # sending
    def send(self, msg):
        parse_sim(msg)                       # the fake must speak the protocol too
        self.ws.send(json.dumps(msg))

    def event(self, kind, boat=None, **kw):
        e = {"time": round(self.time, 6), "kind": kind, "boat": boat, **kw}
        if self.mode == "realtime":
            self.send({"type": "event", **e})
        else:
            self.pending_events.append(e)

    # world
    def reset_world(self):
        self.time = 0.0
        self.wind_dir = (self.base_wind_dir + (self.seed % 7) - 3) % 360
        n = len(self.course["sequence"]) if self.course else 0
        for k, (bid, spec) in enumerate(self.boats.items()):
            start = spec.get("start")
            if start is None:
                e, nth = SPRINT_SLOTS[k] if self.slots else (self.boat_start[0], self.boat_start[1])
                start = {"east": e, "north": nth, "heading": 90.0}
            self.state[bid] = {"east": float(start["east"]), "north": float(start["north"]),
                               "heading": float(start["heading"]), "speed": 0.0, "rudder": 0.0, "sail": 45.0,
                               "yaw_rate": 0.0, "next": 0, "passed": [None] * n, "finished": False}
            self.commands[bid] = {"rudder": 0.0, "sail": 45.0}
        self.pending_events = []
        self.gun_fired = False

    def tick(self, dt):
        self.time += dt
        clock = self.time - self.start_time if self.start_time is not None else None
        if clock is not None and clock >= 0 and not self.gun_fired:
            self.gun_fired = True
            self.event("gun")
        for bid, s in self.state.items():
            cmd = self.commands[bid]
            if self.boats[bid].get("controller") == "builtin":
                cmd = {"rudder": 0.0, "sail": 60.0}
            s["rudder"] = max(-35.0, min(35.0, cmd["rudder"]))
            s["sail"] = max(5.0, min(85.0, cmd["sail"]))
            twa = abs((self.wind_dir - s["heading"] + 180) % 360 - 180)
            target = 0.0 if twa < 35 else 0.6 * self.wind_speed * math.sin(math.radians(min(twa, 110)))
            s["speed"] += (target - s["speed"]) * min(1.0, dt / 3.0)
            s["yaw_rate"] = s["rudder"] * 0.8 * min(1.0, s["speed"] / 2 + 0.2)
            s["heading"] = (s["heading"] + s["yaw_rate"] * dt) % 360
            h = math.radians(s["heading"])
            s["east"] += s["speed"] * math.sin(h) * dt
            s["north"] += s["speed"] * math.cos(h) * dt
            if self.course and not s["finished"] and clock is not None and clock >= 0:
                p = _point(self.course, s["next"])
                if math.hypot(p[0] - s["east"], p[1] - s["north"]) < PASS_RADIUS:
                    i = s["next"]
                    s["passed"][i] = round(clock, 6)
                    s["next"] += 1
                    n = len(self.course["sequence"])
                    kind = "started" if i == 0 else "finished" if i == n - 1 else "rounded"
                    s["finished"] = i == n - 1
                    self.event(kind, bid, element=i)

    def observation(self, re=None):
        clock = self.time - self.start_time if self.start_time is not None else None
        boats = {}
        for bid, s in self.state.items():
            h = math.radians(s["heading"])
            twa = (self.wind_dir - s["heading"] + 180) % 360 - 180
            boats[bid] = {
                "east": s["east"], "north": s["north"], "heading": s["heading"], "speed": s["speed"],
                "velocity": {"east": s["speed"] * math.sin(h), "north": s["speed"] * math.cos(h)},
                "yaw_rate": s["yaw_rate"], "heel": None, "rudder": s["rudder"], "sail": s["sail"], "boom": None,
                "wind": {"direction": self.wind_dir, "speed": self.wind_speed},
                "apparent_wind": {"angle": twa if twa != -180 else 180, "speed": self.wind_speed},
                "depth": None, "aground": False, "collision": False, "capsized": False,
                "race": None if not self.course else {"next": s["next"], "ocs": False, "finished": s["finished"],
                                                      "passed": list(s["passed"]), "mark_touches": 0}}
        msg = {"type": "observe", "time": round(self.time, 6), "race_clock": clock,
               "wind": {"direction": self.wind_dir, "speed": self.wind_speed}, "boats": boats,
               "events": [] if self.mode == "realtime" else self.pending_events}
        if re is not None:
            msg["re"] = re
        if self.mode != "realtime":
            self.pending_events = []
        return msg

    # requests
    def handle(self, data):
        rid = data.get("id") if isinstance(data, dict) else None
        try:
            if not isinstance(data, dict) or "type" not in data:
                raise Refuse("bad_request", "not a message")
            if data["type"] not in ("hello", "load", "reset", "act", "step", "observe", "render"):
                raise Refuse("unknown_type", f"unknown type {data['type']}")
            if data["type"] == "hello" and "protocol" in data and data["protocol"] != self.sim.protocol:
                self.send({"type": "error", "re": rid, "code": "version_mismatch",
                           "message": f"client speaks {data['protocol']}, this simulator {self.sim.protocol}"})
                self.ws.close()
                return
            try:
                req = parse_client(data)
            except ValidationError as err:
                raise Refuse("bad_request", str(err).splitlines()[0]) from None
            self.sim.received.append(data)
            with self.lock:
                reply = getattr(self, "do_" + req.type)(req)
            reply["re"] = req.id
            self.send(reply)
        except Refuse as r:
            msg = {"type": "error", "code": r.code, "message": r.message}
            if rid is not None:
                msg["re"] = rid
            self.send(msg)

    def do_hello(self, req):
        if self.mode is not None:
            raise Refuse("bad_request", "hello twice")
        self.mode, self.realtime_factor, self.observe_hz = req.mode, req.realtime_factor, req.observe_hz
        if self.sim.garbage_after_hello:
            self.ws.send(json.dumps({"type": "observe", "time": "soon"}))
        return {"type": "hello", "protocol": self.sim.protocol, "simulator": "fake", "simulator_version": "test",
                "mode": self.mode, "tick": 0.02, "cameras": list(self.sim.cameras),
                "options": ["hazards"], "max_boats": 4}

    def do_load(self, req):
        if self.mode is None:
            raise Refuse("not_ready", "hello first")
        unknown = set(req.options) - {"hazards"}
        if unknown:
            raise Refuse("unsupported", f"options {sorted(unknown)}")
        buoys = []
        if isinstance(req.scenario, str):
            if req.scenario != "sprint":
                raise Refuse("unknown_scenario", req.scenario)
            name, course, self.base_wind_dir, self.slots = "sprint", SPRINT_COURSE, 0.0, True
            self.boat_start = SPRINT_SLOTS[0]
        else:
            sc = req.scenario
            if sc.get("map") != "sprint":
                raise Refuse("unknown_map", str(sc.get("map")))
            name = req.name or "inline"
            course = sc.get("course")
            if course:
                used = {m for el in course["sequence"] for k, v in el.items()
                        if k in ("start", "round", "gate", "finish") for m in (v if isinstance(v, list) else [v])}
                course = {**course, "marks": {k: v for k, v in course["marks"].items() if k in used}}
            self.base_wind_dir, self.slots = float(sc["wind"]["direction"]), False
            b = sc["boat"]
            self.boat_start = (b["east"], b["north"]) if isinstance(b, dict) else tuple(b)
            buoys = [{"east": u["east"], "north": u["north"], "color": u.get("color", "orange"), "radius": 0.8}
                     for u in sc.get("buoys") or []]
        specs = [b.model_dump() for b in req.boats] if req.boats else [{"id": "boat", "controller": "external",
                                                                         "start": None}]
        if len(specs) > 4:
            raise Refuse("bad_request", "at most 4 boats")
        if any(s["controller"] == "human" for s in specs) and self.mode == "lockstep":
            raise Refuse("bad_request", "human boats only in real time")
        self.boats = {s["id"]: s for s in specs}
        self.course = course
        self.start_time = None
        if course:
            self.start_time = float(next((e["time"] for e in course["sequence"] if "time" in e), 0.0))
        self.seed = req.seed
        self.ready = False
        self.scenario = name
        return {"type": "loaded", "scenario": name, "map": "sprint", "course": course, "start_time": self.start_time,
                "buoys": buoys, "hazards": list(HAZARDS) if req.options.get("hazards", True) else [],
                "boats": [{"id": s["id"], "controller": s["controller"], "profile": "arcade", "limits": LIMITS}
                          for s in specs]}

    def do_reset(self, req):
        if self.scenario is None:
            raise Refuse("not_ready", "load first")
        if req.seed is not None:
            self.seed = req.seed
        self.reset_world()
        self.ready = True
        self.wall_start = time.monotonic()
        return self.observation()

    def _need_ready(self):
        if not self.ready:
            raise Refuse("not_ready", "load and reset first")

    def _apply(self, boats):
        for bid, a in boats.items():
            if bid not in self.boats:
                raise Refuse("unknown_boat", bid)
            if self.boats[bid]["controller"] != "external":
                raise Refuse("bad_request", f"{bid} is not external")
        for bid, a in boats.items():
            if a.rudder is not None:
                self.commands[bid]["rudder"] = a.rudder
            if a.sail is not None:
                self.commands[bid]["sail"] = a.sail

    def do_act(self, req):
        self._need_ready()
        self._apply(req.boats)
        return {"type": "ok"}

    def do_step(self, req):
        if self.mode == "realtime":
            raise Refuse("wrong_mode", "step is for lockstep sessions")
        self._need_ready()
        self._apply(req.boats)
        for _ in range(max(1, math.floor(req.seconds / 0.02 + 0.5))):     # ties up, as Unity
            self.tick(0.02)
        return self.observation()

    def do_observe(self, req):
        self._need_ready()
        return self.observation()

    def do_render(self, req):
        if not self.sim.cameras:
            raise Refuse("unsupported", "headless")
        self._need_ready()
        if req.boat not in self.boats:
            raise Refuse("unknown_boat", req.boat)
        from PIL import Image
        img = Image.new("RGB", (req.width, req.height), (10, 120, 200))
        buf = io.BytesIO()
        img.save(buf, "PNG" if req.format == "png" else "JPEG")
        return {"type": "render", "time": self.time, "boat": req.boat, "camera": req.camera, "width": req.width,
                "height": req.height, "format": req.format, "data": base64.b64encode(buf.getvalue()).decode()}

    # real time: advance with the wall clock, push observations
    def realtime_loop(self):
        last_push = time.monotonic()
        while self.running:
            time.sleep(0.01)
            with self.lock:
                if self.mode != "realtime" or not self.ready:
                    continue
                target = (time.monotonic() - self.wall_start) * self.realtime_factor
                while self.time + 0.02 <= target:
                    self.tick(0.02)
                if self.observe_hz > 0 and time.monotonic() - last_push >= 1.0 / self.observe_hz:
                    last_push = time.monotonic()
                    try:
                        self.send(self.observation())
                    except Exception:   # noqa: BLE001 - closed
                        return


class FakeSim:
    """Serve on 127.0.0.1 (a free port) in a thread: ``with FakeSim() as sim: SimClient(sim.url)``."""

    def __init__(self, protocol=PROTOCOL_VERSION, cameras=(), refuse_all=False, garbage_after_hello=False):
        self.protocol = protocol
        self.cameras = tuple(cameras)
        self.refuse_all = refuse_all
        self.garbage_after_hello = garbage_after_hello
        self.received = []

    def _handler(self, ws):
        if self.refuse_all:      # as if another client held the session
            ws.send(json.dumps({"type": "error", "code": "unsupported", "message": "another client is connected"}))
            ws.close()
            return
        session = Session(self, ws)
        rt = threading.Thread(target=session.realtime_loop, daemon=True)
        rt.start()
        try:
            for raw in ws:
                try:
                    data = json.loads(raw)
                except ValueError:
                    session.send({"type": "error", "code": "bad_request", "message": "not JSON"})
                    continue
                session.handle(data)
        except Exception:        # noqa: BLE001 - the client went away
            pass
        finally:
            session.running = False

    def __enter__(self):
        self.server = serve(self._handler, "127.0.0.1", 0)
        self.url = f"ws://127.0.0.1:{self.server.socket.getsockname()[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.thread.join(timeout=5)
