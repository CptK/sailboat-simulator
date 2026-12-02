"""A synchronous client for the simulator protocol (docs/sim_protocol.md).

    from sim_protocol import SimClient

    with SimClient("ws://127.0.0.1:8765") as sim:          # connects and says hello
        sim.load("sprint", boats=["blue"])                  # a scenario built into the simulator
        obs = sim.reset(seed=7)
        while not obs.boats["blue"].race.finished:
            obs = sim.step(0.2, {"blue": (5.0, 60.0)})      # rudder, sail in degrees

Every message sent is built from the protocol's models and every message
received is validated by them. An `error` from the simulator is raised as
`SimError` with its `code`. A background thread reads the connection, so in
real time the simulator's own `observe` and `event` messages are kept as they
arrive (`latest_observation`, `wait_observation`, `poll_events`).
"""

from __future__ import annotations

import base64
import io
import json
import logging
import queue
import threading
import time
import warnings
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect as ws_connect

from sim_protocol import scenario as scenario_format
from sim_protocol.course import RaceCourse
from sim_protocol.sensors import FULL, POLICY_KEYS, SensorProfile
from sim_protocol.messages import (
    PROTOCOL_VERSION, Act, Action, BoatSpec, Error, Event, EventMessage, Hello, Image, Load,
    Loaded, Observation, Observe, Ok, Render, Reset, SimHello, Step, parse_sim, version_compatible)

__all__ = ["SimClient", "SimError", "ProtocolViolation", "SimConnectionClosed", "DEFAULT_URL",
           "ActionLike", "image_bytes", "image_array", "image_pil", "check_scenario"]

log = logging.getLogger(__name__)

DEFAULT_URL = "ws://127.0.0.1:8765"
CLIENT_NAME = f"sim_protocol-python/{PROTOCOL_VERSION}"

#: An action for one boat: an Action, {"rudder": .., "sail": ..}, or (rudder, sail) in degrees.
ActionLike = Action | Mapping[str, float | None] | tuple[float | None, float | None]


class SimError(Exception):
    """The simulator answered `error`; `code` is the protocol's error code (e.g. "bad_request").

    Also raised on the client side with the protocol's codes where the client
    finds the problem first: "version_mismatch" when the simulator speaks
    another version, "invalid_scenario" when a scenario fails its checks.
    """

    def __init__(self, code: str, message: str, request: dict | None = None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.request = request          # the request it answers, as sent (None: unsolicited)


class ProtocolViolation(SimError):
    """The simulator sent something the protocol does not allow (invalid message, reply out of order)."""

    def __init__(self, message: str, raw: Any = None):
        super().__init__("protocol_violation", message)
        self.raw = raw


class SimConnectionClosed(SimError):
    """The connection is closed (by the simulator, the network, or `close`)."""

    def __init__(self, message: str = "the connection is closed"):
        super().__init__("connection_closed", message)


# ── images ───────────────────────────────────────────────────────────────────

def image_bytes(image: Image) -> bytes:
    """The image file (JPEG or PNG) a `render` reply carries."""
    return base64.b64decode(image.data)


def image_pil(image: Image):
    """A `render` reply as a PIL image (RGB). Needs pillow (pip install 'sim-protocol[images]')."""
    try:
        from PIL import Image as PILImage
    except ImportError as err:
        raise ImportError("decoding images needs pillow: pip install pillow") from err
    return PILImage.open(io.BytesIO(image_bytes(image))).convert("RGB")


def image_array(image: Image):
    """A `render` reply as a numpy array, shape (height, width, 3), dtype uint8, RGB."""
    import numpy as np

    return np.asarray(image_pil(image), dtype=np.uint8)


# ── scenarios ────────────────────────────────────────────────────────────────

def _clean(value):
    """YAML data made JSON-friendly: empty sections (`buoys:` → None) dropped, tuples as lists."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items() if v is not None}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def check_scenario(data: dict, name: str = "inline", path: Path | None = None,
                   check_map: bool | None = None) -> scenario_format.Scenario:
    """Run the checks of the scenario format on scenario data, as the navigation stack does.

    Structure and course always (``sim_protocol.scenario.parse_scenario``).
    Positions on water (``check_positions``) when the map is known here, i.e.
    this repository's map code and shapely are available and the map is in
    maps/catalog.yaml; maps only a simulator knows (Unity's "sprint") are
    checked by that simulator. ``check_map=True`` makes an unknown map an
    error, False skips the position check.

    Raises:
        SimError: code "invalid_scenario", with the checker's message.
    """
    try:
        parsed = scenario_format.parse_scenario(data, name, path)
    except scenario_format.ScenarioError as err:
        raise SimError("invalid_scenario", str(err)) from None
    if check_map is False:
        return parsed
    known = scenario_format.local_maps()
    if known is None or parsed.map not in known:
        if check_map:
            raise SimError("invalid_scenario", f"map {parsed.map!r} is not known here, positions not checked "
                                               f"(known: {sorted(known) if known else 'none'})")
        log.debug("map %r not known locally; positions left to the simulator", parsed.map)
        return parsed
    errors, warns = scenario_format.check_positions(parsed)
    for w in warns:
        warnings.warn(f"{path or name}: {w}", stacklevel=3)
    if errors:
        raise SimError("invalid_scenario", f"{path or name}: " + "; ".join(errors))
    return parsed


def _without_policy(data: dict) -> dict:
    """Scenario data without sensors, chart and instruction: they are for the harness, not the simulator."""
    return {k: v for k, v in data.items() if k not in POLICY_KEYS}


def _scenario_request(scenario, name: str | None,
                      check_map: bool | None) -> tuple[str | dict, str | None, SensorProfile]:
    """What `load` sends: a built-in name as is, a file or dict checked and inline; and the sensor profile."""
    if isinstance(scenario, scenario_format.Scenario):
        if scenario.path is None:
            raise TypeError("a Scenario object without a file: pass its data as a dict instead")
        scenario = scenario.path
    if isinstance(scenario, (str, Path)):
        path = Path(scenario)
        text = str(scenario)
        is_file = isinstance(scenario, Path) or text.endswith((".yaml", ".yml")) or "/" in text or path.is_file()
        if not is_file:
            local = Path(scenario_format.SCENARIOS_DIR) / f"{text}.yaml"
            if not local.is_file():
                return text, None, FULL           # a name the simulator knows (built in)
            path = local                          # a scenario of this repository: sent inline
        if not path.is_file():
            raise FileNotFoundError(f"no scenario file {path}")
        try:
            data = scenario_format.read_scenario_data(path)
        except scenario_format.ScenarioError as err:
            raise SimError("invalid_scenario", str(err)) from None
        parsed = check_scenario(data, path.stem, path, check_map)
        return _without_policy(_clean(data)), name or path.stem, parsed.sensor_profile
    if isinstance(scenario, Mapping):
        data = dict(scenario)
        parsed = check_scenario(data, name or "inline", None, check_map)
        return _without_policy(_clean(data)), name, parsed.sensor_profile
    raise TypeError(f"scenario: a name, a YAML path or a dict, got {type(scenario).__name__}")


def _boat_specs(boats) -> list[BoatSpec] | None:
    if boats is None:
        return None
    out = []
    for b in boats:
        if isinstance(b, BoatSpec):
            out.append(b)
        elif isinstance(b, str):
            out.append(BoatSpec(id=b))
        else:
            out.append(BoatSpec.model_validate(b))
    return out


def _action(a: ActionLike) -> Action:
    if isinstance(a, Action):
        return a
    if isinstance(a, Mapping):
        return Action.model_validate(dict(a))
    rudder, sail = a
    return Action(rudder=None if rudder is None else float(rudder), sail=None if sail is None else float(sail))


def _actions(actions: Mapping[str, ActionLike] | None) -> dict[str, Action]:
    return {str(k): _action(v) for k, v in (actions or {}).items()}


# ── the client ───────────────────────────────────────────────────────────────

class SimClient:
    """One session with a simulator: connect, hello, load, reset, step / act / observe / render, close.

    Args:
        url: The simulator's WebSocket, by default ws://127.0.0.1:8765.
        mode: "lockstep" (time advances only in `step`; deterministic) or "realtime".
        client: Name and version for the simulator's logs.
        realtime_factor: Real time only: simulated seconds per wall second.
        observe_hz: Real time only: how often the simulator sends `observe` on its own (0: only when asked).
        timeout: Seconds to wait for a reply before raising TimeoutError.
        connect: Connect and say hello now (default); otherwise call `connect()`.

    Requests are serialised (one at a time, from any thread). Use as a context
    manager, or call `close()`.
    """

    def __init__(self, url: str = DEFAULT_URL, *, mode: str = "lockstep", client: str = CLIENT_NAME,
                 realtime_factor: float = 1.0, observe_hz: float = 0.0, timeout: float = 120.0,
                 connect: bool = True, max_events: int = 10000):
        self.url = url
        self.mode = mode
        self.client_name = client
        self.realtime_factor = realtime_factor
        self.observe_hz = observe_hz
        self.timeout = timeout
        self.hello: SimHello | None = None          # the simulator's hello
        self.loaded: Loaded | None = None           # the last `loaded`
        self.course: RaceCourse | None = None       # loaded.course and buoys, with geometry helpers
        #: What the loaded scenario lets a policy know (its sensors, chart, instruction); full for a
        #: simulator's own scenario. The client itself always receives everything.
        self.sensor_profile: SensorProfile = FULL
        self._ws = None
        self._reader: threading.Thread | None = None
        self._replies: queue.Queue = queue.Queue()
        self._lock = threading.Lock()                # one request at a time
        self._next_id = 1
        self._closed_reason: SimError | None = None
        self._latest: Observation | None = None
        self._observed = threading.Condition()
        self._observation_count = 0
        self._events: queue.Queue[Event] = queue.Queue(maxsize=max_events)
        if connect:
            self.connect()

    # ── connection ──────────────────────────────────────────────────────────

    def connect(self) -> SimHello:
        """Open the connection and exchange `hello`; checks the simulator's protocol version."""
        if self._ws is not None:
            raise RuntimeError("already connected")
        try:
            # entered as a context manager: websockets >= 17.1 deprecates using connect() directly
            self._ws = ws_connect(self.url, max_size=64 * 1024 * 1024, open_timeout=10,
                                  compression=None).__enter__()
        except OSError as err:
            raise ConnectionRefusedError(f"no simulator at {self.url} ({err})") from err
        self._closed_reason = None
        self._reader = threading.Thread(target=self._read_loop, name="sim_protocol-reader", daemon=True)
        self._reader.start()
        try:
            hello = self._request(Hello(id=0, protocol=PROTOCOL_VERSION, client=self.client_name, mode=self.mode,
                                        realtime_factor=self.realtime_factor, observe_hz=self.observe_hz),
                                  SimHello)
            if not version_compatible(PROTOCOL_VERSION, hello.protocol):
                raise SimError("version_mismatch", f"the simulator speaks protocol {hello.protocol}, "
                                                   f"this client {PROTOCOL_VERSION}")
        except BaseException:
            self.close()
            raise
        self.hello = hello
        log.info("connected to %s %s at %s (%s)", hello.simulator, hello.simulator_version, self.url, self.mode)
        return hello

    def close(self) -> None:
        """Close the connection, which ends the session. Safe to call twice."""
        ws, self._ws = self._ws, None
        if ws is not None:
            try:
                ws.close()
            except Exception:       # noqa: BLE001 - closing anyway
                pass
        if self._reader is not None and self._reader is not threading.current_thread():
            self._reader.join(timeout=5)
        self._reader = None

    def __enter__(self) -> SimClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def connected(self) -> bool:
        return self._ws is not None and self._closed_reason is None

    # ── requests ────────────────────────────────────────────────────────────

    def load(self, scenario: str | Path | Mapping[str, Any], *, boats: Iterable[str | dict | BoatSpec] | None = None,
             seed: int = 0, options: Mapping[str, Any] | None = None, name: str | None = None,
             check_map: bool | None = None) -> Loaded:
        """Load a scenario; `reset` must follow.

        Args:
            scenario: A name the simulator knows ("sprint"), or a scenario YAML
                file (a path ending in .yaml, or an existing file), or the
                scenario as a dict. Files and dicts are checked as the
                navigation stack checks them (``check_scenario``) and sent inline,
                without ``sensors``, ``chart`` and ``instruction``: those are
                kept in ``sensor_profile`` for the harness (sim_protocol.sensors).
            boats: Boat ids, or dicts / BoatSpec with ``id``, ``start``,
                ``controller`` ("external", "builtin", "human"). Default: one
                boat "boat".
            seed: Seeds the weather (wind gusts and shifts, waves).
            options: Simulator settings, e.g. {"hazards": False}.
            name: The name of an inline scenario (default: the file's name).
            check_map: See ``check_scenario``.
        """
        sent, inline_name, profile = _scenario_request(scenario, name, check_map)
        loaded = self._request(Load(id=0, scenario=sent, name=inline_name if isinstance(sent, dict) else None,
                                    seed=seed, boats=_boat_specs(boats), options=dict(options or {})), Loaded)
        self.loaded = loaded
        self.course = RaceCourse.from_loaded(loaded)
        self.sensor_profile = profile
        return loaded

    def reset(self, seed: int | None = None) -> Observation:
        """Every boat to its start, the race cleared, time 0. A new `seed` changes the weather."""
        return self._request(Reset(id=0, seed=seed), Observation)

    def step(self, seconds: float, actions: Mapping[str, ActionLike] | None = None) -> Observation:
        """Lockstep: apply `actions` (boat id → action), then advance `seconds` of simulated time."""
        return self._request(Step(id=0, seconds=seconds, boats=_actions(actions)), Observation)

    def act(self, actions: Mapping[str, ActionLike]) -> None:
        """Set actions (boat id → rudder, sail in degrees); they hold until the next ones."""
        self._request(Act(id=0, boats=_actions(actions)), Ok)

    def observe(self) -> Observation:
        """The current state, without advancing time."""
        return self._request(Observe(id=0), Observation)

    def render(self, boat: str, camera: str = "onboard", width: int = 224, height: int = 224,
               format: str = "jpeg") -> Image:
        """A camera image (``image_array(img)`` decodes it). Needs a simulator with cameras."""
        return self._request(Render(id=0, boat=boat, camera=camera, width=width, height=height, format=format),
                             Image)

    def render_array(self, boat: str, camera: str = "onboard", width: int = 224, height: int = 224):
        """A camera image as a numpy array (height, width, 3) uint8 RGB."""
        return image_array(self.render(boat, camera, width, height, "png"))

    # ── real time: what the simulator sends on its own ──────────────────────

    @property
    def latest_observation(self) -> Observation | None:
        """The newest observation, pushed or replied (None before the first)."""
        return self._latest

    def wait_observation(self, timeout: float | None = None) -> Observation:
        """Block until the next observation arrives (in real time with ``observe_hz`` > 0: the next push).

        Raises TimeoutError, or the connection's error when it closes.
        """
        with self._observed:
            start = self._observation_count
            self._observed.wait_for(
                lambda: self._observation_count > start or self._closed_reason is not None, timeout=timeout)
            if self._observation_count > start:
                return self._latest
            if self._closed_reason is not None:
                raise self._closed_reason
            raise TimeoutError(f"no observation within {timeout} s")

    def poll_events(self) -> list[Event]:
        """Real time: the `event` messages received since the last call, oldest first.

        In lockstep, events come in each observation's ``events`` instead.
        """
        out = []
        while True:
            try:
                out.append(self._events.get_nowait())
            except queue.Empty:
                return out

    @property
    def events(self) -> queue.Queue:
        """Real time: the queue of `event` messages (``events.get(timeout=1)``)."""
        return self._events

    # ── internals ───────────────────────────────────────────────────────────

    def _request(self, message, expect: type):
        with self._lock:
            if self._ws is None:
                raise SimConnectionClosed("not connected")
            if self._closed_reason is not None:
                raise self._closed_reason
            message.id = self._next_id
            self._next_id += 1
            payload = message.model_dump(mode="json", exclude_none=True)
            text = json.dumps(payload)
            try:
                self._ws.send(text)
            except ConnectionClosed:
                if self._reader is not None:          # let it record why (e.g. a refusal it just read)
                    self._reader.join(timeout=2)
                raise self._closed_reason or SimConnectionClosed() from None
            deadline = time.monotonic() + self.timeout
            while True:
                try:
                    reply = self._replies.get(timeout=max(0.0, deadline - time.monotonic()))
                except queue.Empty:
                    raise TimeoutError(f"no reply to {message.type} within {self.timeout} s") from None
                if isinstance(reply, SimError):          # the connection ended, or garbage arrived
                    if reply.request is None and reply.code not in ("protocol_violation", "connection_closed"):
                        reply.request = payload
                    raise reply
                if reply.re != message.id:
                    raise ProtocolViolation(f"reply to request {reply.re} while waiting for {message.id}", reply)
                if isinstance(reply, Error):
                    raise SimError(reply.code, reply.message, payload)
                if not isinstance(reply, expect):
                    raise ProtocolViolation(f"{message.type} answered with {reply.type}, expected "
                                            f"{expect.model_fields['type'].default}", reply)
                return reply

    def _read_loop(self) -> None:
        ws = self._ws
        reason: SimError = SimConnectionClosed()
        try:
            for raw in ws:
                try:
                    msg = parse_sim(raw)
                except ValidationError as err:
                    reason = ProtocolViolation(f"invalid message from the simulator: {err}", raw)
                    log.error("%s", reason)
                    break
                if isinstance(msg, Observation):
                    with self._observed:
                        self._latest = msg
                        self._observation_count += 1
                        self._observed.notify_all()
                if getattr(msg, "re", None) is not None:
                    self._replies.put(msg)
                elif isinstance(msg, EventMessage):
                    self._push_event(Event.model_validate(msg.model_dump(exclude={"type"})))
                elif isinstance(msg, Error):
                    # unsolicited: a second client refused (the simulator closes), or a failure
                    reason = SimError(msg.code, msg.message)
                    self._replies.put(reason)
                elif not isinstance(msg, Observation):
                    log.warning("unexpected message without re: %s", msg.type)
        except ConnectionClosed as err:
            if not isinstance(reason, SimError) or reason.code == "connection_closed":
                reason = SimConnectionClosed(f"the connection closed ({err})")
        except Exception as err:    # noqa: BLE001 - a dead reader must not hang requests
            reason = SimConnectionClosed(f"reading failed: {err!r}")
        if self._closed_reason is None:
            self._closed_reason = reason
        self._replies.put(reason)
        with self._observed:
            self._observed.notify_all()

    def _push_event(self, event: Event) -> None:
        try:
            self._events.put_nowait(event)
        except queue.Full:                  # nobody reads them: keep the newest
            try:
                self._events.get_nowait()
            except queue.Empty:
                pass
            self._events.put_nowait(event)
