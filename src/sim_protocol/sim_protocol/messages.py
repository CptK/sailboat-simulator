"""The simulator protocol's messages as pydantic models.

```python
from sim_protocol import Action, Step, parse_client, parse_sim

request = parse_client({"type": "step", "id": 4, "seconds": 0.1})          # a Step
text = Step(id=4, seconds=0.1, boats={"blue": Action(rudder=5)}).model_dump_json(exclude_none=True)
```

`parse_client` reads what a client sends (for simulators), `parse_sim` what a simulator sends
(for clients). Both check types, ranges and the `type`; fields they do not know are dropped, as
the spec says a receiver ignores them. For code in other languages (the Unity server) there is
JSON Schema: ``CLIENT_MESSAGE.json_schema()``, ``SIM_MESSAGE.json_schema()``.

Each model is one message, or a piece of one, with the spec's field names. Units and signs are
the spec's: metres east and north, compass degrees (0 = north, clockwise), wind as the direction
it blows from, rudder + = turn right, sail = the maximum boom angle.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter

__all__ = [
    "PROTOCOL_VERSION", "Action", "ApparentWind", "BoatSpec", "BoatState", "Buoy", "Event",
    "Hazard", "RaceState", "BoatLimits", "LandGrid", "LoadedBoat", "StartPose", "Vector", "Wind",
    "Hello", "Load", "Reset", "Act", "Step", "Observe", "Render", "ClientMessage",
    "SimHello", "Loaded", "Ok", "Observation", "EventMessage", "Image", "Error", "SimMessage",
    "CLIENT_MESSAGE", "SIM_MESSAGE", "parse_client", "parse_sim", "version_compatible",
]

PROTOCOL_VERSION = "0.2"
"""The protocol version these models describe and the client speaks."""

BoatId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")]
"""A boat's id: a letter, then letters, digits, _ or -."""
Mode = Literal["lockstep", "realtime"]
"""Lockstep: time advances only on `step`. Real time: the simulator runs on its own."""
Camera = Literal["onboard", "chase", "chart"]
"""The cameras a simulator may render."""
ImageFormat = Literal["jpeg", "png"]
"""Image file formats for `render`."""
Degrees360 = Annotated[float, Field(ge=0, le=360)]
"""Compass degrees, 0 to 360."""
Controller = Literal["external", "builtin", "human"]
"""Who sails a boat: the client, the simulator's own bot, or a person at the simulator."""
ColorName = Literal["orange", "red", "green", "yellow", "blue", "white", "black"]
"""The named buoy colours (sim_protocol.scenario.COLORS)."""
Unit = Annotated[float, Field(ge=0, le=1)]
"""A number from 0 to 1, e.g. a colour channel."""


class _Model(BaseModel):
    """Base of every model: unknown fields are ignored, as the spec says."""

    model_config = ConfigDict(extra="ignore")


# ── pieces ──────────────────────────────────────────────────────────────────

class Vector(_Model):
    """A horizontal vector, e.g. a velocity in m/s."""

    east: float
    """East component."""
    north: float
    """North component."""


class Wind(_Model):
    """A true wind."""

    direction: Degrees360
    """Where it blows from, compass degrees."""
    speed: float = Field(ge=0)
    """m/s."""


class ApparentWind(_Model):
    """The wind the moving boat feels."""

    angle: float = Field(ge=-180, le=180)
    """Degrees from the bow, + = from starboard."""
    speed: float = Field(ge=0)
    """m/s."""


class StartPose(_Model):
    """Where a boat starts."""

    east: float
    """Metres east."""
    north: float
    """Metres north."""
    heading: Degrees360
    """Compass degrees."""


class BoatSpec(_Model):
    """A boat to put in the session, in `load`."""

    id: BoatId
    """Its id, used in actions and observations."""
    start: StartPose | None = None
    """Where it starts; None: the scenario's next start slot."""
    controller: Controller = "external"
    """Who sails it. human: a person at the simulator (real time only; refused in lockstep)."""


class Buoy(_Model):
    """A buoy in the world that is not a course mark: an obstacle.

    The scenario's buoy form, plus a radius.
    """

    east: float
    """Metres east."""
    north: float
    """Metres north."""
    color: ColorName | tuple[Unit, Unit, Unit]
    """As in a scenario file: a colour name or [r, g, b]."""
    radius: float = Field(gt=0)
    """Metres: how far from (east, north) the buoy reaches."""


class Hazard(_Model):
    """A static hazard in the world (`loaded.hazards`): a rock spire, a barrel.

    Things that move (whales, motorboats) are not listed.
    """

    kind: str
    """"rock", "barrel": as a collision event's `other` names it."""
    east: float
    """Metres east."""
    north: float
    """Metres north."""
    radius: float = Field(gt=0)
    """Metres: how far from (east, north) it reaches at the waterline."""


class BoatLimits(_Model):
    """What a boat can do; commands beyond it saturate there."""

    rudder_max: float = Field(gt=0, le=45)
    """Degrees, either way."""
    boom_range: tuple[float, float]
    """Degrees: the lowest and highest maximum boom angle."""
    rudder_rate: float = Field(gt=0)
    """Degrees per second the rudder turns."""
    sheet_rate: float = Field(gt=0)
    """Degrees per second the maximum boom angle changes."""


class LoadedBoat(_Model):
    """A boat of the session, as `loaded` reports it."""

    id: BoatId
    """Its id."""
    controller: Controller
    """Who sails it."""
    profile: str
    """The physics profile, e.g. "realistic", "arcade"."""
    limits: BoatLimits
    """What it can do."""


class Action(_Model):
    """A command for one boat; a field left out (None) keeps its last value.

    After a reset every boat has rudder 0 and sail 45.
    """

    rudder: float | None = Field(None, ge=-45, le=45)
    """Degrees, + = turn right."""
    sail: float | None = Field(None, ge=0, le=90)
    """The maximum boom angle, degrees: 0 sheeted in, 90 fully out."""


class RaceState(_Model):
    """A boat's progress in the race."""

    next: int = Field(ge=0)
    """The course element to pass next, 0 = the start; the sequence's length once finished."""
    ocs: bool
    """Over the start line early (on course side)."""
    finished: bool
    """Whether it has finished."""
    passed: list[float | None]
    """Race clock at which each element was passed; None until it is."""
    mark_touches: int = Field(ge=0)
    """How often it touched a mark."""


class BoatState(_Model):
    """One boat in an observation."""

    east: float
    """Metres east."""
    north: float
    """Metres north."""
    heading: Degrees360
    """Compass degrees."""
    speed: float
    """m/s over ground."""
    velocity: Vector
    """m/s, east and north."""
    yaw_rate: float
    """Degrees per second, + = clockwise."""
    heel: float | None
    """Degrees, + = starboard down; None where not modelled."""
    rudder: float
    """Degrees, the actual angle."""
    sail: float
    """Degrees, the maximum boom angle in force."""
    boom: float | None
    """Degrees, + = to starboard; None where not modelled."""
    wind: Wind
    """The true wind at the boat, gusts and shifts included."""
    apparent_wind: ApparentWind
    """The wind the boat feels."""
    depth: float | None
    """Metres below mean water level; None where not modelled."""
    aground: bool
    """Touching the bottom or land."""
    collision: bool
    """Touching another boat, a mark, a buoy or a hazard."""
    capsized: bool
    """Capsized."""
    race: RaceState | None
    """Its progress; None without a course."""


EventKind = Literal["gun", "started", "ocs", "ocs_cleared", "rounded", "gate", "finished",
                    "mark_touched", "aground", "afloat", "collision", "capsized", "righted"]
"""What an event reports."""


class Event(_Model):
    """Something that happened, at a simulated time."""

    time: float
    """Simulated seconds since the reset."""
    kind: EventKind
    """What happened."""
    boat: BoatId | None
    """The boat it happened to; None for the gun."""
    element: int | None = None
    """The course element, for race events."""
    mark: str | None = None
    """The mark, for mark_touched."""
    other: str | None = None
    """What was hit, for collision: a boat id, "mark", "buoy", or an object kind the simulator
    names (Unity: "barrel", "motorboat", "whale", "rock", "object")."""


ErrorCode = Literal["version_mismatch", "bad_request", "unknown_type", "not_ready",
                    "unknown_scenario", "unknown_map", "invalid_scenario", "unknown_boat",
                    "wrong_mode", "unsupported", "internal"]
"""The protocol's error codes."""


# ── client → simulator ──────────────────────────────────────────────────────

class _Request(_Model):
    """A request: the simulator's answer carries its id as `re`."""

    id: int
    """Numbers the request; the client counts up."""


class Hello(_Request):
    """The first message: the protocol version and the mode."""

    type: Literal["hello"] = "hello"
    protocol: str
    """The version the client speaks, e.g. PROTOCOL_VERSION."""
    client: str
    """The client's name and version, for the simulator's logs."""
    mode: Mode
    """Lockstep or real time."""
    realtime_factor: float = Field(1.0, gt=0)
    """Real time: simulated seconds per wall second."""
    observe_hz: float = Field(0.0, ge=0)
    """Real time: how often the simulator sends `observe` on its own; 0 only when asked."""


class Load(_Request):
    """Load a scenario; a reset must follow."""

    type: Literal["load"] = "load"
    scenario: str | dict[str, Any]
    """A name the simulator knows, or a scenario file's YAML as JSON (inline)."""
    name: str | None = Field(None, min_length=1)
    """An inline scenario's name, echoed in loaded.scenario."""
    seed: int = 0
    """Weather seed: gusts, shifts, waves."""
    boats: list[BoatSpec] | None = None
    """The boats; None: one boat "boat" at the scenario's start."""
    options: dict[str, Any] = Field(default_factory=dict)
    """Simulator settings, e.g. {"hazards": false, "wave_height": 1.5}."""


class Reset(_Request):
    """Every boat to its start, the race cleared, time 0."""

    type: Literal["reset"] = "reset"
    seed: int | None = None
    """A new weather seed; None keeps the load's."""


class Act(_Request):
    """Set actions that hold until the next ones (useful in real time)."""

    type: Literal["act"] = "act"
    boats: dict[BoatId, Action]
    """Boat id to action."""


class Step(_Request):
    """Lockstep: apply the actions, then advance time."""

    type: Literal["step"] = "step"
    seconds: float = Field(gt=0)
    """Simulated seconds to advance (rounded to whole ticks)."""
    boats: dict[BoatId, Action] = Field(default_factory=dict)
    """Boat id to action."""


class Observe(_Request):
    """Ask for the current state, without advancing time."""

    type: Literal["observe"] = "observe"


class Render(_Request):
    """Ask for a camera image."""

    type: Literal["render"] = "render"
    boat: BoatId
    """The boat the camera belongs to."""
    camera: Camera
    """Which camera."""
    width: int = Field(224, gt=0)
    """Pixels."""
    height: int = Field(224, gt=0)
    """Pixels."""
    format: ImageFormat = "jpeg"
    """The image file format."""


ClientMessage = Annotated[Union[Hello, Load, Reset, Act, Step, Observe, Render],
                          Field(discriminator="type")]
"""Any message a client sends, told apart by `type`."""


# ── simulator → client ──────────────────────────────────────────────────────

class SimHello(_Model):
    """The simulator's answer to hello: what it is and what it can do."""

    type: Literal["hello"] = "hello"
    re: int
    """The id of the hello it answers."""
    protocol: str = PROTOCOL_VERSION
    """The version the simulator speaks."""
    simulator: str
    """Its name, e.g. "unity-sailboat", "mujoco"."""
    simulator_version: str
    """Its version."""
    mode: Mode
    """The mode of the session."""
    tick: float = Field(gt=0)
    """Seconds: the physics timestep; steps are rounded to whole ticks."""
    cameras: list[str]
    """The cameras it renders; empty when headless."""
    options: list[str]
    """The load options it understands."""
    max_boats: int = Field(ge=1)
    """How many boats a session may have."""


class LandGrid(_Model):
    """Where the boat cannot sail, as a grid round the course (`loaded.land`).

    Cell (row i, column j) covers east [east + j*cell, east + (j+1)*cell] and
    north [north + i*cell, north + (i+1)*cell]; `mask[i][j]` is "1" where the
    water at the cell's centre is shallower than `depth` (land included), "0"
    where it is deeper. Rows run south to north. Outside the grid: unknown.
    `sim_protocol.land` turns it into polygons.
    """

    east: float
    """Metres: the grid's west edge."""
    north: float
    """Metres: the grid's south edge."""
    cell: float = Field(gt=0)
    """Metres per cell."""
    cols: int = Field(ge=1)
    """Cells from west to east."""
    rows: int = Field(ge=1)
    """Cells from south to north."""
    depth: float
    """Metres: water shallower than this is marked."""
    mask: list[str]
    """rows strings of cols characters, "0" or "1"."""


class Loaded(_Model):
    """The answer to load: the world the scenario set up."""

    type: Literal["loaded"] = "loaded"
    re: int
    """The id of the load it answers."""
    scenario: str
    """The scenario's name."""
    map: str
    """The map's name."""
    boats: list[LoadedBoat]
    """Every boat of the session."""
    course: dict[str, Any] | None
    """The course as in a scenario file (scenarios/README.md), its marks only those the sequence
    uses; None without a course."""
    start_time: float | None
    """Simulated seconds after the reset at which the start gun fires; None without a course."""
    buoys: list[Buoy]
    """Every other buoy in the world (obstacles); may be empty."""
    land: LandGrid | None = None
    """Land and shallows round the course; None if not sent."""
    hazards: list[Hazard] | None = None
    """Static hazards (rocks, barrels); [] with hazards off, None if not sent."""


class Ok(_Model):
    """The answer to act: the request worked."""

    type: Literal["ok"] = "ok"
    re: int
    """The id of the request it answers."""


class Observation(_Model):
    """The state of the world: the answer to reset, step and observe, or sent on its own."""

    type: Literal["observe"] = "observe"
    re: int | None = None
    """The id of the request it answers; None when sent on its own (real time)."""
    time: float
    """Simulated seconds since the reset."""
    race_clock: float | None
    """Seconds since the gun, negative before it; None without a course."""
    wind: Wind
    """The mean wind (the forecast); each boat has the wind at the boat."""
    boats: dict[BoatId, BoatState]
    """Every boat's state."""
    events: list[Event] = Field(default_factory=list)
    """Lockstep: what happened since the previous observation; always empty in real time."""


class EventMessage(Event):
    """An event sent on its own, in real time."""

    type: Literal["event"] = "event"


class Image(_Model):
    """The answer to render: a camera image."""

    type: Literal["render"] = "render"
    re: int
    """The id of the render it answers."""
    time: float
    """Simulated seconds of the image."""
    boat: BoatId
    """The boat the camera belongs to."""
    camera: Camera
    """Which camera."""
    width: int
    """Pixels."""
    height: int
    """Pixels."""
    format: ImageFormat
    """The image file format."""
    data: str
    """The image file, base64."""


class Error(_Model):
    """A request failed and had no effect; without `re`, a second client was refused."""

    type: Literal["error"] = "error"
    re: int | None = None
    """The id of the request that failed; None when unsolicited."""
    code: ErrorCode
    """What went wrong."""
    message: str
    """Why, in words."""


SimMessage = Annotated[Union[SimHello, Loaded, Ok, Observation, EventMessage, Image, Error],
                       Field(discriminator="type")]
"""Any message a simulator sends, told apart by `type`."""

CLIENT_MESSAGE: TypeAdapter = TypeAdapter(ClientMessage)
"""Validates (and gives the JSON Schema of) what a client sends."""
SIM_MESSAGE: TypeAdapter = TypeAdapter(SimMessage)
"""Validates (and gives the JSON Schema of) what a simulator sends."""


def parse_client(data: dict | str | bytes) -> ClientMessage:
    """A message from a client, as its model.

    Args:
        data: The message, as JSON text or as a dict.

    Raises:
        pydantic.ValidationError: It is not a valid client message.
    """
    if isinstance(data, (str, bytes)):
        return CLIENT_MESSAGE.validate_json(data)
    return CLIENT_MESSAGE.validate_python(data)


def parse_sim(data: dict | str | bytes) -> SimMessage:
    """A message from a simulator, as its model.

    Args:
        data: The message, as JSON text or as a dict.

    Raises:
        pydantic.ValidationError: It is not a valid simulator message.
    """
    if isinstance(data, (str, bytes)):
        return SIM_MESSAGE.validate_json(data)
    return SIM_MESSAGE.validate_python(data)


def version_compatible(client: str, simulator: str = PROTOCOL_VERSION) -> bool:
    """Whether a simulator speaking `simulator` accepts a client speaking `client`.

    Same major version; while the major version is 0, the same minor too. A version that is not
    "major.minor" is not compatible.
    """
    try:
        c_major, c_minor = (int(x) for x in client.split("."))
        s_major, s_minor = (int(x) for x in simulator.split("."))
    except ValueError:
        return False
    if c_major != s_major:
        return False
    return c_minor == s_minor if s_major == 0 else c_minor <= s_minor
