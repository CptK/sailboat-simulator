"""The simulator protocol's messages as pydantic models (docs/sim_protocol.md).

    from sim_protocol import parse_client, parse_sim, Step, Action

    request = parse_client({"type": "step", "id": 4, "seconds": 0.1})
    reply = Step(id=4, seconds=0.1, boats={"blue": Action(rudder=5)}).model_dump_json(exclude_none=True)

`parse_client` reads what a client sends (for simulators), `parse_sim` what a
simulator sends (for clients). Both check types, ranges and the `type`; fields
they do not know are dropped, as the spec says a receiver ignores them.
JSON Schema, for code in other languages (the Unity server):
``CLIENT_MESSAGE.json_schema()``, ``SIM_MESSAGE.json_schema()``.

Units and signs are the spec's: metres east/north, compass degrees (0 = north,
clockwise), rudder + = turn right, sail = maximum boom angle.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter

__all__ = [
    "PROTOCOL_VERSION", "Action", "ApparentWind", "BoatSpec", "BoatState", "Buoy", "Event", "Hazard", "RaceState",
    "BoatLimits", "LandGrid", "LoadedBoat", "StartPose", "Vector", "Wind",
    "Hello", "Load", "Reset", "Act", "Step", "Observe", "Render", "ClientMessage",
    "SimHello", "Loaded", "Ok", "Observation", "EventMessage", "Image", "Error", "SimMessage",
    "CLIENT_MESSAGE", "SIM_MESSAGE", "parse_client", "parse_sim", "version_compatible",
]

PROTOCOL_VERSION = "0.2"

BoatId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")]
Mode = Literal["lockstep", "realtime"]
Camera = Literal["onboard", "chase", "chart"]
ImageFormat = Literal["jpeg", "png"]
Degrees360 = Annotated[float, Field(ge=0, le=360)]
Controller = Literal["external", "builtin", "human"]
ColorName = Literal["orange", "red", "green", "yellow", "blue", "white", "black"]   # scripts/scenario.py COLORS
Unit = Annotated[float, Field(ge=0, le=1)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="ignore")


# ── pieces ──────────────────────────────────────────────────────────────────

class Vector(_Model):
    east: float
    north: float


class Wind(_Model):
    direction: Degrees360                 # deg, blowing FROM, compass
    speed: float = Field(ge=0)            # m/s


class ApparentWind(_Model):
    angle: float = Field(ge=-180, le=180)  # deg relative to the bow, + = from starboard
    speed: float = Field(ge=0)


class StartPose(_Model):
    east: float
    north: float
    heading: Degrees360


class BoatSpec(_Model):
    id: BoatId
    start: StartPose | None = None
    # human: a person at the simulator sails it (real time only; the simulator
    # refuses it in lockstep)
    controller: Controller = "external"


class Buoy(_Model):
    """A buoy in the world that is not a course mark: an obstacle (scenario buoy form, plus a radius)."""
    east: float
    north: float
    color: ColorName | tuple[Unit, Unit, Unit]    # as in a scenario file: a colour name or [r, g, b]
    radius: float = Field(gt=0)                   # m, how far from (east, north) the buoy reaches


class Hazard(_Model):
    """A static hazard in the world (`loaded.hazards`): a rock spire, a barrel; things that move are not listed."""
    kind: str                                     # "rock", "barrel" (as a collision event's `other` names it)
    east: float
    north: float
    radius: float = Field(gt=0)                   # m, how far from (east, north) it reaches at the waterline


class BoatLimits(_Model):
    """What a boat can do; commands beyond it saturate there."""
    rudder_max: float = Field(gt=0, le=45)               # deg, either way
    boom_range: tuple[float, float]                      # deg, of the maximum boom angle
    rudder_rate: float = Field(gt=0)                     # deg/s
    sheet_rate: float = Field(gt=0)                      # deg/s, of the maximum boom angle


class LoadedBoat(_Model):
    id: BoatId
    controller: Controller
    profile: str                          # physics profile, e.g. "realistic", "arcade"
    limits: BoatLimits


class Action(_Model):
    rudder: float | None = Field(None, ge=-45, le=45)   # deg, + = turn right
    sail: float | None = Field(None, ge=0, le=90)       # deg, maximum boom angle


class RaceState(_Model):
    next: int = Field(ge=0)               # course element to pass next, 0 = start; length of the sequence once finished
    ocs: bool
    finished: bool
    passed: list[float | None]            # race clock per element, null until passed
    mark_touches: int = Field(ge=0)


class BoatState(_Model):
    east: float
    north: float
    heading: Degrees360
    speed: float
    velocity: Vector
    yaw_rate: float                       # deg/s, + = clockwise
    heel: float | None                    # deg, + = starboard down
    rudder: float                         # deg, actual
    sail: float                           # deg, maximum boom angle in force
    boom: float | None                    # deg, + = to starboard
    wind: Wind                            # true wind at the boat
    apparent_wind: ApparentWind
    depth: float | None                   # m below mean water level
    aground: bool
    collision: bool
    capsized: bool
    race: RaceState | None


EventKind = Literal["gun", "started", "ocs", "ocs_cleared", "rounded", "gate", "finished",
                    "mark_touched", "aground", "afloat", "collision", "capsized", "righted"]


class Event(_Model):
    time: float
    kind: EventKind
    boat: BoatId | None
    element: int | None = None
    mark: str | None = None
    other: str | None = None


ErrorCode = Literal["version_mismatch", "bad_request", "unknown_type", "not_ready",
                    "unknown_scenario", "unknown_map", "invalid_scenario", "unknown_boat",
                    "wrong_mode", "unsupported", "internal"]


# ── client → simulator ──────────────────────────────────────────────────────

class _Request(_Model):
    id: int


class Hello(_Request):
    type: Literal["hello"] = "hello"
    protocol: str                         # required: the version the client speaks, e.g. PROTOCOL_VERSION
    client: str
    mode: Mode
    realtime_factor: float = Field(1.0, gt=0)
    observe_hz: float = Field(0.0, ge=0)


class Load(_Request):
    type: Literal["load"] = "load"
    scenario: str | dict[str, Any]        # a name, or the scenario YAML as JSON
    name: str | None = Field(None, min_length=1)   # an inline scenario's name, echoed in loaded.scenario
    seed: int = 0
    boats: list[BoatSpec] | None = None
    options: dict[str, Any] = Field(default_factory=dict)


class Reset(_Request):
    type: Literal["reset"] = "reset"
    seed: int | None = None


class Act(_Request):
    type: Literal["act"] = "act"
    boats: dict[BoatId, Action]


class Step(_Request):
    type: Literal["step"] = "step"
    seconds: float = Field(gt=0)
    boats: dict[BoatId, Action] = Field(default_factory=dict)


class Observe(_Request):
    type: Literal["observe"] = "observe"


class Render(_Request):
    type: Literal["render"] = "render"
    boat: BoatId
    camera: Camera
    width: int = Field(224, gt=0)
    height: int = Field(224, gt=0)
    format: ImageFormat = "jpeg"


ClientMessage = Annotated[Union[Hello, Load, Reset, Act, Step, Observe, Render],
                          Field(discriminator="type")]


# ── simulator → client ──────────────────────────────────────────────────────

class SimHello(_Model):
    type: Literal["hello"] = "hello"
    re: int
    protocol: str = PROTOCOL_VERSION
    simulator: str
    simulator_version: str
    mode: Mode
    tick: float = Field(gt=0)             # s, physics timestep
    cameras: list[str]
    options: list[str]
    max_boats: int = Field(ge=1)


class LandGrid(_Model):
    """Where the boat cannot sail, as a grid round the course (`loaded.land`).

    Cell (row i, column j) covers east [east + j*cell, east + (j+1)*cell] and
    north [north + i*cell, north + (i+1)*cell]; `mask[i][j]` is "1" where the
    water at the cell's centre is shallower than `depth` (land included), "0"
    where it is deeper. Rows run south to north. Outside the grid: unknown.
    `sim_protocol.land` turns it into polygons.
    """
    east: float                           # m, west edge of the grid
    north: float                          # m, south edge of the grid
    cell: float = Field(gt=0)             # m per cell
    cols: int = Field(ge=1)
    rows: int = Field(ge=1)
    depth: float                          # m, shallower than this is marked
    mask: list[str]                       # rows strings of cols characters, "0" or "1"


class Loaded(_Model):
    type: Literal["loaded"] = "loaded"
    re: int
    scenario: str
    map: str
    boats: list[LoadedBoat]
    course: dict[str, Any] | None         # as in the scenario file (scenarios/README.md); marks: those the sequence uses
    start_time: float | None              # s after reset of the start gun
    buoys: list[Buoy]                     # every other buoy in the world (obstacles), may be empty
    land: LandGrid | None = None          # land and shallows round the course; None if not sent
    hazards: list[Hazard] | None = None   # static hazards (rocks, barrels); [] with hazards off, None if not sent


class Ok(_Model):
    type: Literal["ok"] = "ok"
    re: int


class Observation(_Model):
    type: Literal["observe"] = "observe"
    re: int | None = None                 # none when sent on its own (real time)
    time: float
    race_clock: float | None
    wind: Wind
    boats: dict[BoatId, BoatState]
    events: list[Event] = Field(default_factory=list)


class EventMessage(Event):
    type: Literal["event"] = "event"


class Image(_Model):
    type: Literal["render"] = "render"
    re: int
    time: float
    boat: BoatId
    camera: Camera
    width: int
    height: int
    format: ImageFormat
    data: str                             # base64 of the image file


class Error(_Model):
    type: Literal["error"] = "error"
    re: int | None = None
    code: ErrorCode
    message: str


SimMessage = Annotated[Union[SimHello, Loaded, Ok, Observation, EventMessage, Image, Error],
                       Field(discriminator="type")]

CLIENT_MESSAGE: TypeAdapter = TypeAdapter(ClientMessage)
SIM_MESSAGE: TypeAdapter = TypeAdapter(SimMessage)


def parse_client(data: dict | str | bytes):
    """A message from a client, as its model. Raises pydantic.ValidationError."""
    if isinstance(data, (str, bytes)):
        return CLIENT_MESSAGE.validate_json(data)
    return CLIENT_MESSAGE.validate_python(data)


def parse_sim(data: dict | str | bytes):
    """A message from a simulator, as its model. Raises pydantic.ValidationError."""
    if isinstance(data, (str, bytes)):
        return SIM_MESSAGE.validate_json(data)
    return SIM_MESSAGE.validate_python(data)


def version_compatible(client: str, simulator: str = PROTOCOL_VERSION) -> bool:
    """Whether a simulator speaking `simulator` accepts a client speaking `client`.

    Same major version; while the major version is 0, the same minor too.
    """
    try:
        c_major, c_minor = (int(x) for x in client.split("."))
        s_major, s_minor = (int(x) for x in simulator.split("."))
    except ValueError:
        return False
    if c_major != s_major:
        return False
    return c_minor == s_minor if s_major == 0 else c_minor <= s_minor
