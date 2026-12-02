"""Scenario files: a map plus everything placed on it, as YAML.

This module is the one implementation of the scenario format. It lives in the
sim_protocol package so that clients without ROS (hackathon bots, training)
check a scenario exactly as the navigation stack does before sending it inline;
scripts/scenario.py re-exports it for the repository's scripts.

A scenario is one file in scenarios/ (or anywhere, given by path):

    description: A lap around the island.          # optional, free text
    map: landgraben                                 # name from maps/catalog.yaml
    boat: {east: 0, north: -38}                     # start, metres
    wind: {direction: 180, speed: 4}                # degrees it blows FROM, m/s
    buoys:                                          # optional
      - {east: -10, north: -30, color: orange}      # named colour ...
      - {east: 22, north: -22, color: [1, 0, 0]}    # ... or RGB in [0, 1]
    waypoints:                                      # via points, rounded in order
      - [27, -12]
      - {east: 27, north: 8}
    planner:                                        # optional
      grid_spacing: 6          # tacking-grid spacing, metres (default 10)
      max_leg_distance: 120    # longest leg, metres; 0 = from the map (default)
      planning_delay: 15       # seconds to wait for the first route (default 5)
    video:                                          # optional
      speedup: 4               # simulated seconds per video second (default 4)
      fps: 30                  # frames per second of video (default 30)
      enabled: true            # false: record the run, render no video
    course:                                         # optional: a race (see below)
      marks: {pin: [0, -60], boat: [0, -40], top: [10, 76]}
      sequence:
        - {start: [pin, boat], time: 20}
        - {round: top, side: port, via: [[50, 52]]}
        - {finish: [pin, boat]}
    sensors: navigator                              # optional: what the policy is given (sensors.py)
    chart: {land: true, marks: true}                # optional: what it knows beforehand
    instruction: Round the top mark to port.        # optional: the task in words

Positions are local (east, north) metres of the map, as scripts/render_maps.py
shows them. `load_scenario` checks the file's structure; `check_positions`
checks that the boat, buoys, via points, course marks and course via points
are on water.

A course states the racing rules: what counts as passing each element is
defined in scenarios/README.md ("Course"), and matches the Unity game's
RaceManager. `waypoints` stay what the current navigation stack sails; the
course is what a race is judged by. The loader checks the course is
well-formed (names, order, sides, and that every line is crossed at an angle);
it does not judge a race.
"""

import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from sim_protocol.sensors import FULL, SensorProfile, SensorsError, profile_from_scenario


def _find_repo() -> Path | None:
    """The sailboat-simulator checkout this package sits in, if it does (src/sim_protocol/sim_protocol)."""
    root = Path(__file__).resolve().parents[3]
    return root if (root / "maps" / "catalog.yaml").is_file() else None


#: The repository root when the package is used from (or installed editable
#: from) a checkout; None when installed on its own.
REPO = _find_repo()
#: Where scenario names are looked up: the repository's scenarios/, else ./scenarios.
SCENARIOS_DIR = REPO / "scenarios" if REPO else Path("scenarios")

#: Buoy colours by name. Named colours keep scenario files readable, and give
#: language tasks ("go to the green buoy") a name to refer to.
COLORS = {
    "orange": (1.0, 0.5, 0.0),
    "red": (1.0, 0.0, 0.0),
    "green": (0.0, 0.8, 0.0),
    "yellow": (1.0, 1.0, 0.0),
    "blue": (0.0, 0.0, 1.0),
    "white": (1.0, 1.0, 1.0),
    "black": (0.1, 0.1, 0.1),
}
DEFAULT_COLOR = "orange"

DEFAULT_GRID_SPACING = 10.0
DEFAULT_MAX_LEG_DISTANCE = 0.0
DEFAULT_PLANNING_DELAY = 5.0
DEFAULT_VIDEO_SPEEDUP = 4.0
DEFAULT_VIDEO_FPS = 30.0

#: The planner's shore clearance (graph_route_planner parameters.yaml margin).
#: A via point closer to land than this cannot be reached exactly.
PLANNER_MARGIN = 2.0

#: How far onto land (metres) a position may lie before it counts as on land.
#: A buoy placed exactly on a coastline vertex is on the boundary, which
#: floating point decides either way; that is not a mistake worth refusing.
LAND_TOLERANCE = 0.5

#: RaceManager.roundingRadius in the Unity game: how far from a mark a crossing
#: of its rounding ray still counts (m).
DEFAULT_ROUNDING_RADIUS = 250.0
#: Shortest start, finish or gate line, and shortest leg between two course
#: elements (m). Below this the crossing direction is not well defined.
MIN_LINE_LENGTH = 1.0
MIN_LEG_LENGTH = 1.0
#: Smallest angle (degrees) between a line and the leg that crosses it. A leg
#: that runs along its line makes "crossed in the course direction" ambiguous.
MIN_CROSSING_ANGLE = 10.0

COURSE_KINDS = ("start", "round", "gate", "finish")
#: Mark names: a letter, then letters, digits, _ or -. Plain words survive a
#: round trip through YAML and JSON and read well in events ("rounded top").
MARK_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
SIDES = ("port", "starboard")

_TOP_KEYS = {"description", "map", "boat", "wind", "buoys", "waypoints", "planner", "video",
             "course", "sensors", "chart", "instruction"}
_COURSE_KEYS = {"marks", "sequence", "rounding_radius"}
#: Keys allowed next to each kind of course element.
_ELEMENT_KEYS = {"start": {"time"}, "round": {"side", "via"}, "gate": {"via"},
                 "finish": {"via"}}
_PLANNER_KEYS = {"grid_spacing", "max_leg_distance", "planning_delay"}
_VIDEO_KEYS = {"speedup", "fps", "enabled"}


class ScenarioError(ValueError):
    """A scenario file that cannot be used, with a message saying why."""


@dataclass
class Buoy:
    east: float
    north: float
    rgb: tuple[float, float, float]
    color: str | None = None      # the colour's name, if it was given by name


@dataclass
class CourseElement:
    """One thing to pass, in course order.

    kind: "start" | "round" | "gate" | "finish".
    marks: the mark to round, or the two ends of a line or gate (mark names).
    side: for "round", the side the mark is left on: "port" (the boat turns
        counter-clockwise round it, seen from above) or "starboard" (clockwise).
    via: soft points to sail through on the way to this element. Planner hints
        only: the rules never look at them.
    """
    kind: str
    marks: tuple[str, ...]
    side: str | None = None
    via: list[tuple[float, float]] = field(default_factory=list)

    @property
    def is_line(self) -> bool:
        return self.kind != "round"


@dataclass
class Course:
    """A race: named marks and the elements to pass, start first, finish last."""
    marks: dict[str, tuple[float, float]]
    sequence: list[CourseElement]
    start_time: float = 0.0       # sim seconds after reset at which the start gun fires
    rounding_radius: float = DEFAULT_ROUNDING_RADIUS

    def point(self, i: int) -> tuple[float, float]:
        """Element i's position: the mark, or the middle of the line or gate."""
        ends = [self.marks[m] for m in self.sequence[i].marks]
        return (sum(e[0] for e in ends) / len(ends), sum(e[1] for e in ends) / len(ends))

    def leg_directions(self, i: int) -> tuple[tuple[float, float], tuple[float, float]]:
        """Unit directions of the legs into and out of element i.

        Legs run between element points (marks, line middles), never via
        points. Before the start the leg comes from the south, after the
        finish it goes on north: RaceManager's convention.
        """
        n = len(self.sequence)
        here = self.point(i)
        prev = self.point(i - 1) if i > 0 else (here[0], here[1] - 1.0)
        nxt = self.point(i + 1) if i < n - 1 else (here[0], here[1] + 1.0)
        return _unit(here[0] - prev[0], here[1] - prev[1]), _unit(nxt[0] - here[0], nxt[1] - here[1])

    def mark(self, name: str) -> tuple[float, float]:
        """A mark's position."""
        return self.marks[name]

    def ends(self, i: int) -> tuple[tuple[float, float], ...]:
        """Element i's mark positions: one for a round, the two ends of a line or gate."""
        return tuple(self.marks[m] for m in self.sequence[i].marks)

    def rounding_ray(self, i: int) -> tuple[float, float]:
        """Unit direction of element i's rounding ray (a round): from the mark to the outside of the turn.

        Along (leg in − leg out); when the course runs straight past the mark,
        to the side the boat passes on (scenarios/README.md, "Rounding").
        """
        element = self.sequence[i]
        if element.kind != "round":
            raise ValueError(f"course element {i} is a {element.kind}, not a round")
        into, out = self.leg_directions(i)
        dx, dy = into[0] - out[0], into[1] - out[1]
        if math.hypot(dx, dy) >= 0.1:
            return _unit(dx, dy)
        # straight past: right of the leg in for port, left of it for starboard
        return (into[1], -into[0]) if element.side == "port" else (-into[1], into[0])


def _unit(x: float, y: float) -> tuple[float, float]:
    length = math.hypot(x, y)
    return (x / length, y / length) if length > 0 else (0.0, 0.0)


@dataclass
class Scenario:
    name: str
    map: str
    boat: tuple[float, float]
    wind_direction: float         # degrees the wind blows FROM, 0 = north
    wind_speed: float             # m/s
    waypoints: list[tuple[float, float]]
    buoys: list[Buoy] = field(default_factory=list)
    description: str = ""
    grid_spacing: float = DEFAULT_GRID_SPACING
    max_leg_distance: float = DEFAULT_MAX_LEG_DISTANCE
    planning_delay: float = DEFAULT_PLANNING_DELAY
    video_speedup: float = DEFAULT_VIDEO_SPEEDUP
    video_fps: float = DEFAULT_VIDEO_FPS
    video_enabled: bool = True
    course: Course | None = None
    path: Path | None = None
    #: What the policy is given (sensors, chart, instruction); full when the file says nothing.
    sensor_profile: SensorProfile = FULL


def list_scenarios(directory: Path = SCENARIOS_DIR) -> list[str]:
    """Names of the scenario files in a directory."""
    return sorted(p.stem for p in Path(directory).glob("*.yaml"))


def resolve_scenario(spec: str, directory: Path = SCENARIOS_DIR) -> Path:
    """The file a scenario name or path refers to."""
    path = Path(spec)
    if path.is_file():
        return path
    candidate = Path(directory) / f"{spec}.yaml"
    if candidate.is_file():
        return candidate
    known = ", ".join(list_scenarios(directory)) or "none"
    raise ScenarioError(f"No scenario '{spec}' (known: {known}), nor a YAML file of that name.")


def _number(value, where: str, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ScenarioError(f"{where}: expected a number, got {value!r}")
    if (lo is not None and value < lo) or (hi is not None and value > hi):
        raise ScenarioError(f"{where}: {value} is outside [{lo}, {hi}]")
    return float(value)


def _position(value, where: str) -> tuple[float, float]:
    """[east, north] or {east: .., north: ..}."""
    if isinstance(value, dict):
        extra = set(value) - {"east", "north"}
        if extra or not {"east", "north"} <= set(value):
            raise ScenarioError(f"{where}: expected {{east, north}}, got keys {sorted(value)}")
        east, north = value["east"], value["north"]
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        east, north = value
    else:
        raise ScenarioError(f"{where}: expected [east, north] or {{east, north}}, got {value!r}")
    return _number(east, f"{where} east"), _number(north, f"{where} north")


def _buoy(value, where: str) -> Buoy:
    if not isinstance(value, dict):
        raise ScenarioError(f"{where}: expected {{east, north, color}}, got {value!r}")
    extra = set(value) - {"east", "north", "color"}
    if extra:
        raise ScenarioError(f"{where}: unknown key(s) {sorted(extra)}")
    east, north = _position({k: value.get(k) for k in ("east", "north")}, where)
    color = value.get("color", DEFAULT_COLOR)
    if isinstance(color, str):
        if color.lower() not in COLORS:
            raise ScenarioError(f"{where}: unknown colour '{color}' "
                                f"(known: {', '.join(COLORS)}, or [r, g, b])")
        return Buoy(east, north, COLORS[color.lower()], color.lower())
    if isinstance(color, (list, tuple)) and len(color) == 3:
        rgb = tuple(_number(c, f"{where} color", 0.0, 1.0) for c in color)
        name = next((n for n, c in COLORS.items() if c == rgb), None)
        return Buoy(east, north, rgb, name)
    raise ScenarioError(f"{where}: color must be a name or [r, g, b], got {color!r}")


def _mark_names(value, where: str, count: int) -> tuple[str, ...]:
    """One mark name (count 1) or a list of two (count 2)."""
    names = [value] if count == 1 else value
    if count == 2 and not (isinstance(value, list) and len(value) == 2):
        raise ScenarioError(f"{where}: expected two mark names [a, b], got {value!r}")
    for name in names:
        if not isinstance(name, str) or not name:
            raise ScenarioError(f"{where}: expected a mark name, got {name!r}")
    if count == 2 and names[0] == names[1]:
        raise ScenarioError(f"{where}: a line needs two different marks, got {names[0]!r} twice")
    return tuple(names)


def _course_element(value, where: str) -> tuple[CourseElement, float | None]:
    """One sequence entry, e.g. {round: top, side: port}; and the start time, if any."""
    if not isinstance(value, dict):
        raise ScenarioError(f"{where}: expected a mapping such as {{round: <mark>, side: port}}, "
                            f"got {value!r}")
    kinds = [k for k in COURSE_KINDS if k in value]
    if len(kinds) != 1:
        raise ScenarioError(f"{where}: expected exactly one of {', '.join(COURSE_KINDS)}, "
                            f"got keys {sorted(map(str, value))}")
    kind = kinds[0]
    where = f"{where} ({kind})"
    extra = set(value) - {kind} - _ELEMENT_KEYS[kind]
    if extra:
        allowed = ", ".join(sorted(_ELEMENT_KEYS[kind])) or "nothing else"
        raise ScenarioError(f"{where}: unknown key(s) {sorted(map(str, extra))} (allowed: {allowed})")

    marks = _mark_names(value[kind], where, 1 if kind == "round" else 2)
    side = None
    if kind == "round":
        side = value.get("side")
        if side not in SIDES:
            raise ScenarioError(f"{where}: side must be port or starboard, got {side!r}")
    via = value.get("via") or []
    if not isinstance(via, list):
        raise ScenarioError(f"{where}: via must be a list of [east, north]")
    via = [_position(v, f"{where} via {j + 1}") for j, v in enumerate(via)]
    time = _number(value["time"], f"{where} time", 0.0) if "time" in value else None
    return CourseElement(kind, marks, side, via), time


def _course(value) -> Course:
    """The `course:` section: marks, sequence, rounding_radius."""
    if not isinstance(value, dict):
        raise ScenarioError("course: expected a mapping with marks and sequence")
    extra = set(value) - _COURSE_KEYS
    if extra:
        raise ScenarioError(f"course: unknown key(s) {sorted(map(str, extra))} "
                            f"(allowed: {', '.join(sorted(_COURSE_KEYS))})")
    missing = {"marks", "sequence"} - set(value)
    if missing:
        raise ScenarioError(f"course: missing required key(s) {sorted(missing)}")

    raw_marks = value["marks"]
    if not isinstance(raw_marks, dict) or not raw_marks:
        raise ScenarioError("course marks: expected a mapping of name: [east, north]")
    marks = {}
    for name, pos in raw_marks.items():
        if not isinstance(name, str) or not MARK_NAME.fullmatch(name):
            raise ScenarioError(f"course marks: {name!r} is not a mark name (a letter, then "
                                f"letters, digits, _ or -)")
        marks[name] = _position(pos, f"course mark {name}")

    raw_sequence = value["sequence"]
    if not isinstance(raw_sequence, list) or len(raw_sequence) < 2:
        raise ScenarioError("course sequence: expected a list from a start to a finish")
    sequence, start_time = [], 0.0
    for i, raw in enumerate(raw_sequence):
        element, time = _course_element(raw, f"course element {i + 1}")
        if time is not None:
            start_time = time
        for name in element.marks:
            if name not in marks:
                raise ScenarioError(f"course element {i + 1} ({element.kind}): no mark {name!r} "
                                    f"(marks: {', '.join(marks)})")
        sequence.append(element)

    n = len(sequence)
    for i, element in enumerate(sequence):
        expected = "start" if i == 0 else "finish" if i == n - 1 else None
        if expected and element.kind != expected:
            raise ScenarioError(f"course element {i + 1}: the course must "
                                f"{'begin' if i == 0 else 'end'} with a {expected}, "
                                f"got {element.kind}")
        if not expected and element.kind in ("start", "finish"):
            raise ScenarioError(f"course element {i + 1}: a {element.kind} may only come "
                                f"{'first' if element.kind == 'start' else 'last'}")
    if sequence[0].via:
        raise ScenarioError("course element 1 (start): via points lead to an element; "
                            "the start has none")

    radius = _number(value.get("rounding_radius", DEFAULT_ROUNDING_RADIUS),
                     "course rounding_radius", 0.0)
    if radius <= 0:
        raise ScenarioError(f"course rounding_radius: must be positive, got {radius:g}")
    course = Course(marks, sequence, start_time, radius)
    _check_course_geometry(course)
    return course


def _check_course_geometry(course: Course) -> None:
    """Lines long enough, legs long enough, every line crossed at an angle."""
    for i, element in enumerate(course.sequence):
        where = f"course element {i + 1} ({element.kind})"
        if i > 0:
            a, b = course.point(i - 1), course.point(i)
            if math.dist(a, b) < MIN_LEG_LENGTH:
                raise ScenarioError(f"{where}: lies on element {i} "
                                    f"({math.dist(a, b):.2f} m apart); there is no leg between them")
        if not element.is_line:
            continue
        a, b = (course.marks[m] for m in element.marks)
        length = math.dist(a, b)
        if length < MIN_LINE_LENGTH:
            raise ScenarioError(f"{where}: its ends are {length:.2f} m apart "
                                f"(at least {MIN_LINE_LENGTH:g} m)")
    for i, element in enumerate(course.sequence):
        if not element.is_line:
            continue
        a, b = (course.marks[m] for m in element.marks)
        line = _unit(b[0] - a[0], b[1] - a[1])
        into, out = course.leg_directions(i)
        leg = out if element.kind == "start" else into
        angle = math.degrees(math.asin(min(1.0, abs(line[0] * leg[1] - line[1] * leg[0]))))
        if angle < MIN_CROSSING_ANGLE:
            which = "next" if element.kind == "start" else "previous"
            raise ScenarioError(
                f"course element {i + 1} ({element.kind}): the leg to the {which} element "
                f"crosses the line at {angle:.0f}° (at least {MIN_CROSSING_ANGLE:g}°), "
                f"so the crossing direction is unclear; turn the line")


def load_scenario(spec: str, directory: Path = SCENARIOS_DIR) -> Scenario:
    """Read and validate a scenario by name (a file in scenarios/) or path.

    Raises:
        ScenarioError: With a message naming the file and the problem.
    """
    path = resolve_scenario(spec, directory)
    return parse_scenario(read_scenario_data(path), path.stem, path)


def read_scenario_data(path: Path) -> dict:
    """A scenario file's YAML as it is written (a dict), unchecked. Raises ScenarioError."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text())
    except yaml.YAMLError as err:
        raise ScenarioError(f"{path}: not valid YAML: {err}") from err
    if not isinstance(data, dict):
        raise ScenarioError(f"{path}: expected a mapping of scenario fields")
    return data


def parse_scenario(data: dict, name: str = "inline", path: Path | None = None) -> Scenario:
    """Validate scenario data (a scenario file's YAML as a dict, or the same sent as JSON).

    Raises:
        ScenarioError: With a message naming the file (or the name) and the problem.
    """
    label = str(path) if path is not None else name
    if not isinstance(data, dict):
        raise ScenarioError(f"{label}: expected a mapping of scenario fields")

    def fail(message: str):
        raise ScenarioError(f"{label}: {message}")

    try:
        extra = set(data) - _TOP_KEYS
        if extra:
            fail(f"unknown key(s) {sorted(extra)} (allowed: {', '.join(sorted(_TOP_KEYS))})")
        missing = {"map", "boat", "wind", "waypoints"} - set(data)
        if missing:
            fail(f"missing required key(s) {sorted(missing)}")

        if not isinstance(data["map"], str) or not data["map"]:
            fail(f"map: expected a map name, got {data['map']!r}")

        wind = data["wind"]
        if not isinstance(wind, dict) or set(wind) != {"direction", "speed"}:
            fail(f"wind: expected {{direction, speed}}, got {wind!r}")
        direction = _number(wind["direction"], "wind direction", 0.0, 360.0) % 360.0
        speed = _number(wind["speed"], "wind speed", 0.0, 25.0)

        waypoints = data["waypoints"]
        if not isinstance(waypoints, list) or not waypoints:
            fail("waypoints: expected a non-empty list of [east, north]")

        buoys = data.get("buoys") or []
        if not isinstance(buoys, list):
            fail("buoys: expected a list")

        planner = data.get("planner") or {}
        if not isinstance(planner, dict):
            fail("planner: expected a mapping")
        extra = set(planner) - _PLANNER_KEYS
        if extra:
            fail(f"planner: unknown key(s) {sorted(extra)} "
                 f"(allowed: {', '.join(sorted(_PLANNER_KEYS))})")

        video = data.get("video") or {}
        if not isinstance(video, dict):
            fail("video: expected a mapping")
        extra = set(video) - _VIDEO_KEYS
        if extra:
            fail(f"video: unknown key(s) {sorted(extra)} "
                 f"(allowed: {', '.join(sorted(_VIDEO_KEYS))})")
        enabled = video.get("enabled", True)
        if not isinstance(enabled, bool):
            fail(f"video enabled: expected true or false, got {enabled!r}")
        try:
            sensor_profile = profile_from_scenario(data)
        except SensorsError as err:
            fail(str(err))
        speedup = _number(video.get("speedup", DEFAULT_VIDEO_SPEEDUP), "video speedup")
        fps = _number(video.get("fps", DEFAULT_VIDEO_FPS), "video fps", 1.0, 120.0)
        if speedup <= 0:
            fail(f"video speedup: must be positive, got {speedup:g}")

        return Scenario(
            name=name,
            map=data["map"],
            boat=_position(data["boat"], "boat"),
            wind_direction=direction,
            wind_speed=speed,
            waypoints=[_position(w, f"waypoint {i + 1}") for i, w in enumerate(waypoints)],
            buoys=[_buoy(b, f"buoy {i + 1}") for i, b in enumerate(buoys)],
            description=str(data.get("description") or "").strip(),
            grid_spacing=_number(planner.get("grid_spacing", DEFAULT_GRID_SPACING),
                                 "planner grid_spacing", 0.5),
            max_leg_distance=_number(planner.get("max_leg_distance", DEFAULT_MAX_LEG_DISTANCE),
                                     "planner max_leg_distance", 0.0),
            planning_delay=_number(planner.get("planning_delay", DEFAULT_PLANNING_DELAY),
                                   "planner planning_delay", 0.0),
            video_speedup=speedup,
            video_fps=fps,
            video_enabled=enabled,
            course=_course(data["course"]) if "course" in data else None,
            path=path,
            sensor_profile=sensor_profile,
        )
    except ScenarioError as err:
        if str(err).startswith(label):
            raise
        raise ScenarioError(f"{label}: {err}") from None


def check_positions(scenario: Scenario, sail_map=None) -> tuple[list[str], list[str]]:
    """Check the boat, via points and buoys against the scenario's map.

    Args:
        scenario: A loaded scenario.
        sail_map: The map, if already loaded; otherwise it is loaded by name.

    Returns:
        ``(errors, warnings)``: anything more than LAND_TOLERANCE onto land is
        an error; a via point closer to land than the planner's margin is a
        warning, since the planner can only get near it.
    """
    from shapely.geometry import Point

    if sail_map is None:
        sail_map = load_scenario_map(scenario)
    water = sail_map.water
    errors, warnings = [], []

    def where(x, y):
        return f"({x:g}, {y:g})"

    def on_land(x, y) -> float:
        """How far onto land a point is (0 on water); errors past the tolerance."""
        return 0.0 if water.contains(Point(x, y)) else water.distance(Point(x, y))

    def report(what: str, x: float, y: float) -> None:
        depth = on_land(x, y)
        if depth > LAND_TOLERANCE:
            errors.append(f"{what} {where(x, y)} is on land, {depth:.1f} m from water")

    report("boat start", *scenario.boat)
    for i, (x, y) in enumerate(scenario.waypoints, 1):
        report(f"waypoint {i}", x, y)
        if on_land(x, y) <= LAND_TOLERANCE and water.boundary.distance(Point(x, y)) < PLANNER_MARGIN:
            warnings.append(f"waypoint {i} {where(x, y)} is within {PLANNER_MARGIN:g} m "
                            f"of land; the planner can only get close to it")
    for i, b in enumerate(scenario.buoys, 1):
        report(f"buoy {i}", b.east, b.north)
    if scenario.course:
        for name, (x, y) in scenario.course.marks.items():
            report(f"course mark {name}", x, y)
        for i, element in enumerate(scenario.course.sequence, 1):
            for j, (x, y) in enumerate(element.via, 1):
                report(f"course element {i} via {j}", x, y)
    return errors, warnings


def _map_loader():
    """graph_route_planner.map_loader: installed, sourced, or from the source tree. Raises ImportError."""
    try:
        from graph_route_planner import map_loader
    except ImportError:     # not sourced: use the source tree
        if REPO is None:
            raise
        sys.path.insert(0, str(REPO / "src" / "graph_route_planner"))
        from graph_route_planner import map_loader
    return map_loader


def load_scenario_map(scenario: Scenario):
    """The scenario's map, loaded exactly as the simulation and planner load it."""
    return _map_loader().load_map(scenario.map)


def local_maps() -> set[str] | None:
    """Names of the maps known here (maps/catalog.yaml), or None when the map code is not available.

    The map code needs this repository's graph_route_planner and shapely; a
    client installed without them cannot check positions, only structure.
    """
    try:
        map_loader = _map_loader()
        return set(map_loader.load_catalog())
    except Exception:       # noqa: BLE001 - no repo, no shapely, no catalog: nothing known
        return None


def parse_course(value) -> Course:
    """A course section (scenario format, or `loaded.course`) as a checked Course. Raises ScenarioError."""
    return _course(value)


def _fmt(value: float) -> str:
    """A coordinate rounded to 0.1 m, without trailing zeros."""
    return f"{round(value, 1):g}"


def scenario_to_yaml(scenario: Scenario) -> str:
    """The scenario as YAML, in the same style as the hand-written files.

    Inline comments of a file that was loaded are not kept; the description is.
    """
    lines = []
    if scenario.description:
        lines.append("description: >")
        words, line = scenario.description.split(), "  "
        for word in words:
            if len(line) + len(word) > 78 and line.strip():
                lines.append(line.rstrip())
                line = "  "
            line += word + " "
        lines.append(line.rstrip())
    lines.append(f"map: {scenario.map}")
    lines.append(f"boat: {{east: {_fmt(scenario.boat[0])}, north: {_fmt(scenario.boat[1])}}}")
    lines.append(f"wind: {{direction: {round(scenario.wind_direction, 1):g}, "
                 f"speed: {round(scenario.wind_speed, 1):g}}}")
    if scenario.buoys:
        lines.append("buoys:")
        for b in scenario.buoys:
            color = b.color or "[" + ", ".join(f"{c:g}" for c in b.rgb) + "]"
            lines.append(f"  - {{east: {_fmt(b.east)}, north: {_fmt(b.north)}, color: {color}}}")
    lines.append("waypoints:")
    for x, y in scenario.waypoints:
        lines.append(f"  - [{_fmt(x)}, {_fmt(y)}]")
    planner = []
    if scenario.grid_spacing != DEFAULT_GRID_SPACING:
        planner.append(f"  grid_spacing: {scenario.grid_spacing:g}")
    if scenario.max_leg_distance != DEFAULT_MAX_LEG_DISTANCE:
        planner.append(f"  max_leg_distance: {scenario.max_leg_distance:g}")
    if scenario.planning_delay != DEFAULT_PLANNING_DELAY:
        planner.append(f"  planning_delay: {scenario.planning_delay:g}")
    if planner:
        lines += ["planner:", *planner]
    # Always written, defaults included: how a scenario is rendered is worth
    # seeing in its file, and dropping default values would silently drop a
    # setting someone wrote down on purpose.
    lines += ["video:",
              f"  speedup: {scenario.video_speedup:g}",
              f"  fps: {scenario.video_fps:g}"]
    if not scenario.video_enabled:
        lines.append("  enabled: false")
    if scenario.course:
        lines += _course_lines(scenario.course)
    lines += _profile_lines(scenario.sensor_profile)
    return "\n".join(lines) + "\n"


def _profile_lines(profile: SensorProfile) -> list[str]:
    """sensors, chart, instruction as the file writes them; nothing for full without an instruction."""
    import json

    data = profile.to_data()
    lines = []
    if isinstance(data.get("sensors"), str):
        lines.append(f"sensors: {data['sensors']}")
    elif "sensors" in data:
        lines.append("sensors: [" + ", ".join(data["sensors"]) + "]")
    if "chart" in data:
        lines.append("chart: {" + ", ".join(f"{k}: {str(v).lower()}" for k, v in data["chart"].items()) + "}")
    if "instruction" in data:
        lines.append(f"instruction: {json.dumps(data['instruction'], ensure_ascii=False)}")
    return lines


def _course_lines(course: Course) -> list[str]:
    def pos(p):
        return f"[{_fmt(p[0])}, {_fmt(p[1])}]"

    lines = ["course:"]
    if course.rounding_radius != DEFAULT_ROUNDING_RADIUS:
        lines.append(f"  rounding_radius: {course.rounding_radius:g}")
    lines.append("  marks:")
    lines += [f"    {name}: {pos(p)}" for name, p in course.marks.items()]
    lines.append("  sequence:")
    for element in course.sequence:
        names = element.marks[0] if element.kind == "round" else "[" + ", ".join(element.marks) + "]"
        parts = [f"{element.kind}: {names}"]
        if element.kind == "round":
            parts.append(f"side: {element.side}")
        if element.kind == "start":
            parts.append(f"time: {course.start_time:g}")
        if element.via:
            parts.append("via: [" + ", ".join(pos(v) for v in element.via) + "]")
        lines.append("    - {" + ", ".join(parts) + "}")
    return lines


def save_scenario(scenario: Scenario, path: Path) -> Path:
    """Write a scenario file; it loads back to the same scenario (to 0.1 m)."""
    path = Path(path)
    if not scenario.waypoints:
        raise ScenarioError("a scenario needs at least one waypoint")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(scenario_to_yaml(scenario))
    return path
