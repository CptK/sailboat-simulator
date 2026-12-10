"""What a policy may know: its sensors, its chart, its instruction.

The simulator protocol is full-information: every boat's whole state, the
course, the land, the buoys. A scenario can limit what the *policy* (the bot,
the network, the ROS nodes above the sensors) is given, on two independent
axes, plus an optional task in words:

- **sensors**: measured live, every step (``gps``, ``compass``, ``wind``, ...);
- **chart**: known beforehand (``land``, ``marks``, ``buoys``, ``hazards``);
- **instruction**: a natural-language task, e.g. for a vision-language-action model.

The harness that holds the connection (SailEnv, protocol_bridge_node, a hackathon
runner) keeps the full state, judges the race and computes rewards from it,
and hands the policy only ``view(...)`` and ``chart(...)``.

```python
from sim_protocol.sensors import SensorProfile, view, chart

profile = SensorProfile.from_spec("navigator")       # or sim.sensor_profile after sim.load(file)
known = chart(sim.loaded, profile, "me")              # once, after load
seen = view(obs, profile, "me")                       # every step: a dict, the protocol's shape
```

`SENSORS` and `CHART` below are the one definition of which fields each item
unlocks; ROS (protocol_bridge_node), SailEnv and the docs follow them. The scenario keys are
described in scenarios/README.md ("Sensors and chart").
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["SENSORS", "CAMERAS", "CHART", "PRESETS", "FULL", "Sensor", "SensorProfile",
           "SensorsError", "view", "chart", "profile_from_scenario", "POLICY_KEYS"]

POLICY_KEYS = ("sensors", "chart", "instruction")
"""The scenario keys this module reads. A simulator ignores them; the Python client does not send
them."""


class SensorsError(ValueError):
    """A sensors, chart or instruction specification that cannot be used; the message says why."""


@dataclass(frozen=True)
class Sensor:
    """What one sensor unlocks in an observation."""

    boat: tuple[str, ...] = ()
    """Fields of the policy's own boat state (``observation.boats[me]``)."""
    top: tuple[str, ...] = ()
    """Fields of the observation itself."""
    events: tuple[str, ...] = ()
    """Event kinds about the policy's own boat (or about no boat, as the gun)."""
    text: str = ""
    """What it is, in words, for the docs."""


SENSORS: dict[str, Sensor] = {
    "gps": Sensor(boat=("east", "north", "velocity"),
                  text="position and velocity over ground"),
    "compass": Sensor(boat=("heading", "yaw_rate", "heel"),
                      text="heading, rate of turn and heel (a heading sensor with gyros)"),
    "speed": Sensor(boat=("speed",),
                    text="boat speed (the log; the simulators have no current, so through water "
                         "= over ground)"),
    "wind": Sensor(boat=("apparent_wind", "wind"), top=("wind",),
                   text="apparent wind (masthead unit), true wind at the boat as instruments "
                        "compute it, the mean wind (the forecast)"),
    "depth": Sensor(boat=("depth",), text="water depth under the boat (echo sounder)"),
    "contact": Sensor(boat=("aground", "collision", "capsized"),
                      events=("aground", "afloat", "collision", "capsized", "righted"),
                      text="what the crew feels: running aground, a collision, a capsize"),
    "rig": Sensor(boat=("rudder", "sail", "boom"),
                  text="the boat's own rudder angle, sail setting and boom angle"),
    "race": Sensor(boat=("race",), top=("race_clock",),
                   events=("gun", "started", "ocs", "ocs_cleared", "rounded", "gate", "finished",
                           "mark_touched"),
                   text="the race committee's signals and the boat's race state: race clock, "
                        "next element, over early, elements passed"),
    "boats": Sensor(text="every other boat's whole state and events (simulator truth; a real boat "
                         "would need AIS, a later sensor)"),
}
"""Every sensor and the observation fields it unlocks. ``time`` is always given (the policy's own
clock)."""

CAMERAS = ("onboard", "chase", "chart")
"""Cameras, as sensors ``camera.<name>``; ``camera`` alone means ``camera.onboard``. The image
comes from the protocol's `render`; only the onboard camera is one a real boat has."""

CHART: dict[str, tuple[str, ...]] = {
    "land": ("map", "land"),            # the map's name (its land is in maps/) and the land grid
    "marks": ("course", "start_time"),  # the course (via points included) and the gun's time
    "buoys": ("buoys",),                # buoys that are not course marks
    "hazards": ("hazards",),            # static hazards: rock spires, barrels
}
"""Chart items and the `loaded` fields each unlocks. The policy's own entry of `loaded.boats` (its
limits) is always given."""

_STATE = tuple(SENSORS)
_ALL_FIELDS = tuple(f for s in SENSORS.values() for f in s.boat)


def _canonical_sensor(name: Any, where: str) -> str:
    """A sensor name as the profile keeps it (camera → camera.onboard); raises SensorsError."""
    if not isinstance(name, str) or not name:
        raise SensorsError(f"{where}: expected a sensor name, got {name!r}")
    if name == "camera":
        return "camera.onboard"
    if name.startswith("camera."):
        if name[len("camera."):] not in CAMERAS:
            raise SensorsError(f"{where}: unknown camera {name!r} (cameras: "
                               f"{', '.join('camera.' + c for c in CAMERAS)})")
        return name
    if name in PRESETS:
        raise SensorsError(f"{where}: {name!r} is a preset; write it alone (sensors: {name}), "
                           "not in a list")
    if name not in SENSORS:
        raise SensorsError(f"{where}: unknown sensor {name!r} (known: {', '.join(SENSORS)}, "
                           f"camera, camera.<{'|'.join(CAMERAS)}>; presets: {', '.join(PRESETS)})")
    return name


def _ordered(names: Iterable[str]) -> tuple[str, ...]:
    """Sensors in table order, cameras last; without duplicates."""
    names = set(names)
    order = list(SENSORS) + [f"camera.{c}" for c in CAMERAS]
    return tuple(n for n in order if n in names)


PRESETS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "full": (_STATE, tuple(CHART)),
    "navigator": (_ordered(["gps", "compass", "wind", "speed", "depth", "contact", "rig", "race"]),
                  ("land", "marks", "buoys")),
    "sailor": (_ordered(["gps", "compass", "wind", "speed", "contact", "rig", "camera.onboard"]),
               ("land",)),
    "vla": (("camera.onboard",), ()),
}
"""Presets: name -> (sensors, chart). ``full`` is the default when a scenario says nothing.

- full: everything the connection knows, but no camera.
- navigator: the instruments and the race state, with a chart of land, marks and buoys.
- sailor: the instruments and the onboard camera, with a chart of the land only.
- vla: the onboard camera alone, for a vision-language-action model with an instruction.
"""


@dataclass(frozen=True)
class SensorProfile:
    """What a policy is given: sensors, chart items, an instruction.

    Build it with ``SensorProfile.from_spec(...)`` (a preset name, a list of
    sensors, a scenario's data) or ``profile_from_scenario(data)``.
    """

    sensors: tuple[str, ...] = PRESETS["full"][0]
    """Sensor names in table order, cameras last (``camera.onboard``)."""
    chart: tuple[str, ...] = PRESETS["full"][1]
    """Chart items in CHART order."""
    instruction: str | None = None
    """The task in words, whitespace collapsed; None without one."""
    preset: str | None = "full"
    """The preset it is, if it is exactly one (the instruction aside)."""

    # ── building ────────────────────────────────────────────────────────────

    @classmethod
    def from_preset(cls, name: str, instruction: str | None = None) -> SensorProfile:
        """A preset's profile, with an instruction.

        Raises:
            SensorsError: An unknown preset.
        """
        if name not in PRESETS:
            raise SensorsError(f"unknown preset {name!r} (presets: {', '.join(PRESETS)})")
        sensors, items = PRESETS[name]
        return cls(sensors, items, instruction, name)

    @classmethod
    def build(cls, sensors: Any = None, chart: Any = None,
              instruction: Any = None) -> SensorProfile:
        """The profile for a scenario's ``sensors``, ``chart`` and ``instruction`` values.

        None means not given.

        - sensors: a preset name (its sensors and its chart), or a list of sensor
          names; a list entry may also be ``{name: {}}``, the place for per-sensor
          options later (none exist yet). Not given: ``full``.
        - chart: ``{item: true/false}`` or a list of items, complete: items not
          named are not on the chart. Not given: the preset's chart, or every
          item when sensors is a list.
        - instruction: a non-empty string.

        Raises:
            SensorsError: A value that is not one of these, or the race sensor without the chart's
                marks.
        """
        preset = None
        if sensors is None:
            preset = "full"
        elif isinstance(sensors, str):
            if sensors not in PRESETS:
                hint = (" (a single sensor goes in a list: [" + sensors + "])"
                        if sensors in SENSORS else "")
                raise SensorsError(f"sensors: unknown preset {sensors!r} "
                                   f"(presets: {', '.join(PRESETS)}){hint}")
            preset = sensors
        if preset is not None:
            names, default_chart = PRESETS[preset]
        else:
            if not isinstance(sensors, list):
                raise SensorsError(
                    f"sensors: expected a preset name or a list of sensors, got {sensors!r}")
            names = []
            for i, entry in enumerate(sensors):
                where = f"sensors[{i}]"
                if isinstance(entry, Mapping):
                    if len(entry) != 1:
                        raise SensorsError(f"{where}: expected {{sensor: options}} with one "
                                           f"sensor, got {dict(entry)!r}")
                    (name, options), = entry.items()
                    if options not in (None, {}):
                        raise SensorsError(f"{where}: {name}: sensor options (noise, rate, ...) "
                                           f"are not supported yet, got {options!r}")
                    entry = name
                names.append(_canonical_sensor(entry, where))
            names, default_chart = _ordered(names), tuple(CHART)

        if chart is None:
            items = default_chart
        elif isinstance(chart, Mapping):
            for k, v in chart.items():
                if k not in CHART:
                    raise SensorsError(f"chart: unknown item {k!r} (items: {', '.join(CHART)})")
                if not isinstance(v, bool):
                    raise SensorsError(f"chart {k}: expected true or false, got {v!r}")
            items = tuple(k for k in CHART if chart.get(k))
        elif isinstance(chart, list):
            for k in chart:
                if k not in CHART:
                    raise SensorsError(f"chart: unknown item {k!r} (items: {', '.join(CHART)})")
            items = tuple(k for k in CHART if k in chart)
        else:
            raise SensorsError(
                f"chart: expected {{item: true|false}} or a list of items, got {chart!r}")

        if instruction is not None:
            if not isinstance(instruction, str) or not instruction.strip():
                raise SensorsError(f"instruction: expected a non-empty string, got {instruction!r}")
            instruction = " ".join(instruction.split())

        if "race" in names and "marks" not in items:
            raise SensorsError(
                "sensors: race needs chart marks (race.next counts the course's elements)")
        names = tuple(names)
        if preset is not None and items != PRESETS[preset][1]:
            preset = None
        if preset is None:
            preset = next((p for p, (s, c) in PRESETS.items() if s == names and c == items), None)
        return cls(names, items, instruction, preset)

    @classmethod
    def from_spec(cls, spec: Any = None, instruction: str | None = None) -> SensorProfile:
        """A profile from what an API argument may be.

        Args:
            spec: None (full), a SensorProfile, a preset name, a list of sensors, a string
                "gps,compass,..." (as a ROS parameter gives it), or a mapping with ``sensors`` /
                ``chart`` / ``instruction`` (a scenario's data).
            instruction: Replaces the spec's own, if given.

        Raises:
            SensorsError: spec is not one of these.
        """
        if isinstance(spec, SensorProfile):
            profile = spec
        elif isinstance(spec, Mapping):
            profile = profile_from_scenario(spec)
        elif isinstance(spec, str) and ("," in spec or spec not in PRESETS):   # "gps,compass"
            profile = cls.build([s.strip() for s in spec.split(",") if s.strip()])
        else:
            profile = cls.build(spec)
        return profile.with_instruction(instruction) if instruction is not None else profile

    def with_instruction(self, instruction: str | None) -> SensorProfile:
        """The same profile with another instruction; None removes it.

        Raises:
            SensorsError: An empty or non-string instruction.
        """
        if instruction is not None and (not isinstance(instruction, str)
                                        or not instruction.strip()):
            raise SensorsError(f"instruction: expected a non-empty string, got {instruction!r}")
        text = " ".join(instruction.split()) if instruction else None
        return SensorProfile(self.sensors, self.chart, text, self.preset)

    # ── questions ───────────────────────────────────────────────────────────

    def has(self, item: str) -> bool:
        """Whether a sensor (``gps``, ``camera.onboard``) or a chart item (``chart.land``) is in
        the profile."""
        if item.startswith("chart."):
            return item[len("chart."):] in self.chart
        if item == "camera":
            item = "camera.onboard"
        return item in self.sensors

    @property
    def cameras(self) -> tuple[str, ...]:
        """The profile's cameras, as `render` names them ("onboard", ...)."""
        return tuple(s[len("camera."):] for s in self.sensors if s.startswith("camera."))

    @property
    def is_full(self) -> bool:
        """Every state sensor and every chart item: the policy knows what the connection knows."""
        return set(_STATE) <= set(self.sensors) and set(self.chart) == set(CHART)

    @property
    def boat_fields(self) -> tuple[str, ...]:
        """The fields of the policy's own boat state it sees, in BoatState order."""
        allowed = {f for s in self.sensors if s in SENSORS for f in SENSORS[s].boat}
        return tuple(f for f in _BOAT_ORDER if f in allowed)

    @property
    def name(self) -> str:
        """The preset name, or "custom"."""
        return self.preset or "custom"

    def to_data(self) -> dict[str, Any]:
        """The profile as a scenario writes it, in the shortest form; {} for full without an
        instruction."""
        data: dict[str, Any] = {}
        if self.preset is not None:
            if self.preset != "full":
                data["sensors"] = self.preset
        else:
            data["sensors"] = list(self.sensors)
            if self.chart != tuple(CHART):
                data["chart"] = {k: k in self.chart for k in CHART}
        if self.instruction:
            data["instruction"] = self.instruction
        return data

    def describe(self) -> str:
        """One line for logs: preset, sensors, chart."""
        chart_items = ", ".join(self.chart) or "nothing"
        return f"{self.name}: sensors {', '.join(self.sensors) or 'none'}; chart {chart_items}"


_BOAT_ORDER = ("east", "north", "heading", "speed", "velocity", "yaw_rate", "heel", "rudder",
               "sail", "boom", "wind", "apparent_wind", "depth", "aground", "collision",
               "capsized", "race")
"""BoatState's field order (messages.BoatState), for stable dicts."""

FULL = SensorProfile()
"""The full profile: what a scenario without sensors, chart and instruction gives."""


def profile_from_scenario(data: Mapping[str, Any]) -> SensorProfile:
    """The profile of a scenario's data (its YAML as a dict): its sensors, chart and instruction.

    Raises:
        SensorsError: As for SensorProfile.build.
    """
    return SensorProfile.build(data.get("sensors"), data.get("chart"), data.get("instruction"))


# ── filtering ────────────────────────────────────────────────────────────────

def _dump(model: Any) -> Any:
    """A pydantic model as a JSON-like dict; anything else as is."""
    return model.model_dump(mode="json") if hasattr(model, "model_dump") else model


def _event_allowed(event: Mapping[str, Any], profile: SensorProfile, boat: str) -> bool:
    """Whether the policy sailing boat may see the event (a dict)."""
    if event.get("boat") not in (None, boat):
        return profile.has("boats")
    kind = event.get("kind")
    for name in profile.sensors:
        if name in SENSORS and kind in SENSORS[name].events:
            return True
    known = any(kind in s.events for s in SENSORS.values())
    return not known and profile.is_full    # a kind this table does not know: full profiles only


def view(observation: Any, profile: SensorProfile, boat: str, *,
         images: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """What the policy sailing `boat` may see of an observation: a dict in the protocol's shape.

    ``{"time", "race_clock"?, "wind"?, "boats": {boat: {allowed fields}, others?},
    "events": [...], "images"?: {camera: image}, "instruction"?}``. Fields a sensor does not
    unlock are left out (not set to null). With ``full`` it holds every field of the observation,
    plus the instruction.

    Args:
        observation: The protocol's Observation (or its dict).
        profile: What the policy is given.
        boat: The policy's boat.
        images: Camera images the harness rendered (camera name -> image); those of the
            profile's cameras are passed on, others dropped. The harness renders only the
            profile's cameras.
    """
    obs = _dump(observation)
    out: dict[str, Any] = {"time": obs["time"]}
    top = {f for s in profile.sensors if s in SENSORS for f in SENSORS[s].top}
    for key in ("race_clock", "wind"):
        if key in top:
            out[key] = obs.get(key)
    me = obs["boats"][boat]
    fields = profile.boat_fields
    boats = {boat: {f: me[f] for f in fields if f in me}}
    if profile.has("boats"):
        for other, state in obs["boats"].items():
            if other != boat:
                boats[other] = state
    out["boats"] = boats
    out["events"] = [e for e in obs.get("events", []) if _event_allowed(e, profile, boat)]
    if profile.cameras:
        out["images"] = {c: images[c] for c in profile.cameras if images and c in images}
    if profile.instruction:
        out["instruction"] = profile.instruction
    return out


def chart(loaded: Any, profile: SensorProfile, boat: str) -> dict[str, Any]:
    """What the policy sailing `boat` knows before the race: `loaded` filtered by the chart.

    ``{"boats": [its own entry: id, controller, profile, limits], "map"?, "land"?, "course"?,
    "start_time"?, "buoys"?, "hazards"?, "instruction"?}``; items off the chart are left out.
    With ``full`` it is the whole `loaded` (every boat, the scenario's name) without ``type`` and
    ``re``.

    Args:
        loaded: The protocol's Loaded (or its dict).
        profile: What the policy is given.
        boat: The policy's boat.
    """
    data = _dump(loaded)
    if profile.is_full:
        out = {k: v for k, v in data.items() if k not in ("type", "re")}
    else:
        out = {"boats": [b for b in data.get("boats", [])
                         if b.get("id") == boat or profile.has("boats")]}
        for item in profile.chart:
            for key in CHART[item]:
                if key in data:
                    out[key] = data[key]
    if profile.instruction:
        out["instruction"] = profile.instruction
    return out
