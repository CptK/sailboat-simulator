"""Tests for the protocol models, and that docs/sim_protocol.md agrees with them.

    pytest src/sim_protocol/test
"""

import json
import re
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src" / "sim_protocol"))
sys.path.insert(0, str(REPO / "scripts" / "scenarios"))

from sim_protocol import (  # noqa: E402
    PROTOCOL_VERSION, Action, Error, Hello, Observation, Step, parse_client, parse_sim,
    version_compatible)

SPEC = REPO / "docs" / "sim_protocol.md"


def spec_examples() -> list[tuple[str, dict]]:
    """Every ```json block of the spec with its direction: '→' client, '←' simulator."""
    examples, direction = [], None
    for block in re.split(r"^```", SPEC.read_text(), flags=re.M):
        if block.startswith("json\n"):
            examples.append((direction, json.loads(block[len("json\n"):])))
            continue
        for line in block.splitlines():
            if line.startswith(("→", "←")):
                direction = line[0]
    return examples


EXAMPLES = spec_examples()


def _same(parsed, raw) -> bool:
    """Equal as JSON values; numbers compare by value (20 == 20.0)."""
    if isinstance(raw, dict):
        return (isinstance(parsed, dict) and set(parsed) == set(raw)
                and all(_same(parsed[k], raw[k]) for k in raw))
    if isinstance(raw, list):
        return isinstance(parsed, list) and len(parsed) == len(raw) and all(map(_same, parsed, raw))
    return parsed == raw


def test_the_spec_has_examples_in_both_directions():
    directions = [d for d, _ in EXAMPLES]
    assert directions.count("→") >= 6 and directions.count("←") >= 8
    assert None not in directions


@pytest.mark.parametrize("direction, message", EXAMPLES,
                         ids=[f"{i}-{m['type']}" for i, (_, m) in enumerate(EXAMPLES)])
def test_spec_example_is_a_valid_message(direction, message):
    parse = parse_client if direction == "→" else parse_sim
    model = parse(message)
    # Nothing in the example was dropped as unknown, nothing renamed.
    assert _same(model.model_dump(mode="json", exclude_unset=True), message)


def test_spec_course_example_is_a_valid_course():
    # Unity's Island Sprint, written in the scenario course format, passes its checks.
    from scenario import _course

    loaded = [m for _, m in EXAMPLES if m["type"] == "loaded"]
    course = _course(loaded[0]["course"])
    assert course.start_time == loaded[0]["start_time"]
    assert [e.side for e in course.sequence if e.kind == "round"] == ["starboard", "port", "starboard"]
    for m in loaded[1:]:                                 # every other course example passes too
        assert _course(m["course"]).start_time == m["start_time"]


def test_loaded_boats_carry_their_limits():
    loaded = parse_sim(next(m for _, m in EXAMPLES if m["type"] == "loaded"))
    blue = loaded.boats[0]
    assert blue.limits.rudder_max == 35 and blue.limits.boom_range == (5, 85)


def test_human_controller():
    load = parse_client({"type": "load", "id": 2, "scenario": "sprint",
                         "boats": [{"id": "yellow", "controller": "human"}]})
    assert load.boats[0].controller == "human"
    with pytest.raises(ValidationError):
        parse_client({"type": "load", "id": 2, "scenario": "sprint",
                      "boats": [{"id": "yellow", "controller": "keyboard"}]})


def test_directions_are_kept_apart():
    # An observation reply is not a request, and the other way round.
    observe = next(m for d, m in EXAMPLES if d == "←" and m["type"] == "observe")
    with pytest.raises(ValidationError):
        parse_client(observe)
    with pytest.raises(ValidationError):
        parse_sim({"type": "step", "id": 1, "seconds": 0.1})


@pytest.mark.parametrize("message", [
    {"type": "act", "id": 1, "boats": {"blue": {"rudder": 50}}},          # beyond ±45
    {"type": "act", "id": 1, "boats": {"blue": {"sail": -5}}},            # below 0
    {"type": "step", "id": 1, "seconds": 0},
    {"type": "step", "seconds": 0.1},                                     # requests carry an id
    {"type": "act", "id": 1, "boats": {"2nd": {"rudder": 0}}},            # boat id
    {"type": "render", "id": 1, "boat": "blue", "camera": "drone"},
    {"type": "fly", "id": 1},
    {"type": "hello", "id": 1, "client": "x", "mode": "turbo"},
    {"type": "hello", "id": 1, "client": "x", "mode": "lockstep"},          # protocol is required
    {"type": "load", "id": 1, "scenario": {"map": "sprint"}, "name": ""},
])
def test_bad_requests_are_refused(message):
    with pytest.raises(ValidationError):
        parse_client(message)


def test_unknown_fields_are_ignored():
    step = parse_client({"type": "step", "id": 3, "seconds": 0.5, "from_the_future": True})
    assert isinstance(step, Step) and step.seconds == 0.5


def test_defaults():
    hello = Hello(id=1, protocol=PROTOCOL_VERSION, client="bot", mode="lockstep")
    assert hello.observe_hz == 0 and hello.realtime_factor == 1
    action = Action(rudder=-10)
    assert action.sail is None                       # keep the last sail setting
    obs = parse_sim({"type": "observe", "time": 0, "race_clock": None,
                     "wind": {"direction": 0, "speed": 3}, "boats": {}})
    assert isinstance(obs, Observation) and obs.re is None and obs.events == []


def test_hello_needs_a_protocol_version():
    with pytest.raises(ValidationError):
        Hello(id=1, client="bot", mode="lockstep")
    assert PROTOCOL_VERSION == "0.2"


def test_load_name_and_loaded_buoys():
    load = parse_client({"type": "load", "id": 2, "name": "pond", "scenario": {"map": "sprint"}})
    assert load.name == "pond"
    assert parse_client({"type": "load", "id": 2, "scenario": "sprint"}).name is None
    loaded = {"type": "loaded", "re": 2, "scenario": "pond", "map": "sprint", "boats": [], "course": None,
              "start_time": None, "buoys": [{"east": 1, "north": 2, "color": "red", "radius": 0.8},
                                            {"east": 3, "north": 4, "color": [0.1, 0.2, 0.3], "radius": 0.8}]}
    assert parse_sim(loaded).buoys[1].color == (0.1, 0.2, 0.3)
    for bad in ({"color": "purple"}, {"color": [2, 0, 0]}, {"radius": 0}):
        with pytest.raises(ValidationError):
            parse_sim({**loaded, "buoys": [{"east": 1, "north": 2, "color": "red", "radius": 0.8, **bad}]})
    with pytest.raises(ValidationError):                 # buoys are part of every loaded (may be empty)
        parse_sim({k: v for k, v in loaded.items() if k != "buoys"})


def test_json_round_trip():
    text = Step(id=4, seconds=0.1, boats={"blue": Action(rudder=5)}).model_dump_json(exclude_none=True)
    assert json.loads(text) == {"type": "step", "id": 4, "seconds": 0.1,
                                "boats": {"blue": {"rudder": 5.0}}}
    assert parse_client(text).boats["blue"].rudder == 5
    assert isinstance(parse_sim('{"type": "error", "code": "wrong_mode", "message": "no"}'), Error)


@pytest.mark.parametrize("client, simulator, ok", [
    ("0.1", "0.1", True),
    ("0.2", "0.1", False),       # major 0: minor must match
    ("0.1", "0.2", False),
    ("1.0", "0.1", False),
    ("1.0", "1.2", True),        # older minor of the same major
    ("1.3", "1.2", False),
    ("one", "0.1", False),
])
def test_version_check(client, simulator, ok):
    assert version_compatible(client, simulator) is ok
