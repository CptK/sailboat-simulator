"""The client against the in-process fake simulator (test/fake_sim.py): no Unity needed.

    pytest src/sim_protocol/test
"""

import json
import time
from pathlib import Path

import numpy as np
import pytest

from fake_sim import SPRINT_COURSE, FakeSim
from sim_protocol import (
    Action, Observation, ProtocolViolation, SimClient, SimConnectionClosed, SimError, check_scenario, image_array,
    image_pil, parse_client)
from sim_protocol import scenario as scenario_format
from sim_protocol.client import _action, _scenario_request

REPO = Path(__file__).resolve().parents[3]

SPRINT_INLINE = {
    "description": "Island Sprint's start and Mark 1, then back west of the start.",
    "map": "sprint",
    "boat": {"east": -45, "north": 0},
    "wind": {"direction": 0, "speed": 8},
    "waypoints": [[145, 45], [-10, 40]],
    "buoys": [{"east": 70, "north": 16, "color": "yellow"}],
    "course": {"marks": {"pin": [0, 25], "committee": [0, -25], "top": [145, 32],
                         "fin_a": [-20, 60], "fin_b": [-20, 20], "spare": [30, 30]},
               "sequence": [{"start": ["pin", "committee"], "time": 5},
                            {"round": "top", "side": "port"},
                            {"finish": ["fin_a", "fin_b"]}]},
}


# ── session ──────────────────────────────────────────────────────────────────

def test_session_round_trip(fake):
    with SimClient(fake.url, client="test/1") as sim:
        assert sim.hello.simulator == "fake" and sim.hello.protocol == "0.2"
        loaded = sim.load("sprint", boats=["blue", {"id": "red", "controller": "builtin"}], seed=7,
                          options={"hazards": False})
        assert [b.id for b in loaded.boats] == ["blue", "red"]
        assert loaded.boats[0].limits.rudder_max == 35
        obs = sim.reset()
        assert isinstance(obs, Observation) and obs.time == 0 and obs.race_clock == -10
        obs = sim.step(0.5, {"blue": (10, 60)})
        assert obs.time == pytest.approx(0.5) and obs.boats["blue"].rudder == 10
        sim.act({"blue": {"rudder": -5}})                     # sail left out: kept
        obs = sim.step(0.02)
        assert obs.boats["blue"].rudder == -5 and obs.boats["blue"].sail == 60
        assert sim.observe().time == obs.time
        assert sim.latest_observation.time == obs.time
    # what the server got: valid requests, ids increasing, nothing unset sent as null
    sent = fake.received
    assert [m["type"] for m in sent] == ["hello", "load", "reset", "step", "act", "step", "observe"]
    assert [m["id"] for m in sent] == sorted(m["id"] for m in sent)
    for m in sent:
        parse_client(m)
        assert None not in m.values()
    assert sent[0] == {"type": "hello", "id": 1, "protocol": "0.2", "client": "test/1", "mode": "lockstep",
                       "realtime_factor": 1.0, "observe_hz": 0.0}
    assert sent[1]["scenario"] == "sprint" and "name" not in sent[1] and sent[1]["seed"] == 7
    assert sent[4]["boats"] == {"blue": {"rudder": -5.0}}


def test_server_errors_raise_sim_error_with_code(fake):
    with SimClient(fake.url) as sim:
        with pytest.raises(SimError) as err:
            sim.step(0.1)
        assert err.value.code == "not_ready" and err.value.request["type"] == "step"
        with pytest.raises(SimError) as err:
            sim.load("atlantis")
        assert err.value.code == "unknown_scenario"
        with pytest.raises(SimError, match="unsupported"):
            sim.load("sprint", options={"turbo": True})
        sim.load("sprint", boats=["blue", {"id": "red", "controller": "builtin"}])
        sim.reset()
        with pytest.raises(SimError) as err:
            sim.act({"green": (0, 45)})
        assert err.value.code == "unknown_boat"
        with pytest.raises(SimError) as err:
            sim.act({"red": (0, 45)})
        assert err.value.code == "bad_request"
        with pytest.raises(SimError) as err:
            sim.render("blue")
        assert err.value.code == "unsupported"
        assert sim.step(0.1).time == pytest.approx(0.1)       # the session goes on after errors


def test_out_of_range_actions_fail_before_sending(fake):
    with SimClient(fake.url) as sim:
        sim.load("sprint")
        sim.reset()
        with pytest.raises(ValueError):                          # pydantic: rudder beyond ±45
            sim.step(0.1, {"boat": (50, 45)})
        with pytest.raises(ValueError):
            sim.step(0, {})
    assert [m["type"] for m in fake.received] == ["hello", "load", "reset"]


def test_version_mismatch_refused_by_the_simulator():
    with FakeSim(protocol="0.3") as fake:
        with pytest.raises(SimError) as err:
            SimClient(fake.url)
        assert err.value.code == "version_mismatch"


def test_second_client_is_refused():
    with FakeSim(refuse_all=True) as fake:
        with pytest.raises(SimError) as err:
            SimClient(fake.url)
        assert err.value.code == "unsupported"


def test_invalid_message_from_the_simulator():
    with FakeSim(garbage_after_hello=True) as fake:
        with pytest.raises(ProtocolViolation):
            with SimClient(fake.url, timeout=5) as sim:
                sim.load("sprint")


def test_closed_connection():
    with FakeSim() as fake:
        sim = SimClient(fake.url)
        sim.close()
        with pytest.raises(SimConnectionClosed):
            sim.observe()
        sim.close()                                               # twice is fine


def test_no_simulator():
    with pytest.raises(ConnectionRefusedError):
        SimClient("ws://127.0.0.1:9", timeout=2)


def test_action_conversion():
    assert _action((5, None)) == Action(rudder=5)
    assert _action({"sail": 30}) == Action(sail=30)
    assert _action(Action(rudder=-1, sail=2)).rudder == -1
    assert _action((np.float32(3.5), np.float64(40))).model_dump() == {"rudder": 3.5, "sail": 40.0}
    with pytest.raises(ValueError):
        _action((0, 95))


# ── real time ────────────────────────────────────────────────────────────────

def test_realtime_pushes_observations_and_events(fake):
    with SimClient(fake.url, mode="realtime", realtime_factor=10, observe_hz=20) as sim:
        sim.load("sprint")
        sim.reset()
        sim.act({"boat": (0, 60)})
        first = sim.wait_observation(timeout=2)
        assert first.re is None and first.events == []
        later = sim.wait_observation(timeout=2)
        assert later.time > first.time
        deadline = time.time() + 3
        events = []
        while time.time() < deadline and not any(e.kind == "gun" for e in events):
            events += sim.poll_events()
            time.sleep(0.05)
        assert any(e.kind == "gun" for e in events)               # race clock -10 s at 10x: about 1 s
        with pytest.raises(SimError) as err:
            sim.step(0.1)
        assert err.value.code == "wrong_mode"


def test_wait_observation_times_out(fake):
    with SimClient(fake.url) as sim:
        with pytest.raises(TimeoutError):
            sim.wait_observation(timeout=0.2)


# ── images ───────────────────────────────────────────────────────────────────

def test_render_decodes(fake_cameras):
    with SimClient(fake_cameras.url) as sim:
        assert sim.hello.cameras == ["onboard", "chase", "chart"]
        sim.load("sprint")
        sim.reset()
        img = sim.render("boat", "chase", 64, 48)
        assert img.format == "jpeg"
        arr = image_array(img)
        assert arr.shape == (48, 64, 3) and arr.dtype == np.uint8
        assert abs(int(arr[0, 0, 2]) - 200) < 10
        assert image_pil(img).size == (64, 48)
        png = sim.render_array("boat", "onboard", 32, 32)
        assert png.shape == (32, 32, 3) and tuple(png[5, 5]) == (10, 120, 200)


# ── scenarios ────────────────────────────────────────────────────────────────

def test_load_inline_dict_is_checked_and_named(fake):
    with SimClient(fake.url) as sim:
        loaded = sim.load(SPRINT_INLINE, name="sprint_short", boats=["blue"])
        assert loaded.scenario == "sprint_short"
        assert "spare" not in sim.course.marks and len(sim.course) == 3
        assert sim.course.buoy_points() == [(70, 16, 0.8)]
    sent = fake.received[1]
    assert sent["scenario"]["course"] == SPRINT_INLINE["course"] and sent["name"] == "sprint_short"


def test_load_yaml_file_inline(fake, tmp_path):
    path = tmp_path / "pond_race.yaml"
    path.write_text("map: sprint\nboat: {east: -45, north: 0}\nwind: {direction: 0, speed: 8}\n"
                    "buoys:\nwaypoints:\n  - [145, 45]\n"
                    "course:\n  marks: {pin: [0, 25], committee: [0, -25], top: [145, 32]}\n"
                    "  sequence:\n    - {start: [pin, committee], time: 5}\n    - {round: top, side: port}\n"
                    "    - {finish: [pin, committee]}\n")
    with SimClient(fake.url) as sim:
        loaded = sim.load(str(path))
        assert loaded.scenario == "pond_race"
    sent = fake.received[1]
    assert isinstance(sent["scenario"], dict) and "buoys" not in sent["scenario"]   # `buoys:` (null) dropped
    assert sent["name"] == "pond_race"


def test_invalid_scenario_is_not_sent(fake):
    bad = {**SPRINT_INLINE, "course": {**SPRINT_INLINE["course"],
                                       "sequence": [{"round": "top", "side": "port"}, {"finish": ["fin_a", "fin_b"]}]}}
    with SimClient(fake.url) as sim:
        with pytest.raises(SimError) as err:
            sim.load(bad)
        assert err.value.code == "invalid_scenario" and "must begin with a start" in err.value.message
        with pytest.raises(SimError, match="unknown key"):
            sim.load({**SPRINT_INLINE, "colour": "red"})
    assert [m["type"] for m in fake.received] == ["hello"]


def test_scenario_names(tmp_path, monkeypatch):
    # a bare name: a built-in scenario of the simulator, unless this repository has a file of that name
    assert _scenario_request("sprint", None, None)[:2] == ("sprint", None)
    data, name, profile = _scenario_request("landgraben_race", None, None)
    assert isinstance(data, dict) and data["map"] == "landgraben" and name == "landgraben_race"
    assert profile.is_full
    with pytest.raises(FileNotFoundError):
        _scenario_request("nowhere/x.yaml", None, None)


needs_maps = pytest.mark.skipif(scenario_format.local_maps() is None,
                                reason="needs this repository's map code and shapely")


@needs_maps
def test_positions_checked_where_the_map_is_known():
    data = scenario_format.read_scenario_data(REPO / "scenarios" / "landgraben_race.yaml")
    check_scenario(data, "ok")
    on_land = {**data, "boat": {"east": 0, "north": 0}}          # the island in the middle of the pond
    with pytest.raises(SimError) as err:
        check_scenario(on_land, "island")
    assert err.value.code == "invalid_scenario" and "on land" in err.value.message
    check_scenario(on_land, "island", check_map=False)            # structure only


def test_unknown_map_is_left_to_the_simulator():
    elsewhere = {**SPRINT_INLINE, "map": "elsewhere"}             # in no catalog here
    parsed = check_scenario(elsewhere, "x")
    assert parsed.map == "elsewhere" and parsed.course.start_time == 5
    with pytest.raises(SimError, match="not known here"):
        check_scenario(elsewhere, "x", check_map=True)


def test_unity_map_is_checked_on_its_export():
    pytest.importorskip("shapely")
    # "sprint" is Unity's map; maps/unity_sprint.geojson (export_unity_maps.py) knows its land
    parsed = check_scenario(SPRINT_INLINE, "x", check_map=True)
    assert parsed.map == "sprint"
    on_island = {**SPRINT_INLINE, "boat": {"east": 150, "north": -75}}   # Kettle
    with pytest.raises(SimError, match="land"):
        check_scenario(on_island, "x", check_map=True)


def test_scripts_scenario_is_the_package_module():
    import importlib
    import sys

    sys.path.insert(0, str(REPO / "scripts" / "scenarios"))
    try:
        shim = importlib.import_module("scenario")
    finally:
        sys.path.remove(str(REPO / "scripts" / "scenarios"))
    assert shim.load_scenario is scenario_format.load_scenario
    assert shim._course is scenario_format._course
    assert shim.SCENARIOS_DIR == REPO / "scenarios" == scenario_format.SCENARIOS_DIR


def test_spec_loaded_example_matches_the_fake():
    # the fake serves the spec's Island Sprint course; keep them in sync
    spec = (REPO / "docs" / "sim_protocol.md").read_text()
    assert json.dumps(SPRINT_COURSE["sequence"][1]) .replace(" ", "") in spec.replace(" ", "").replace("\n", "")
