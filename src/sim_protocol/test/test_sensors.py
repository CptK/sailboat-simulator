"""Sensor profiles: the format, the presets, what view() and chart() let a policy see, SailEnv under them."""

from pathlib import Path

import numpy as np
import pytest

from sim_protocol import SimClient
from sim_protocol.messages import parse_sim
from sim_protocol.scenario import (ScenarioError, load_scenario, parse_scenario, scenario_to_yaml)
from sim_protocol.sensors import (CHART, FULL, PRESETS, SENSORS, SensorProfile, SensorsError, chart,
                                  profile_from_scenario, view)

REPO = Path(__file__).resolve().parents[3]
SPRINT = load_scenario(str(REPO / "scenarios" / "unity_sprint.yaml"))
SPRINT_DATA = {"map": "sprint", "boat": {"east": -45, "north": 0}, "wind": {"direction": 0, "speed": 8},
               "waypoints": [[145, 45]],
               "course": {"marks": {"pin": [0, 25], "committee": [0, -25], "top": [145, 32],
                                    "fa": [-20, 60], "fb": [-20, 20]},
                          "sequence": [{"start": ["pin", "committee"], "time": 5},
                                       {"round": "top", "side": "port"},
                                       {"finish": ["fa", "fb"]}]}}
VLA_TEXT = "Round the top mark to port and finish."


# ── the format ──────────────────────────────────────────────────────────────

def test_default_is_full():
    assert SensorProfile.build() == FULL and FULL.is_full and FULL.preset == "full"
    assert SPRINT.sensor_profile == FULL
    assert set(FULL.sensors) == set(SENSORS) and FULL.chart == tuple(CHART) and FULL.cameras == ()


@pytest.mark.parametrize("name", list(PRESETS))
def test_presets(name):
    p = SensorProfile.build(name)
    assert p.preset == name and (p.sensors, p.chart) == PRESETS[name]
    assert p.to_data() == ({} if name == "full" else {"sensors": name})
    assert SensorProfile.build(list(p.sensors), list(p.chart)).preset == name    # the same, written out


def test_preset_table():
    nav, sailor, vla = (SensorProfile.from_preset(n) for n in ("navigator", "sailor", "vla"))
    assert set(nav.sensors) >= {"gps", "compass", "wind", "speed", "depth", "race"} and not nav.cameras
    assert nav.chart == ("land", "marks", "buoys")
    assert sailor.cameras == ("onboard",) and sailor.chart == ("land",) and not sailor.has("race")
    assert vla.sensors == ("camera.onboard",) and vla.chart == ()
    assert not any(p.has("boats") for p in (nav, sailor, vla))


def test_lists_charts_and_aliases():
    p = SensorProfile.build(["gps", "camera", {"compass": {}}, "gps"], {"land": True, "buoys": False})
    assert p.sensors == ("gps", "compass", "camera.onboard") and p.chart == ("land",) and p.preset is None
    assert SensorProfile.build(["gps"]).chart == tuple(CHART)                  # a list alone: the whole chart
    assert SensorProfile.build("navigator", ["marks"]).preset is None          # a chart of its own
    assert SensorProfile.build("navigator", {"marks": True}).chart == ("marks",)   # items not named: off
    assert SensorProfile.from_spec("gps, compass").sensors == ("gps", "compass")   # a ROS parameter
    assert SensorProfile.from_spec("depth").sensors == ("depth",)
    assert SensorProfile.from_spec("vla", "Go").instruction == "Go"
    assert SensorProfile.build("vla", None, "  Round   the\nmark.  ").instruction == "Round the mark."


@pytest.mark.parametrize("sensors, chart_, instruction, message", [
    (["gps", "radar"], None, None, "unknown sensor 'radar'"),
    (["navigator"], None, None, "is a preset"),
    ("gps", None, None, "goes in a list"),
    ("expert", None, None, "unknown preset"),
    (["camera.top"], None, None, "unknown camera"),
    ([{"gps": {"noise": 3}}], None, None, "not supported yet"),
    (["race"], {"land": True}, None, "race needs chart marks"),
    ("navigator", {"land": "yes"}, None, "expected true or false"),
    ("navigator", {"sea": True}, None, "unknown item 'sea'"),
    ("vla", None, "  ", "non-empty string"),
    (7, None, None, "preset name or a list"),
])
def test_bad_specs(sensors, chart_, instruction, message):
    with pytest.raises(SensorsError, match=message):
        SensorProfile.build(sensors, chart_, instruction)


def test_scenario_keys_round_trip(tmp_path):
    data = {**SPRINT_DATA, "sensors": ["gps", "compass", "camera"], "chart": {"land": True, "marks": True},
            "instruction": 'Round "top" to port: then finish.'}
    s = parse_scenario(data, "x")
    p = s.sensor_profile
    assert p.sensors == ("gps", "compass", "camera.onboard") and p.chart == ("land", "marks")
    again = parse_scenario(__import__("yaml").safe_load(scenario_to_yaml(s)), "x").sensor_profile
    assert again == p
    preset = parse_scenario({**SPRINT_DATA, "sensors": "vla", "instruction": VLA_TEXT}, "v")
    text = scenario_to_yaml(preset)
    assert "sensors: vla" in text and "chart" not in text
    assert parse_scenario(__import__("yaml").safe_load(text), "v").sensor_profile == preset.sensor_profile
    assert "sensors" not in scenario_to_yaml(SPRINT)                 # full: nothing written
    with pytest.raises(ScenarioError, match="x: sensors"):
        parse_scenario({**SPRINT_DATA, "sensors": ["sonar"]}, "x")


@pytest.mark.parametrize("name, preset", [("unity_sprint_full", "full"), ("unity_sprint_navigator", "navigator"),
                                          ("unity_sprint_sailor", "sailor"), ("unity_sprint_vla", "vla")])
def test_example_scenarios(name, preset):
    s = load_scenario(name)
    assert s.map == "sprint" and s.course is not None and s.sensor_profile.preset == preset
    assert (s.sensor_profile.instruction is not None) == (preset == "vla")


# ── view and chart ──────────────────────────────────────────────────────────

def _race(fake, n_others=1):
    """An observation and loaded of a race with `n_others` builtin boats, after a few seconds."""
    sim = SimClient(fake.url)
    loaded = sim.load("sprint", boats=["me", *[{"id": f"bot{k}", "controller": "builtin"}
                                              for k in range(n_others)]], options={"hazards": True})
    sim.reset(seed=0)
    obs = sim.step(12.0, {"me": (0, 60)})                      # past the gun: a gun event
    sim.close()
    return loaded, obs


def test_view_full_is_the_observation(fake):
    loaded, obs = _race(fake)
    seen = view(obs, FULL, "me")
    assert seen == obs.model_dump(mode="json", exclude={"type", "re"})
    assert chart(loaded, FULL, "me") == loaded.model_dump(mode="json", exclude={"type", "re"})


def test_view_navigator(fake):
    loaded, obs = _race(fake)
    p = SensorProfile.from_preset("navigator")
    seen = view(obs, p, "me")
    assert set(seen) == {"time", "race_clock", "wind", "boats", "events"}
    assert list(seen["boats"]) == ["me"]                                       # no other boats
    assert set(seen["boats"]["me"]) == set(obs.boats["me"].model_dump())      # every own field
    kinds = [e["kind"] for e in seen["events"]]
    assert "gun" in kinds and set(kinds) <= set(SENSORS["race"].events)
    known = chart(loaded, p, "me")
    assert set(known) == {"boats", "map", "land", "course", "start_time", "buoys"}
    assert [b["id"] for b in known["boats"]] == ["me"] and "hazards" not in known


def test_view_sailor_and_vla(fake):
    loaded, obs = _race(fake)
    sailor = SensorProfile.from_preset("sailor")
    seen = view(obs, sailor, "me", images={"onboard": "img", "chase": "no"})
    me = seen["boats"]["me"]
    assert "race" not in me and "depth" not in me and "race_clock" not in seen
    assert {"east", "north", "heading", "speed", "apparent_wind", "wind", "rudder", "aground"} <= set(me)
    assert seen["images"] == {"onboard": "img"} and seen["events"] == []      # the gun is race state
    assert set(chart(loaded, sailor, "me")) == {"boats", "map", "land"}     # land: None from the fake

    vla = SensorProfile.from_preset("vla", VLA_TEXT)
    seen = view(obs, vla, "me", images={"onboard": "img"})
    assert seen == {"time": obs.time, "boats": {"me": {}}, "events": [], "images": {"onboard": "img"},
                    "instruction": VLA_TEXT}
    assert chart(loaded, vla, "me") == {"boats": [loaded.boats[0].model_dump(mode="json")],
                                        "instruction": VLA_TEXT}


def test_events_by_sensor():
    obs = parse_sim({
        "type": "observe", "time": 20.0, "race_clock": 10.0, "wind": {"direction": 0, "speed": 8},
        "boats": {}, "events": [
            {"time": 10, "kind": "gun", "boat": None},
            {"time": 11, "kind": "started", "boat": "me", "element": 0},
            {"time": 12, "kind": "collision", "boat": "me", "other": "barrel"},
            {"time": 13, "kind": "rounded", "boat": "you", "element": 1}]})
    data = obs.model_dump(mode="json")
    data["boats"] = {"me": {"east": 1.0}}
    kinds = lambda p: [e["kind"] for e in view(data, p, "me")["events"]]  # noqa: E731
    assert kinds(SensorProfile.build(["race"])) == ["gun", "started"]
    assert kinds(SensorProfile.build(["contact"])) == ["collision"]
    assert kinds(SensorProfile.build(["race", "boats"])) == ["gun", "started", "rounded"]
    assert kinds(FULL) == ["gun", "started", "collision", "rounded"]


def test_hazards_follow_the_option(fake):
    with SimClient(fake.url) as sim:
        assert [h.kind for h in sim.load("sprint", options={"hazards": True}).hazards] == ["rock", "barrel"]
        assert sim.load("sprint", options={"hazards": False}).hazards == []
        p = SensorProfile.build("navigator", ["marks", "hazards"])
        assert [h["kind"] for h in chart(sim.load("sprint"), p, "boat")["hazards"]] == ["rock", "barrel"]


def test_client_keeps_the_profile_and_does_not_send_it(fake):
    with SimClient(fake.url) as sim:
        sim.load({**SPRINT_DATA, "sensors": "vla", "instruction": VLA_TEXT}, name="v")
        sent = [m for m in fake.received if m["type"] == "load"][-1]["scenario"]
        assert not {"sensors", "chart", "instruction"} & set(sent)
        assert sim.sensor_profile.preset == "vla" and sim.sensor_profile.instruction == VLA_TEXT
        sim.load("sprint")
        assert sim.sensor_profile == FULL
        sim.load("unity_sprint_navigator")                    # a file of this repository: sent inline
        assert sim.sensor_profile.preset == "navigator"
        assert "sensors" not in [m for m in fake.received if m["type"] == "load"][-1]["scenario"]


def test_profile_from_scenario_data():
    assert profile_from_scenario({"sensors": "sailor"}).chart == ("land",)
    assert profile_from_scenario({}).is_full


# ── SailEnv ─────────────────────────────────────────────────────────────────

gym = pytest.importorskip("gymnasium")
from gymnasium.utils.env_checker import check_env  # noqa: E402

from sim_protocol.env import OBS_FIELDS, OBS_NEEDS, SailEnv  # noqa: E402


def test_obs_needs_covers_every_field():
    assert set(OBS_NEEDS) == {name for name, _, _ in OBS_FIELDS}
    for needs in OBS_NEEDS.values():
        for n in needs:
            assert n[len("chart."):] in CHART if n.startswith("chart.") else n in SENSORS


def test_env_vla(fake_cameras):
    env = SailEnv(fake_cameras.url, scenario={**SPRINT_DATA, "sensors": "vla", "instruction": VLA_TEXT},
                  image_size=(32, 24), opponents=1)
    try:
        assert set(env.observation_space.spaces) == {"image", "instruction"} and env.obs_fields == []
        check_env(env, skip_render_check=True)
        obs, info = env.reset(seed=0)
        assert set(obs) == {"image", "instruction"} and obs["image"].shape == (24, 32, 3)
        assert obs["instruction"] == VLA_TEXT and env.observation_space.contains(obs)
        assert set(info) == {"time", "events", "weather"}
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert set(info) == {"time", "events"}
        assert env.unwrapped.full_observation.boats["agent"].race is not None    # the harness has it all
        assert set(env.full_observation.boats) == {"agent", "bot1"}
    finally:
        env.close()


def test_env_navigator(fake):
    env = SailEnv(fake.url, sensors="navigator", control_period=1.0)
    try:
        assert isinstance(env.observation_space, gym.spaces.Box)
        assert env.obs_fields == [name for name, _, _ in OBS_FIELDS]   # navigator lacks none of them
        check_env(env, skip_render_check=True)
        obs, info = env.reset(seed=3)
        assert "race_clock" not in info and "next" not in info
    finally:
        env.close()
    env = SailEnv(fake.url, sensors=["compass", "wind"], control_period=1.0)   # a list: the chart stays
    try:
        assert env.obs_fields == ["yaw_rate", "heel", "apparent_wind_sin", "apparent_wind_cos",
                                  "apparent_wind_speed", "true_wind_sin", "true_wind_cos", "true_wind_speed"]
        obs, _ = env.reset(seed=3)
        full = env.state_vector(env.full_observation)
        np.testing.assert_array_equal(obs, full[[name in env.obs_fields for name, _, _ in OBS_FIELDS]])
        reward_before = env.step(np.zeros(2, dtype=np.float32))[1]
        assert isinstance(reward_before, float)
    finally:
        env.close()


def test_env_keeps_the_scenarios_instruction(fake_cameras):
    scenario = {**SPRINT_DATA, "sensors": "vla", "instruction": VLA_TEXT}
    env = SailEnv(fake_cameras.url, scenario=scenario, sensors=["compass", "camera"])
    try:
        assert env.profile.instruction == VLA_TEXT and set(env.observation_space.spaces) == {
            "state", "image", "instruction"}
    finally:
        env.close()
    env = SailEnv(fake_cameras.url, scenario=scenario, instruction="Go north.")
    try:
        assert env.profile.preset == "vla" and env.reset(seed=0)[0]["instruction"] == "Go north."
    finally:
        env.close()


def test_env_full_unchanged(fake):
    env = SailEnv(fake.url)
    try:
        assert env.profile.is_full and env.observation_space.shape == (len(OBS_FIELDS),)
        _, info = env.reset(seed=0)
        assert {"race_clock", "next", "finished"} <= set(info)
    finally:
        env.close()


def test_env_refuses_what_the_profile_lacks(fake, fake_cameras):
    with pytest.raises(ValueError, match="not a sensor of the profile"):
        SailEnv(fake_cameras.url, sensors="navigator", camera="onboard")
    with pytest.raises(ValueError, match="needs a simulator with cameras"):
        SailEnv(fake.url, sensors="vla")
    with pytest.raises(ValueError, match="nothing to observe"):
        SailEnv(fake.url, sensors=["boats"])


def test_env_heading_actions(fake):
    pytest.importorskip("scipy")
    env = SailEnv(fake.url, sensors="navigator", action_mode="heading", control_period=0.5)
    try:
        assert env.action_space.shape == (1,)
        assert env.action_to_heading([-1.0]) == 180.0 and env.action_to_heading([0.5]) == 90.0
        env.reset(seed=0)
        for _ in range(60):
            env.step(np.array([1.0], dtype=np.float32))            # 180 deg: south
        assert abs(((env.full_observation.boats["agent"].heading - 180) + 180) % 360 - 180) < 5
    finally:
        env.close()
