"""protocol_bridge.topics: which topics a sensor profile gives a policy (no ROS needed)."""

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src" / "sim_protocol"))
sys.path.insert(0, str(REPO / "src" / "protocol_bridge"))

from sim_protocol.scenario import load_scenario  # noqa: E402
from sim_protocol.sensors import SensorProfile  # noqa: E402
from protocol_bridge.topics import AUTOPILOT_INPUTS, check, policy_topics, published_topics, sense_topics  # noqa: E402


def preset(name, instruction=None):
    return SensorProfile.from_spec(name, instruction)


def test_full_publishes_what_the_stack_needs():
    topics = sense_topics(preset("full"))
    assert {"/sense/boat_info", "/sense/heading", "/sense/wind", "/sense/collision",
            "/planning/mission", "/chart/land", "/chart/marks"} <= topics
    assert not any(t.startswith("/sense/camera") for t in topics)


def test_vla_gives_camera_and_instruction_only():
    profile = preset("vla", "round the yellow buoy")
    assert sense_topics(profile) == {"/sense/camera/onboard", "/mission/instruction"}
    # the bridge still publishes the controller's inputs for the autopilot
    assert published_topics(profile) == sense_topics(profile) | set(AUTOPILOT_INPUTS)
    assert published_topics(profile, autopilot=False) == sense_topics(profile)


def test_the_example_scenarios_match_their_presets():
    for name in ("full", "navigator", "sailor", "vla"):
        scenario = load_scenario(str(REPO / "scenarios" / f"unity_sprint_{name}.yaml"))
        expected = preset(name, scenario.sensor_profile.instruction)
        assert sense_topics(scenario.sensor_profile) == sense_topics(expected)


def test_check_flags_a_peeking_policy():
    profile = preset("vla", "go")
    ok = check(["/sense/camera/onboard", "/mission/instruction", "/clock"],
               ["/planning/desired_heading", "/rosout"], profile)
    assert ok == []
    problems = check(["/sense/camera/onboard", "/sense/boat_info"], ["/control/rudder"], profile)
    assert problems == ["subscribes to /sense/boat_info: not in the profile",
                        "publishes /control/rudder: a policy publishes only /planning/desired_heading"]
    assert check([], ["/control/rudder", "/control/sail"], profile, commands="direct") == []
    assert check([], ["/clock"], profile) == [
        "publishes /clock: a policy publishes only /planning/desired_heading"]


def test_navigator_may_read_its_instruments():
    may_sub, may_pub = policy_topics(preset("navigator"))
    assert "/sense/boat_info" in may_sub and "/sense/depth" in may_sub
    assert not any(t.startswith("/sense/camera") for t in may_sub)
    with pytest.raises(ValueError):
        policy_topics(preset("navigator"), commands="teleport")
