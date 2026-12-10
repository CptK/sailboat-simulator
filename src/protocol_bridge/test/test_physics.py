"""protocol_bridge.physics: protocol state to the stack's sensor values, and lockstep stepping (no ROS, no simulator)."""

import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src" / "sim_protocol"))
sys.path.insert(0, str(REPO / "src" / "protocol_bridge"))

from sim_protocol.messages import BoatState, Observation, parse_sim  # noqa: E402
from protocol_bridge.physics import ProtocolPhysics, status_from_state  # noqa: E402

STATE = {
    "east": 12.5, "north": -3.0, "heading": 95.0, "speed": 4.2,
    "velocity": {"east": 4.18, "north": -0.37}, "yaw_rate": 6.0, "heel": 12.0,
    "rudder": -7.5, "sail": 40.0, "boom": 38.0,
    "wind": {"direction": 5.0, "speed": 9.0}, "apparent_wind": {"angle": -60.0, "speed": 11.0},
    "depth": 20.0, "aground": True, "collision": False, "capsized": False, "race": None,
}


def test_status_from_state_maps_as_the_spec_says():
    s = status_from_state(BoatState(**STATE))
    assert (s["x"], s["y"], s["heading"]) == (12.5, -3.0, 95.0)
    assert (s["vel_x"], s["vel_y"], s["speed"]) == (4.18, -0.37, 4.2)
    assert s["yaw_rate"] == pytest.approx(math.radians(6.0))     # BoatInfo: rad/s, + = clockwise
    assert (s["rudder"], s["sail_angle"], s["boom_angle"]) == (-7.5, 40.0, 38.0)
    assert (s["wind_dir"], s["wind_speed"]) == (5.0, 9.0)        # the wind at the boat
    assert s["collision"] is True                                 # /sense/collision = aground


def test_mean_wind_source():
    from sim_protocol.messages import Wind
    s = status_from_state(BoatState(**STATE), "mean", Wind(direction=0.0, speed=8.0))
    assert (s["wind_dir"], s["wind_speed"]) == (0.0, 8.0)


class FakeClient:
    """Answers load / reset / step like a simulator with a gun at 10 s."""

    def __init__(self):
        self.steps = []
        self.time = 0.0

    def load(self, scenario, boats=None, seed=0, options=None):
        self.boats = boats
        return parse_sim({"type": "loaded", "re": 1, "scenario": "inline", "map": "sprint", "boats": [],
                          "course": None, "start_time": 10.0, "buoys": []})

    def _observation(self):
        return Observation(re=1, time=self.time, race_clock=self.time - 10.0,
                           wind={"direction": 0, "speed": 8}, boats={"boat": BoatState(**STATE)}, events=[])

    def reset(self, seed=None):
        self.time = 0.0
        return self._observation()

    def step(self, seconds, actions):
        self.steps.append((self.time, actions["boat"]))
        self.time += seconds
        return self._observation()

    def close(self):
        pass


def test_holds_until_the_gun_then_passes_commands_clamped():
    client = FakeClient()
    physics = ProtocolPhysics("x.yaml", client=client, step=5.0)
    physics.set_rudder(60.0)          # beyond boat_msgs' range: clamped to 45
    physics.set_sail_angle(20.0)
    physics.step(); physics.step(); physics.step()
    (t0, a0), (t1, a1), (t2, a2) = client.steps
    assert (a0.rudder, a0.sail) == (0.0, 90.0) and (a1.rudder, a1.sail) == (0.0, 90.0)   # t 0 and 5: before the gun
    assert (a2.rudder, a2.sail) == (45.0, 20.0)                                          # t 10: the gun
    assert physics.timestep == 5.0 and physics.time == 15.0 and physics.start_time == 10.0
    assert physics.in_collision() is True


def test_no_hold():
    client = FakeClient()
    physics = ProtocolPhysics("x.yaml", client=client, step=1.0, hold_until_gun=False)
    physics.set_rudder(-10.0)
    physics.step()
    assert client.steps[0][1].rudder == -10.0
