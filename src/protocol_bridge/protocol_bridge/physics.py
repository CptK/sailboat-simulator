"""A protocol simulator (the Unity game, or any other) as the navigation stack's physics.

```python
from protocol_bridge.physics import ProtocolPhysics

physics = ProtocolPhysics("scenarios/unity_sprint.yaml", options={"wave_height": 1.5})
physics.set_rudder(10.0)
physics.set_sail_angle(30.0)
physics.step()                       # advances `step` seconds of simulated time
status = physics.get_status()        # the keys SailboatSimulation.get_status() has
physics.close()
```

ProtocolPhysics has the methods of mujoco_sim.SailboatSimulation that the stack's simulation side
uses, so scripts/sim/closed_loop.py and protocol_bridge_node drive it as they drive MuJoCo. The
conversions are those of the protocol spec's "Mapping to ROS and to Unity". There are no ROS
imports here: closed_loop.py and the tests use it as a plain module.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

from sim_protocol import SimClient
from sim_protocol.messages import Action, BoatState, Event, Loaded, Observation, Wind
from sim_protocol.scenario import Scenario

RUDDER_LIMIT = 45.0
"""Degrees either way: the range of boat_msgs RudderAngle and of the protocol."""
SAIL_LIMIT = 90.0
"""Degrees: the range of boat_msgs SailAngle and of the protocol; the sail fully eased."""


def opponent_start(scenario: Scenario, offset: float = 14.0) -> dict:
    """The simulator's own bot as a second boat, beside ours, facing the first waypoint.

    An inline scenario has one start, so a second boat needs its own, as Unity's start slots are:
    side by side, 14 m apart.

    Args:
        scenario: The scenario our boat starts in.
        offset: Metres to the right of our boat's start.

    Returns:
        A boat spec for `load`: id "bot", controller "builtin", and its start.
    """
    e, n = scenario.boat
    we, wn = scenario.waypoints[0]
    heading = math.degrees(math.atan2(we - e, wn - n)) % 360.0
    right = math.radians(heading + 90.0)
    return {"id": "bot", "controller": "builtin",
            "start": {"east": round(e + offset * math.sin(right), 2),
                      "north": round(n + offset * math.cos(right), 2),
                      "heading": round(heading, 1)}}


def status_from_state(boat: BoatState, wind_source: str = "boat",
                      mean_wind: Wind | None = None) -> dict[str, Any]:
    """A protocol boat state as SailboatSimulation.get_status() reports it.

    Args:
        boat: The boat's state from an observation.
        wind_source: "boat" (the true wind at the boat, gusts and shifts
            included, as a wind sensor on board measures it) or "mean" (the
            scenario's wind, `mean_wind`, as MuJoCo's constant wind).
        mean_wind: `observation.wind`, needed for wind_source "mean".

    Returns:
        The keys the ROS side publishes: x, y (metres east and north), heading (compass
        degrees), vel_x, vel_y, speed (m/s), speed_knots, yaw_rate (rad/s, + = clockwise),
        rudder, sail_angle, boom_angle (degrees), wind_dir, wind_speed, wind_knots, and collision
        (aground).
    """
    wind = boat.wind if wind_source == "boat" or mean_wind is None else mean_wind
    return {
        "x": boat.east,
        "y": boat.north,
        "heading": boat.heading % 360.0,
        "vel_x": boat.velocity.east,
        "vel_y": boat.velocity.north,
        "speed": boat.speed,
        "speed_knots": boat.speed * 1.944,
        # BoatInfo.yaw_rate: rad/s, + = clockwise as the MuJoCo simulation publishes it
        "yaw_rate": math.radians(boat.yaw_rate),
        "rudder": boat.rudder,
        "sail_angle": boat.sail,
        "boom_angle": boat.boom,
        "wind_dir": wind.direction % 360.0,
        "wind_speed": wind.speed,
        "wind_knots": wind.speed * 1.944,
        # /sense/collision is contact with land: the protocol's aground
        "collision": boat.aground,
    }


class ProtocolPhysics:
    """One boat of a protocol simulator, stepped in lockstep.

    Args:
        scenario: A scenario file (sent inline) or a name the simulator knows.
        url: The simulator's WebSocket.
        boat: The id of the boat the stack sails.
        step: Simulated seconds per `step()`; a multiple of the simulator's
            tick (Unity 0.02 s). Commands take effect at step boundaries.
        seed: Weather seed (gusts, shifts, waves).
        options: `load` options, e.g. {"hazards": False, "wave_height": 1.5}.
        others: Further boats, as `load` takes them, e.g.
            [{"id": "bot", "controller": "builtin"}] for the simulator's own bot.
        wind_source: See `status_from_state`.
        hold_until_gun: Until the start gun, ignore the stack's commands and
            keep the rudder centred and the sail fully eased: the boat waits
            near its start slot. The stack has no start logic yet; its
            controller would otherwise steer for a default heading as soon as
            it runs, often head to wind.
        client: A connected SimClient to use instead of connecting to url.

    Raises:
        ConnectionRefusedError: No simulator listens at url.
        SimError: The simulator refused the scenario, or it failed its checks.
    """

    def __init__(self, scenario: str | Path | Mapping[str, Any], *,
                 url: str = "ws://127.0.0.1:8765",
                 boat: str = "boat", step: float = 0.04, seed: int = 0,
                 options: Mapping[str, Any] | None = None, others: list | None = None,
                 wind_source: str = "boat", hold_until_gun: bool = True,
                 client: SimClient | None = None) -> None:
        self.client: SimClient = client or SimClient(url)
        """The session with the simulator."""
        self.boat: str = boat
        """The id of the boat the stack sails."""
        self.timestep: float = step
        """Simulated seconds per step()."""
        self.wind_source: str = wind_source
        """"boat" or "mean"; see status_from_state."""
        self.loaded: Loaded = self.client.load(scenario, boats=[boat, *(others or [])], seed=seed,
                                               options=options)
        """The simulator's answer to the load: boats, course, land, start time."""
        self.observation: Observation = self.client.reset(seed)
        """The latest observation, every boat's state."""
        self.events: list[Event] = []
        """Every event since the start, in order."""
        self._rudder: float | None = None
        self._sail: float | None = None
        self.hold_until: float = (self.loaded.start_time or 0.0) if hold_until_gun else 0.0
        """Simulated seconds until which the stack's commands are ignored (the start gun)."""

    # ── what SailboatSimulation offers the stack ───────────────────────────

    def set_rudder(self, angle: float) -> None:
        """The rudder for the next steps, degrees (+ = turn right), clipped to ±RUDDER_LIMIT."""
        self._rudder = max(-RUDDER_LIMIT, min(RUDDER_LIMIT, float(angle)))

    def set_sail_angle(self, angle: float) -> None:
        """The sail (maximum boom angle) for the next steps, degrees, clipped to [0, SAIL_LIMIT]."""
        self._sail = max(0.0, min(SAIL_LIMIT, float(angle)))

    def step(self) -> Observation:
        """Send the commands and advance timestep seconds; before the gun, hold the boat.

        Returns:
            The new observation (also self.observation); its events are added to self.events.
        """
        if self.observation.time + 1e-9 < self.hold_until:
            action = Action(rudder=0.0, sail=SAIL_LIMIT)
        else:
            action = Action(rudder=self._rudder, sail=self._sail)
        self.observation = self.client.step(self.timestep, {self.boat: action})
        self.events.extend(self.observation.events)
        return self.observation

    def get_status(self) -> dict[str, Any]:
        """Our boat's state with SailboatSimulation's keys; see status_from_state."""
        return status_from_state(self.state, self.wind_source, self.observation.wind)

    def in_collision(self) -> bool:
        """Whether the boat is aground (MuJoCo's collision is contact with land)."""
        return self.state.aground

    # ── more than MuJoCo has ────────────────────────────────────────────────

    @property
    def state(self) -> BoatState:
        """Our boat's state in the latest observation."""
        return self.observation.boats[self.boat]

    @property
    def time(self) -> float:
        """Simulated seconds since the reset."""
        return self.observation.time

    @property
    def start_time(self) -> float | None:
        """Seconds after reset of the start gun; None without a course."""
        return self.loaded.start_time

    def close(self) -> None:
        """End the session."""
        self.client.close()
