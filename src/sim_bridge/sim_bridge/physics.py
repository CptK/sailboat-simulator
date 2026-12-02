"""A protocol simulator (Unity, or any other behind docs/sim_protocol.md) as the navigation stack's physics.

    physics = ProtocolPhysics("scenarios/unity_sprint.yaml", step=0.04, options={"wave_height": 1.5})
    physics.set_rudder(10.0); physics.set_sail_angle(30.0)
    physics.step()                       # advances `step` seconds of simulated time
    status = physics.get_status()        # the keys SailboatSimulation.get_status() has

ProtocolPhysics has the methods of simulation.SailboatSimulation that the
stack's simulation side uses, so scripts/closed_loop.py and the sim_bridge node
drive it as they drive MuJoCo. Conversions are the spec's "Mapping to ROS".

No ROS imports here: closed_loop.py and tests use it as a plain module.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

from sim_protocol import SimClient
from sim_protocol.messages import Action, BoatState, Event, Observation

RUDDER_LIMIT = 45.0     # deg, boat_msgs RudderAngle range
SAIL_LIMIT = 90.0       # deg, boat_msgs SailAngle range


def opponent_start(scenario, offset: float = 14.0) -> dict:
    """The simulator's own bot as a second boat: `offset` metres to the right of ours, facing the first waypoint.

    An inline scenario has one start, so a second boat needs its own (as Unity's
    start slots: side by side, 14 m apart). `scenario` is a sim_protocol Scenario.
    """
    e, n = scenario.boat
    we, wn = scenario.waypoints[0]
    heading = math.degrees(math.atan2(we - e, wn - n)) % 360.0
    right = math.radians(heading + 90.0)
    return {"id": "bot", "controller": "builtin",
            "start": {"east": round(e + offset * math.sin(right), 2), "north": round(n + offset * math.cos(right), 2),
                      "heading": round(heading, 1)}}


def status_from_state(boat: BoatState, wind_source: str = "boat", mean_wind=None) -> dict[str, Any]:
    """A protocol boat state as SailboatSimulation.get_status() reports it (the keys the ROS side publishes).

    Args:
        boat: The boat's state from an observation.
        wind_source: "boat" (the true wind at the boat, gusts and shifts
            included, as a wind sensor on board measures it) or "mean" (the
            scenario's wind, `mean_wind`, as MuJoCo's constant wind).
        mean_wind: `observation.wind`, needed for wind_source "mean".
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
            near its start slot. The stack has no start logic yet (roadmap
            step 6); its controller would otherwise steer for a default
            heading as soon as it runs, often head to wind.
    """

    def __init__(self, scenario: str | Path | Mapping[str, Any], *, url: str = "ws://127.0.0.1:8765",
                 boat: str = "boat", step: float = 0.04, seed: int = 0,
                 options: Mapping[str, Any] | None = None, others: list | None = None,
                 wind_source: str = "boat", hold_until_gun: bool = True,
                 client: SimClient | None = None):
        self.client = client or SimClient(url)
        self.boat = boat
        self.timestep = step
        self.wind_source = wind_source
        self.loaded = self.client.load(scenario, boats=[boat, *(others or [])], seed=seed, options=options)
        self.observation: Observation = self.client.reset(seed)
        self.events: list[Event] = []
        self._rudder: float | None = None
        self._sail: float | None = None
        self.hold_until = (self.loaded.start_time or 0.0) if hold_until_gun else 0.0

    # ── what SailboatSimulation offers the stack ───────────────────────────

    def set_rudder(self, angle: float) -> None:
        self._rudder = max(-RUDDER_LIMIT, min(RUDDER_LIMIT, float(angle)))

    def set_sail_angle(self, angle: float) -> None:
        self._sail = max(0.0, min(SAIL_LIMIT, float(angle)))

    def step(self) -> Observation:
        if self.observation.time + 1e-9 < self.hold_until:
            action = Action(rudder=0.0, sail=SAIL_LIMIT)
        else:
            action = Action(rudder=self._rudder, sail=self._sail)
        self.observation = self.client.step(self.timestep, {self.boat: action})
        self.events.extend(self.observation.events)
        return self.observation

    def get_status(self) -> dict[str, Any]:
        return status_from_state(self.state, self.wind_source, self.observation.wind)

    def in_collision(self) -> bool:
        return self.state.aground

    # ── more than MuJoCo has ────────────────────────────────────────────────

    @property
    def state(self) -> BoatState:
        return self.observation.boats[self.boat]

    @property
    def time(self) -> float:
        return self.observation.time

    @property
    def start_time(self) -> float | None:
        """Seconds after reset of the start gun; None without a course."""
        return self.loaded.start_time

    def close(self) -> None:
        self.client.close()
