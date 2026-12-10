"""Steer by heading: the navigation stack's controller between your bot and the boat.

```python
from sim_protocol import SimClient
from sim_protocol.pilot import Autopilot

with SimClient() as sim:
    sim.load("sprint", boats=["me"])
    pilot = Autopilot(sim)                       # the controller for this simulator's boat
    obs = sim.reset()
    while not obs.boats["me"].race.finished:
        obs = pilot.step(0.5, {"me": 245.0})     # sail a compass heading of 245 deg for 0.5 s
```

Your bot decides a heading (and, if it wants, the sail); the autopilot turns it
into rudder and sail, as the ROS stack's controller_node does from
/planning/desired_heading. It runs the same code (src/controller): the LQR
rudder controller with the boat's config (resource/lqr/unity.yaml for the Unity
game, mujoco.yaml for MuJoCo) and the sail table (SailController).

The controller needs a faster loop than a bot: `step(seconds, ...)` advances in
control periods (0.04 s, two Unity ticks), recomputing rudder and sail from each
observation, and returns the last observation with every event of the whole
step. Lockstep only.

Needs this repository's src/controller (found next to src/sim_protocol, or
importable as `controller`) and scipy: pip install -e "src/sim_protocol[pilot]".
"""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from types import ModuleType
from typing import TYPE_CHECKING

from sim_protocol.messages import Action, BoatLimits, BoatState, Observation

if TYPE_CHECKING:
    from sim_protocol.client import SimClient

CONTROL_PERIOD = 0.04
"""Seconds between controller updates in `Autopilot.step` (protocol_bridge steps the same)."""

LQR_CONFIGS = {"unity-sailboat": "unity", "mujoco": "mujoco"}
"""The LQR config (src/controller/resource/lqr/<name>.yaml) for each simulator's boat, by
hello.simulator."""


def _import_controller() -> tuple[ModuleType, ModuleType, ModuleType]:
    """controller.lqr, .sail_controller, .utils: installed, or from the repository's src/controller.

    Raises:
        ImportError: Neither is there.
    """
    try:
        from controller import lqr, sail_controller, utils
    except ImportError:
        source = Path(__file__).resolve().parents[2] / "controller"
        if not (source / "controller" / "lqr.py").is_file():
            raise ImportError("sim_protocol.pilot needs the navigation stack's controller "
                              "(src/controller in the sailboat-simulator repository)") from None
        sys.path.insert(0, str(source))
        from controller import lqr, sail_controller, utils
    return lqr, sail_controller, utils


class HeadingController:
    """Rudder and sail for one boat from a desired heading: the stack's controller_node without ROS.

    Args:
        lqr_config: The boat's LQR config: a name in src/controller/resource/lqr/ ("unity",
            "mujoco") or a path to a YAML file.
        limits: The boat's limits (`loaded.boats[i].limits`): the commands are clipped to them.
            None: the protocol's ranges.

    Raises:
        ImportError: The controller or scipy is missing.
    """

    def __init__(self, lqr_config: str | Path = "unity", limits: BoatLimits | None = None) -> None:
        lqr, sail, utils = _import_controller()
        self._info_type = utils.ControllerInfo
        self.rudder_controller = lqr.LQRController(lqr.load_lqr_config(lqr_config))
        """controller.lqr.LQRController with the boat's config."""
        self.sail_controller = sail.SailController()
        """controller.sail_controller.SailController: the trim table."""
        self.rudder_max: float = float(limits.rudder_max) if limits is not None else 45.0
        """Degrees either way the rudder is clipped to."""
        self.boom_range: tuple[float, float] = (tuple(limits.boom_range) if limits is not None
                                                else (0.0, 90.0))
        """Degrees the sail is clipped to."""

    def rudder(self, boat: BoatState, heading: float) -> float:
        """The rudder (degrees, + = right) that turns `boat` to compass `heading` and holds it."""
        info = self._info_type(
            boat_heading=math.radians(boat.heading % 360.0),
            desired_heading=math.radians(heading % 360.0),
            boat_yaw_rate=math.radians(boat.yaw_rate),        # both + = clockwise
            boat_speed=boat.speed)
        rudder = self.rudder_controller.compute_action(info)
        return max(-self.rudder_max, min(self.rudder_max, rudder))

    def sail(self, boat: BoatState) -> float:
        """The sail (degrees, 0 = in) for the wind at the boat: the stack's trim table."""
        sail = self.sail_controller.compute_sail_angle(
            math.radians(boat.wind.direction), math.radians(boat.heading), boat.speed)
        low, high = self.boom_range
        return max(low, min(high, sail))

    def command(self, boat: BoatState, heading: float, sail: float | None = None) -> Action:
        """The action for `boat` to sail `heading`.

        Args:
            boat: The boat's state.
            heading: Compass degrees.
            sail: Degrees, instead of the trim table; None uses the table.
        """
        return Action(rudder=round(self.rudder(boat, heading), 3),
                      sail=round(self.sail(boat) if sail is None else sail, 3))


class Autopilot:
    """Sail the boats of a lockstep session by heading.

    Args:
        sim: A connected SimClient with a scenario loaded.
        lqr_config: The LQR config for every boat (default: the one for `sim.hello.simulator`).
        control_period: Simulated seconds between controller updates.

    `step(seconds, commands)` takes, per boat, any of:

    - a number: the compass heading to sail, sail trimmed by the table;
    - `{"heading": deg, "sail": deg}`: a heading, with the sail set by you (sail optional);
    - `{"rudder": deg, "sail": deg}` or `(rudder, sail)`: direct, as `SimClient.step`.

    A boat left out keeps the last command it was given. A heading holds until
    another command replaces it.

    Raises:
        RuntimeError: No scenario is loaded, or the session is in real time.
        ImportError: The controller or scipy is missing.
    """

    def __init__(self, sim: SimClient, lqr_config: str | Path | None = None,
                 control_period: float = CONTROL_PERIOD) -> None:
        if sim.loaded is None:
            raise RuntimeError("Autopilot: load a scenario first")
        if getattr(sim, "mode", "lockstep") != "lockstep":
            raise RuntimeError("Autopilot steers in lockstep only")
        if lqr_config is None:
            simulator = sim.hello.simulator if sim.hello is not None else ""
            lqr_config = LQR_CONFIGS.get(simulator, "unity")
        self.sim: SimClient = sim
        """The session it steps."""
        self.control_period: float = control_period
        """Simulated seconds between controller updates (rounded to whole ticks)."""
        self.controllers: dict[str, HeadingController] = {
            b.id: HeadingController(lqr_config, b.limits)
            for b in sim.loaded.boats if b.controller == "external"}
        """A controller per boat the client sails."""
        self.commands: dict[str, Any] = {}
        """The command each boat holds: a heading (with an optional sail) or rudder and sail."""

    def _parse(self, boat: str, command: Any) -> Any:
        """A command as held: {"heading", "sail"} for a heading, else as given.

        Raises:
            KeyError: A boat this client does not sail.
            ValueError: A heading command with other keys.
        """
        if boat not in self.controllers:
            raise KeyError(f"Autopilot: {boat!r} is not a boat this client sails")
        if isinstance(command, (int, float)):
            return {"heading": float(command), "sail": None}
        if isinstance(command, Mapping) and "heading" in command:
            unknown = set(command) - {"heading", "sail"}
            if unknown:
                raise ValueError(
                    f"Autopilot: a heading command takes heading and sail, not {sorted(unknown)}")
            return {"heading": float(command["heading"]),
                    "sail": None if command.get("sail") is None else float(command["sail"])}
        return command                                      # direct: rudder and sail

    def _actions(self, obs: Observation) -> dict[str, Any]:
        """Every held command as an action for this observation."""
        actions = {}
        for boat, command in self.commands.items():
            if (isinstance(command, dict) and "heading" in command
                    and set(command) <= {"heading", "sail"}):
                actions[boat] = self.controllers[boat].command(obs.boats[boat], command["heading"],
                                                               command["sail"])
            else:
                actions[boat] = command
        return actions

    def step(self, seconds: float, commands: Mapping[str, Any] | None = None) -> Observation:
        """Apply the commands, then advance, updating rudder and sail every control period.

        Args:
            seconds: Simulated seconds to advance.
            commands: Boat id to command (see the class docstring); boats left out keep theirs.

        Returns:
            The last observation, its `events` those of the whole step.
        """
        for boat, command in (commands or {}).items():
            self.commands[boat] = self._parse(boat, command)
        obs = self.sim.observe()                    # the state now, however the bot got here
        tick = self.sim.hello.tick if self.sim.hello is not None else 0.02
        period = max(tick, round(self.control_period / tick) * tick)
        n = max(1, round(seconds / period))
        events = []
        for i in range(n):
            dt = period if i < n - 1 else max(tick, seconds - period * (n - 1))
            obs = self.sim.step(dt, self._actions(obs))
            events.extend(obs.events)
        return obs.model_copy(update={"events": events})

    def reset(self, seed: int | None = None) -> Observation:
        """`sim.reset`, forgetting the commands."""
        self.commands.clear()
        return self.sim.reset(seed)
