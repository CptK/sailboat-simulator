"""Sail a simulated boat from Python: the simulator protocol's client and tools, without ROS.

The [simulator protocol][sim-protocol-page] is how simulators and their users talk: a WebSocket,
JSON messages, one session at a time, in lockstep or in real time. Unity's sailing game serves
it. This repository's MuJoCo simulation does not: it is the standalone simulator behind the ROS
stack.

## How it fits together

SimClient connects to a simulator, loads a scenario, steps time and sends rudder and sail; every
message is checked against the protocol's models. On top of it are what a bot or a training
script needs: course and land geometry, an Autopilot that steers by heading with the navigation
stack's own controller, and a Gymnasium environment (SailEnv). The package also holds two things
the ROS side shares: the scenario format with its checks (the scripts import it through
scripts/scenarios/scenario.py), and the sensor profiles that say what a policy may know (protocol_bridge publishes by them).

The guide to all of it, with the Gymnasium observation and reward and a starter bot, is the
[Python client and Gym][sim_protocol-sail-a-simulated-boat-from-python] page.

## Connect and sail

```python
from sim_protocol import SimClient, bearing_to, wrap180

with SimClient("ws://127.0.0.1:8765") as sim:          # connects and says hello
    sim.load("sprint", boats=["me"])                    # a scenario the simulator knows
    obs = sim.reset(seed=1)
    while not obs.boats["me"].race.finished and obs.time < 300:
        me = obs.boats["me"]
        target = sim.course.next_point(me)              # the mark or line to pass next
        turn = wrap180(bearing_to(me, target) - me.heading)
        obs = sim.step(0.2, {"me": (max(-30.0, min(30.0, turn)), 60.0)})   # rudder, sail
```

This bot steers straight at each mark, so it stalls when one lies upwind;
examples/starter_bot.py tacks.

## Without a simulator

The scenario format and the models need neither a simulator nor websockets:

```python
from sim_protocol.scenario import load_scenario

scenario = load_scenario("landgraben_race")             # a name in scenarios/, or a path
print(scenario.map, [element.kind for element in scenario.course.sequence])
```

## Install

    pip install -e src/sim_protocol                 # client: pydantic, websockets, pyyaml, numpy
    pip install -e "src/sim_protocol[gym]"          # + gymnasium and pillow, for SailEnv
    pip install -e "src/sim_protocol[pilot]"        # + scipy, for the Autopilot

Positions are metres east and north, angles compass degrees, and the wind is given as the
direction it blows from (see [Conventions][conventions-page]).
"""

from sim_protocol.messages import *  # noqa: F401,F403
from sim_protocol.messages import __all__ as _messages_all
from sim_protocol.course import (  # noqa: F401
    RaceCourse, bearing, bearing_to, distance_to, wrap180)
from sim_protocol.sensors import SensorProfile  # noqa: F401

_CLIENT = ("DEFAULT_URL", "ProtocolViolation", "SimClient", "SimConnectionClosed", "SimError",
           "check_scenario", "image_array", "image_bytes", "image_pil")
"""Names from sim_protocol.client, imported on first use so that the models and the scenario
format work without websockets."""

__all__ = [*_messages_all, *_CLIENT, "RaceCourse", "SensorProfile", "bearing", "bearing_to",
           "distance_to", "wrap180"]


def __getattr__(name: str) -> object:
    """The client's names, imported from sim_protocol.client on first use.

    Raises:
        AttributeError: Any other name.
    """
    if name in _CLIENT:
        from sim_protocol import client
        return getattr(client, name)
    raise AttributeError(f"module 'sim_protocol' has no attribute {name!r}")
