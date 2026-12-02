"""The simulator protocol (docs/sim_protocol.md): message models, a client, a Gymnasium environment.

A plain Python package without ROS (pip install -e src/sim_protocol), for
hackathon bots, training code and later the ROS adapter:

- ``sim_protocol.messages`` (also exported here): the messages as pydantic models.
- ``sim_protocol.client``: ``SimClient``, a synchronous client (exported here).
- ``sim_protocol.course``: course geometry for bots (exported here).
- ``sim_protocol.scenario``: the scenario file format and its checks.
- ``sim_protocol.sensors``: what a policy may know (sensors, chart, instruction): ``view``, ``chart``.
- ``sim_protocol.env``: ``SailEnv``, a Gymnasium environment (pip install 'sim-protocol[gym]').

The client is imported on first use, so that ``sim_protocol.scenario`` and the
models work without websockets (scripts/scenario.py imports this package).
"""

from sim_protocol.messages import *  # noqa: F401,F403
from sim_protocol.messages import __all__ as _messages_all
from sim_protocol.course import RaceCourse, bearing, bearing_to, distance_to, wrap180  # noqa: F401
from sim_protocol.sensors import SensorProfile  # noqa: F401

_CLIENT = ("DEFAULT_URL", "ProtocolViolation", "SimClient", "SimConnectionClosed", "SimError", "check_scenario",
           "image_array", "image_bytes", "image_pil")

__all__ = [*_messages_all, *_CLIENT, "RaceCourse", "SensorProfile", "bearing", "bearing_to", "distance_to",
           "wrap180"]


def __getattr__(name):
    if name in _CLIENT:
        from sim_protocol import client
        return getattr(client, name)
    raise AttributeError(f"module 'sim_protocol' has no attribute {name!r}")
