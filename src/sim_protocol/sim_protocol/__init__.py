"""The simulator protocol (docs/sim_protocol.md): message models, no transport yet.

A plain Python package, not built by colcon, so that hackathon and training
code can use it without ROS.
"""

from sim_protocol.messages import *  # noqa: F401,F403
from sim_protocol.messages import __all__  # noqa: F401
