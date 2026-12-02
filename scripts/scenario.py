"""Scenario files: a map plus everything placed on it, as YAML.

The format and its checks live in the sim_protocol package
(src/sim_protocol/sim_protocol/scenario.py), so that the Python client checks
an inline scenario exactly as the navigation stack does. This module re-exports
it for the scripts here (``from scenario import load_scenario``); see that
module for the format.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# This checkout's copy first, so a sim_protocol installed elsewhere cannot
# change what the scripts here check.
sys.path.insert(0, str(REPO / "src" / "sim_protocol"))
from sim_protocol import scenario as _impl  # noqa: E402

# Everything, private helpers included (tests use _course): one implementation.
globals().update({k: v for k, v in vars(_impl).items()
                  if not k.startswith("__") and k not in ("REPO", "sys", "Path")})
