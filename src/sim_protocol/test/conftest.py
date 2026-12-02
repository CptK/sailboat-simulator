import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                  # fake_sim
sys.path.insert(0, str(HERE.parents[0]))       # sim_protocol from this checkout when not installed

from fake_sim import FakeSim  # noqa: E402


@pytest.fixture
def fake():
    with FakeSim() as sim:
        yield sim


@pytest.fixture
def fake_cameras():
    with FakeSim(cameras=("onboard", "chase", "chart")) as sim:
        yield sim
