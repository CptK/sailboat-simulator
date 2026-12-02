"""Autopilot: steering by heading with the navigation stack's controller (src/controller)."""

import pytest

pytest.importorskip("scipy")

from sim_protocol import SimClient, wrap180  # noqa: E402
from sim_protocol.pilot import Autopilot, HeadingController  # noqa: E402


def test_turns_to_and_holds_a_heading(fake):
    with SimClient(fake.url) as sim:
        sim.load("sprint", boats=["me"])
        pilot = Autopilot(sim, lqr_config="unity")
        obs = pilot.reset()
        assert obs.boats["me"].heading == 90
        for _ in range(60):                                      # 30 s
            obs = pilot.step(0.5, {"me": 180.0})
        assert abs(wrap180(obs.boats["me"].heading - 180.0)) < 5
        me = obs.boats["me"]
        assert 5 <= me.sail <= 85 and abs(me.rudder) <= 35      # within the boat's limits


def test_steps_in_control_periods_and_keeps_every_event(fake):
    with SimClient(fake.url) as sim:
        sim.load("sprint", boats=["me"])
        pilot = Autopilot(sim)
        pilot.reset()
        fake.received.clear()
        obs = pilot.step(1.0, {"me": 120.0})
        steps = [m for m in fake.received if m["type"] == "step"]
        assert len(steps) == 25 and all(m["seconds"] == pytest.approx(0.04) for m in steps)
        assert obs.time == pytest.approx(1.0)
        obs = pilot.step(12.0)                                   # past the gun (10 s): the event is kept
        assert "gun" in [e.kind for e in obs.events]


def test_sail_override_and_direct_commands(fake):
    with SimClient(fake.url) as sim:
        sim.load("sprint", boats=["me"])
        pilot = Autopilot(sim)
        pilot.reset()
        obs = pilot.step(0.2, {"me": {"heading": 100.0, "sail": 30.0}})
        assert obs.boats["me"].sail == 30
        obs = pilot.step(0.2, {"me": (7.0, 60.0)})               # rudder, sail: passed through
        assert obs.boats["me"].rudder == 7 and obs.boats["me"].sail == 60
        obs = pilot.step(0.2, {"me": {"rudder": -3.0, "sail": 50.0}})
        assert obs.boats["me"].rudder == -3


def test_refuses_boats_it_does_not_sail(fake):
    with SimClient(fake.url) as sim:
        sim.load("sprint", boats=["me", {"id": "bot", "controller": "builtin"}])
        pilot = Autopilot(sim)
        pilot.reset()
        with pytest.raises(KeyError):
            pilot.step(0.2, {"bot": 90.0})
        with pytest.raises(ValueError):
            pilot.step(0.2, {"me": {"heading": 90.0, "rudder": 3.0}})


def test_rudder_sign_and_clip(fake):
    with SimClient(fake.url) as sim:
        loaded = sim.load("sprint", boats=["me"])
        boat = sim.reset().boats["me"]                           # heading 90, still
        hc = HeadingController("unity", loaded.boats[0].limits)
        assert hc.rudder(boat, 120.0) > 0                        # to starboard: + rudder
        assert hc.rudder(boat, 60.0) < 0
        assert abs(hc.rudder(boat, 270.0 - 1)) <= 35
