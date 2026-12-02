"""Integration tests against a running simulator server (Unity's), skipped when none is reachable.

Start the server (unity-sailboat README, "Simulator protocol server"), then

    pytest src/sim_protocol/test/test_unity.py -s          # SIM_URL=ws://host:port to point elsewhere

The tests assume Unity's built-in "sprint" scenario.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from sim_protocol import SimClient

URL = os.environ.get("SIM_URL", "ws://127.0.0.1:8765")
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _reachable() -> str | None:
    try:
        with SimClient(URL, timeout=10) as sim:
            return sim.hello.simulator
    except Exception:       # noqa: BLE001 - anything: no server to test against
        return None


SIMULATOR = _reachable()
pytestmark = [pytest.mark.unity,
              pytest.mark.skipif(SIMULATOR is None, reason=f"no simulator server at {URL}")]


def test_starter_bot_finishes_sprint(record_property):
    sys.path.insert(0, str(EXAMPLES))
    from starter_bot import StarterBot

    with SimClient(URL) as sim:
        loaded = sim.load("sprint", boats=["me"], options={"hazards": False})
        bot = StarterBot(sim.course, loaded.boats[0].limits)
        obs = sim.reset(seed=0)
        kinds = []
        while obs.time < 400 and not obs.boats["me"].race.finished:
            obs = sim.step(0.2, {"me": bot.act(obs, "me")})
            kinds += [e.kind for e in obs.events if e.boat == "me"]
    race = obs.boats["me"].race
    assert race.finished, f"not finished by t={obs.time} (next element {race.next})"
    assert [k for k in kinds if k in ("started", "rounded", "finished")] == \
        ["started", "rounded", "rounded", "rounded", "finished"]
    assert race.mark_touches == 0 and "aground" not in kinds
    record_property("finish_time", race.passed[-1])
    print(f"\nstarter bot finished Island Sprint in {race.passed[-1]:.1f} s race time")


def test_check_env_live():
    from gymnasium.utils.env_checker import check_env

    from sim_protocol.env import SailEnv

    env = SailEnv(URL, opponents=1)
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()


def test_same_seed_same_actions_same_observations():
    """Two episodes, the same seed and actions: identical observations (hazards on, a builtin bot racing)."""
    from sim_protocol.env import SailEnv

    env = SailEnv(URL, opponents=1, options={"hazards": True}, control_period=0.5)
    actions = np.random.default_rng(1).uniform(-1, 1, (240, 2)).astype(np.float32)
    try:
        def episode(seed):
            vectors, raw = [env.reset(seed=seed)[0]], [env.last_observation.model_dump(exclude={"re"})]
            for a in actions:
                vectors.append(env.step(a)[0])
                raw.append(env.last_observation.model_dump(exclude={"re"}))
            return np.stack(vectors), raw

        t0 = time.time()
        a_vec, a_raw = episode(7)
        b_vec, b_raw = episode(7)
        wall = time.time() - t0
        np.testing.assert_array_equal(a_vec, b_vec)
        first = next((i for i, (x, y) in enumerate(zip(a_raw, b_raw)) if x != y), None)
        assert first is None, f"observations differ from step {first}"
        c_vec, _ = episode(8)
        assert not np.array_equal(a_vec, c_vec), "another seed should give other weather"
        events = sum(len(o["events"]) for o in a_raw)
        print(f"\n{len(actions)} steps x 0.5 s, 2 boats, hazards on: identical twice "
              f"(t={a_raw[-1]['time']} s, {events} events; 3 episodes in {wall:.1f} s wall)")
    finally:
        env.close()


def test_realtime_receives_pushed_observations():
    with SimClient(URL, mode="realtime", realtime_factor=5, observe_hz=10) as sim:
        sim.load("sprint", boats=["blue", {"id": "red", "controller": "builtin"}], options={"hazards": False})
        sim.reset()
        sim.act({"blue": (0, 60)})
        t0 = time.time()
        pushed = []
        while time.time() - t0 < 3.0:
            pushed.append(sim.wait_observation(timeout=2))
        events = sim.poll_events()
        wall = time.time() - t0
        assert all(o.re is None and o.events == [] for o in pushed)
        assert len(pushed) >= 20, f"about 10 pushes a second, got {len(pushed)} in {wall:.1f} s"
        times = [o.time for o in pushed]
        assert times == sorted(times) and times[-1] > times[0]
        assert any(e.kind == "gun" for e in events), [e.kind for e in events]     # gun at 10 s sim = 2 s wall
        assert sim.latest_observation is pushed[-1] or sim.latest_observation.time >= pushed[-1].time
        print(f"\nreal time: {len(pushed)} pushed observations in {wall:.1f} s, "
              f"sim {times[0]:.1f}..{times[-1]:.1f} s, events {[e.kind for e in events]}")


def test_inline_scenario_with_buoys():
    scenario = {"map": "sprint", "boat": {"east": -45, "north": 0}, "wind": {"direction": 0, "speed": 8},
                "waypoints": [[145, 45], [-10, 40]], "buoys": [{"east": 70, "north": 16, "color": "yellow"}],
                "course": {"marks": {"pin": [0, 25], "committee": [0, -25], "top": [145, 32],
                                     "fin_a": [-20, 60], "fin_b": [-20, 20]},
                           "sequence": [{"start": ["pin", "committee"], "time": 5},
                                        {"round": "top", "side": "port"}, {"finish": ["fin_a", "fin_b"]}]}}
    with SimClient(URL) as sim:
        loaded = sim.load(scenario, name="sprint_short")
        assert loaded.scenario == "sprint_short" and loaded.course == scenario["course"]
        assert sim.course.buoy_points() == [(70, 16, 0.8)]
        obs = sim.reset()
        assert obs.race_clock == -5
