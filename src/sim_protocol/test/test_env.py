"""SailEnv against the fake simulator: the Gymnasium contract, conversions, reward."""

import math

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")
from gymnasium.utils.env_checker import check_env  # noqa: E402

from sim_protocol import SimClient  # noqa: E402
from sim_protocol.env import OBS_FIELDS, ProgressReward, SailEnv  # noqa: E402
from sim_protocol.messages import parse_sim  # noqa: E402

FIELD = {name: i for i, (name, _, _) in enumerate(OBS_FIELDS)}


@pytest.mark.parametrize("units", ["normalized", "degrees"])
def test_check_env(fake, units):
    env = SailEnv(fake.url, action_units=units, opponents=1)
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()


def test_check_env_with_camera(fake_cameras):
    env = SailEnv(fake_cameras.url, camera="onboard", image_size=(32, 24), render_mode="rgb_array")
    try:
        check_env(env)
        obs, _ = env.reset(seed=0)
        assert obs["image"].shape == (24, 32, 3) and obs["state"].shape == (len(OBS_FIELDS),)
        assert env.render().shape == (24, 32, 3)
    finally:
        env.close()


def test_camera_needs_cameras(fake):
    with pytest.raises(ValueError, match="cameras"):
        SailEnv(fake.url, camera="onboard")


def test_gym_make(fake):
    env = gym.make("SailSim-v0", url=fake.url, control_period=1.0)
    try:
        obs, info = env.reset(seed=1)
        assert env.observation_space.contains(obs) and info["time"] == 0
    finally:
        env.close()


def test_action_mapping(fake):
    env = SailEnv(fake.url)
    try:
        assert env.action_to_command([1, -1]).model_dump() == {"rudder": 35.0, "sail": 5.0}
        assert env.action_to_command([-1, 1]).model_dump() == {"rudder": -35.0, "sail": 85.0}
        assert env.action_to_command([0, 0]).model_dump() == {"rudder": 0.0, "sail": 45.0}
        assert env.action_to_command([7, -9]).model_dump() == {"rudder": 35.0, "sail": 5.0}     # clipped
        np.testing.assert_allclose(env.command_to_action(-17.5, 65), [-0.5, 0.5])
    finally:
        env.close()
    env = SailEnv(fake.url, action_units="degrees")
    try:
        np.testing.assert_array_equal(env.action_space.low, [-35, 5])
        assert env.action_to_command([10, 30]).model_dump() == {"rudder": 10.0, "sail": 30.0}
        env.reset(seed=0)
        env.step(np.array([20, 70], dtype=np.float32))
        b = env.last_observation.boats["agent"]
        assert (b.rudder, b.sail) == (20, 70)
    finally:
        env.close()


def test_observation_vector(fake):
    env = SailEnv(fake.url, control_period=1.0)
    try:
        obs, _ = env.reset(seed=3)                      # fake wind: 0 + 3 % 7 - 3 = 0
        b = env.last_observation.boats["agent"]
        assert (b.east, b.north, b.heading) == (-45, 0, 90)
        # wind from the north, boat heading east: the wind comes from 90 deg to port
        assert obs[FIELD["true_wind_sin"]] == pytest.approx(-1) and obs[FIELD["true_wind_cos"]] == pytest.approx(0,
                                                                                                         abs=1e-6)
        # the start line's middle (0, 0) is 45 m dead ahead
        assert obs[FIELD["next_distance"]] == pytest.approx(0.45)
        assert obs[FIELD["next_bearing_cos"]] == pytest.approx(1)
        # after it Mark 1 (145, 32): from the line's middle, bearing ~77.6 deg, 12.6 deg left of the bow
        assert obs[FIELD["after_distance"]] == pytest.approx(math.hypot(145, 32) / 100, rel=1e-5)
        assert math.degrees(math.atan2(obs[FIELD["after_bearing_sin"]], obs[FIELD["after_bearing_cos"]])) == \
            pytest.approx(math.degrees(math.atan2(145, 32)) - 90, abs=1e-3)
        assert obs[FIELD["next_is_start"]] == 1 and obs[FIELD["next_side"]] == 0
        assert obs[FIELD["time_to_gun"]] == pytest.approx(10 / 60)
        assert obs[FIELD["sail"]] == 0 and obs[FIELD["depth"]] == 1     # 45 deg = middle of 5..85; depth null
        for _ in range(4):
            obs, *_ = env.step(env.command_to_action(0, 60))
        assert obs[FIELD["speed_forward"]] > 0.2 and abs(obs[FIELD["speed_sideways"]]) < 1e-5
        assert env.observation_space.contains(obs)
    finally:
        env.close()


def test_same_seed_same_actions_same_observations(fake):
    env = SailEnv(fake.url, control_period=0.5)
    try:
        actions = np.random.default_rng(0).uniform(-1, 1, (40, 2)).astype(np.float32)

        def episode(seed):
            obs, _ = env.reset(seed=seed)
            out = [obs]
            for a in actions:
                out.append(env.step(a)[0])
            return np.stack(out)

        a, b = episode(5), episode(5)
        np.testing.assert_array_equal(a, b)
        assert not np.array_equal(a, episode(6))          # another weather seed, other wind
    finally:
        env.close()


def test_unseeded_resets_draw_from_the_env_rng(fake):
    env = SailEnv(fake.url)
    try:
        seeds = [env.reset(seed=11)[1]["weather"]] + [env.reset()[1]["weather"] for _ in range(3)]
        again = [env.reset(seed=11)[1]["weather"]] + [env.reset()[1]["weather"] for _ in range(3)]
        assert seeds == again and seeds[0] == 11 and len(set(seeds)) == 4
    finally:
        env.close()


def test_episode_ends(fake):
    env = SailEnv(fake.url, control_period=2.0, max_time=10.0)
    try:
        env.reset(seed=0)
        for _ in range(4):
            _, _, terminated, truncated, _ = env.step(env.command_to_action(0, 45))
            assert not terminated and not truncated
        _, _, terminated, truncated, info = env.step(env.command_to_action(0, 45))
        assert truncated and not terminated and info["time"] == pytest.approx(10)
    finally:
        env.close()


def test_control_period_off_the_tick_warns(fake):
    with pytest.warns(UserWarning, match="ticks"):
        SailEnv(fake.url, control_period=0.25).close()     # 12.5 ticks of 0.02 s


def test_env_on_a_shared_client(fake):
    with SimClient(fake.url) as client:
        env = SailEnv(client=client, boat="me")
        env.reset(seed=0)
        env.close()                                       # not its client: still open
        assert client.observe().time == 0


# ── reward ───────────────────────────────────────────────────────────────────

def _obs(east, nxt=0, finished=False, aground=False, events=(), time=0.0):
    boat = {"east": east, "north": 0, "heading": 90, "speed": 0, "velocity": {"east": 0, "north": 0},
            "yaw_rate": 0, "heel": None, "rudder": 0, "sail": 45, "boom": None,
            "wind": {"direction": 0, "speed": 5}, "apparent_wind": {"angle": -90, "speed": 5}, "depth": None,
            "aground": aground, "collision": False, "capsized": False,
            "race": {"next": nxt, "ocs": False, "finished": finished, "passed": [None] * 3, "mark_touches": 0}}
    return parse_sim({"type": "observe", "time": time, "race_clock": 0, "wind": {"direction": 0, "speed": 5},
                      "boats": {"a": boat}, "events": list(events)})


@pytest.fixture
def course():
    from sim_protocol.course import RaceCourse
    from sim_protocol.scenario import parse_course
    c = parse_course({"marks": {"p": [100, -10], "q": [100, 10], "m": [300, 0]},
                      "sequence": [{"start": ["p", "q"]}, {"round": "m", "side": "port"}, {"finish": ["p", "q"]}]})
    return RaceCourse(c.marks, c.sequence, c.start_time, c.rounding_radius)


def test_reward_progress_elements_and_penalties(course):
    r = ProgressReward()
    assert r(_obs(0), _obs(10), "a", course, 1.0) == pytest.approx(1.0)        # 10 m closer to (100, 0)
    assert r(_obs(10), _obs(0), "a", course, 1.0) == pytest.approx(-1.0)
    assert r(_obs(95), _obs(105, nxt=1), "a", course, 1.0) == pytest.approx(10)  # passed the start, no progress term
    assert r(_obs(95, nxt=2), _obs(105, nxt=3, finished=True), "a", course, 1.0) == pytest.approx(60)
    hit = [{"time": 1, "kind": "collision", "boat": "a", "other": "buoy"},
           {"time": 1, "kind": "collision", "boat": "b", "other": "a"}]
    assert r(_obs(0), _obs(0, events=hit), "a", course, 1.0) == pytest.approx(-5)
    ground = [{"time": 1, "kind": "aground", "boat": "a"}]
    assert r(_obs(0), _obs(0, aground=True, events=ground), "a", course, 0.5) == pytest.approx(-10.5)
    assert ProgressReward(progress=1.0)(_obs(0), _obs(10), "a", course, 1.0) == pytest.approx(10)


def test_custom_reward(fake):
    calls = []

    def reward(prev, obs, boat, course, seconds):
        calls.append((boat, seconds))
        return -1.0

    env = SailEnv(fake.url, reward_fn=reward, boat="me", control_period=0.3)
    try:
        env.reset(seed=0)
        _, r, *_ = env.step(env.action_space.sample())
        assert r == -1.0 and calls == [("me", pytest.approx(0.3))]
    finally:
        env.close()
