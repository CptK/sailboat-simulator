"""A Gymnasium environment on the simulator protocol: one boat, a race course, lockstep.

    import gymnasium as gym
    from sim_protocol.env import SailEnv

    env = SailEnv("ws://127.0.0.1:8765", scenario="sprint", control_period=0.5)
    obs, info = env.reset(seed=1)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

Or ``gym.make("SailSim-v0", scenario="sprint")`` after ``import sim_protocol.env``.

**Action**: ``[rudder, sail]``. ``action_units="normalized"`` (default): both
in [-1, 1]; rudder -1..1 → −rudder_max..+rudder_max (+ = turn right), sail
-1..1 → the boat's boom range (−1 sheeted in, +1 eased fully). With
``action_units="degrees"``: the protocol's degrees, bounded by the boat's
limits from `loaded`. Out-of-bounds actions are clipped to the space.

**Observation**: a flat float32 vector, the fields in ``OBS_FIELDS`` (each
scaled to about [-1, 1] and clipped to its bounds), boat-centred: speed along
and across the bow, wind relative to the bow, the next course element and the
one after it as distance and relative bearing, the kind of the next element,
time to the gun, flags. With ``camera=...`` the observation is a Dict:
``{"state": vector, "image": uint8 (height, width, 3)}``.

**Reward**: ``ProgressReward`` (replaceable with ``reward_fn``).

**Episode**: terminated when the boat finishes or capsizes, truncated at
``max_time`` simulated seconds.

**Seeds**: ``reset(seed=s)`` resets the simulator with weather seed ``s``;
``reset()`` without a seed draws the weather seed from the env's RNG, so a
seeded first reset makes the whole sequence of episodes reproducible.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sim_protocol.client import DEFAULT_URL, SimClient
from sim_protocol.course import RaceCourse, bearing, distance_to, wrap180
from sim_protocol.messages import Action, BoatLimits, BoatState, Observation

__all__ = ["SailEnv", "ProgressReward", "OBS_FIELDS", "RewardFn"]

#: The observation vector: (name, low, high). Values are scaled as described and clipped to [low, high].
OBS_FIELDS: list[tuple[str, float, float]] = [
    ("speed_forward", -2.0, 4.0),      # velocity along the bow / 5 m/s
    ("speed_sideways", -2.0, 2.0),     # velocity across the bow, + = to starboard, / 5 m/s
    ("yaw_rate", -3.0, 3.0),           # deg/s / 30, + = turning right
    ("heel", -2.0, 2.0),               # deg / 45, + = starboard down; 0 where not modelled
    ("rudder", -1.0, 1.0),             # actual rudder / rudder_max
    ("sail", -1.0, 1.0),               # sail in force, -1 = boom_range min, +1 = max
    ("boom", -1.0, 1.0),               # actual boom / 90, + = to starboard; 0 where not modelled
    ("apparent_wind_sin", -1.0, 1.0),  # apparent wind angle (from the bow, + = from starboard)
    ("apparent_wind_cos", -1.0, 1.0),
    ("apparent_wind_speed", 0.0, 4.0), # m/s / 10
    ("true_wind_sin", -1.0, 1.0),      # true wind at the boat, the angle it comes from relative to the bow
    ("true_wind_cos", -1.0, 1.0),
    ("true_wind_speed", 0.0, 4.0),     # m/s / 10
    ("next_distance", 0.0, 10.0),      # m / 100 to the next element's point (mark, middle of a line)
    ("next_bearing_sin", -1.0, 1.0),   # its bearing relative to the bow, + = to starboard
    ("next_bearing_cos", -1.0, 1.0),
    ("after_distance", 0.0, 10.0),     # the element after it, from the next one (0 when there is none)
    ("after_bearing_sin", -1.0, 1.0),  # relative to the bow
    ("after_bearing_cos", -1.0, 1.0),
    ("next_is_start", 0.0, 1.0),
    ("next_is_round", 0.0, 1.0),
    ("next_is_gate", 0.0, 1.0),
    ("next_is_finish", 0.0, 1.0),
    ("next_side", -1.0, 1.0),          # a round: +1 port (mark to the left), -1 starboard; else 0
    ("time_to_gun", 0.0, 1.0),         # s / 60 until the start gun, 0 after it
    ("ocs", 0.0, 1.0),                 # over the start line early
    ("progress", 0.0, 1.0),            # elements passed / elements
    ("depth", 0.0, 1.0),               # m / 30 (1 where not modelled)
    ("aground", 0.0, 1.0),
    ("collision", 0.0, 1.0),
    ("capsized", 0.0, 1.0),
]
_KINDS = ("start", "round", "gate", "finish")

#: reward_fn(previous observation, observation, boat id, course, seconds) -> reward
RewardFn = Callable[[Observation, Observation, str, RaceCourse, float], float]


@dataclass
class ProgressReward:
    """The default reward, per step:

    - ``progress`` × metres gained towards the next element's point (mark or
      middle of a line) while that element stays the next one;
    - ``element`` for every element passed (start, rounding, gate), and
      ``finish`` on finishing;
    - minus ``collision`` per collision event, ``aground`` when running aground
      and ``aground_per_second`` while aground, ``capsize`` on capsizing,
      ``ocs`` for being over the line early.

    Change the weights (``SailEnv(reward_fn=ProgressReward(finish=200))``) or
    pass any function with the same signature.
    """
    progress: float = 0.1
    element: float = 10.0
    finish: float = 50.0
    collision: float = 5.0
    aground: float = 10.0
    aground_per_second: float = 1.0
    capsize: float = 50.0
    ocs: float = 5.0

    def __call__(self, prev: Observation, obs: Observation, boat: str, course: RaceCourse, seconds: float) -> float:
        before, after = prev.boats[boat], obs.boats[boat]
        reward = 0.0
        i = course.next_index(before)
        if i is not None and after.race.next == before.race.next:
            point = course.point(i)
            reward += self.progress * (distance_to(before, point) - distance_to(after, point))
        reward += self.element * max(0, after.race.next - before.race.next)
        if after.race.finished and not before.race.finished:
            reward += self.finish
        penalties = {"collision": self.collision, "aground": self.aground, "capsized": self.capsize,
                     "ocs": self.ocs}
        reward -= sum(penalties.get(e.kind, 0.0) for e in obs.events if e.boat == boat)
        if after.aground:
            reward -= self.aground_per_second * seconds
        return float(reward)


class SailEnv(gym.Env):
    """One externally controlled boat on a race course, optionally against the simulator's own bots.

    Args:
        url: The simulator's WebSocket.
        scenario: A built-in scenario name ("sprint"), a scenario YAML path or a dict (needs a course).
        boat: The id of the boat the agent sails.
        opponents: How many builtin boats to race (ids "bot1", ...; they take the
            scenario's next start slots), or a list of boat specs (dicts).
        options: `load` options; default ``{"hazards": False}`` (Unity: no barrels, whales, ...).
        control_period: Simulated seconds per env step (the action holds that long).
        max_time: Simulated seconds after reset at which an episode is truncated.
        action_units: "normalized" ([-1, 1] mapped to the boat's limits) or "degrees".
        camera: Add a camera image to the observation ("onboard", "chase", "chart"); needs cameras.
        image_size: (width, height) of that image.
        reward_fn: Replaces ``ProgressReward()``.
        render_mode: None or "rgb_array" (a "chase" image; needs cameras).
        client: An open SimClient to use instead of connecting (it is not closed by `close`).
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 4}

    def __init__(self, url: str = DEFAULT_URL, scenario: str | Mapping[str, Any] = "sprint", *,
                 boat: str = "agent", opponents: int | Sequence[Mapping[str, Any]] = 0,
                 options: Mapping[str, Any] | None = None, control_period: float = 0.5, max_time: float = 400.0,
                 action_units: str = "normalized", camera: str | None = None,
                 image_size: tuple[int, int] = (96, 96), reward_fn: RewardFn | None = None,
                 render_mode: str | None = None, client: SimClient | None = None):
        if action_units not in ("normalized", "degrees"):
            raise ValueError(f"action_units: 'normalized' or 'degrees', got {action_units!r}")
        if render_mode not in (None, *self.metadata["render_modes"]):
            raise ValueError(f"render_mode: None or 'rgb_array', got {render_mode!r}")
        self.boat = boat
        self.control_period = float(control_period)
        self.max_time = float(max_time)
        self.action_units = action_units
        self.camera = camera
        self.image_size = tuple(image_size)
        self.reward_fn: RewardFn = reward_fn or ProgressReward()
        self.render_mode = render_mode

        self._own_client = client is None
        self.client = client or SimClient(url, mode="lockstep", client="sim_protocol-gym/0.2")
        ticks = self.control_period / self.client.hello.tick
        if abs(ticks - round(ticks)) > 1e-6:
            warnings.warn(f"control_period {control_period} s is {ticks:g} ticks of {self.client.hello.tick} s; "
                          f"the simulator rounds each step to whole ticks", stacklevel=2)
        cameras = self.client.hello.cameras
        for wanted in filter(None, (camera, "chase" if render_mode else None)):
            if wanted not in cameras:
                self.close()
                raise ValueError(f"camera {wanted!r} needs a simulator with cameras; this one has {cameras or 'none'}")

        if isinstance(opponents, int):
            opponents = [{"id": f"bot{k + 1}", "controller": "builtin"} for k in range(opponents)]
        loaded = self.client.load(scenario, boats=[{"id": boat}, *opponents],
                                  options={"hazards": False} if options is None else options)
        if self.client.course is None:
            self.close()
            raise ValueError("SailEnv needs a scenario with a course")
        self.course: RaceCourse = self.client.course
        self.limits: BoatLimits = next(b.limits for b in loaded.boats if b.id == boat)

        lim = self.limits
        if action_units == "normalized":
            self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        else:
            self.action_space = spaces.Box(np.array([-lim.rudder_max, lim.boom_range[0]], dtype=np.float32),
                                           np.array([lim.rudder_max, lim.boom_range[1]], dtype=np.float32),
                                           dtype=np.float32)
        self._low = np.array([f[1] for f in OBS_FIELDS], dtype=np.float32)
        self._high = np.array([f[2] for f in OBS_FIELDS], dtype=np.float32)
        state_space = spaces.Box(self._low, self._high, dtype=np.float32)
        if camera:
            w, h = self.image_size
            self.observation_space = spaces.Dict(
                {"state": state_space, "image": spaces.Box(0, 255, shape=(h, w, 3), dtype=np.uint8)})
        else:
            self.observation_space = state_space
        self._obs: Observation | None = None

    # ── gymnasium API ───────────────────────────────────────────────────────

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        weather = seed if seed is not None else int(self.np_random.integers(0, 2**31 - 1))
        self._obs = self.client.reset(seed=weather)
        return self._observation(self._obs), self._info(self._obs, weather=weather)

    def step(self, action):
        if self._obs is None:
            raise RuntimeError("call reset() before step()")
        prev = self._obs
        obs = self.client.step(self.control_period, {self.boat: self.action_to_command(action)})
        self._obs = obs
        me = obs.boats[self.boat]
        reward = self.reward_fn(prev, obs, self.boat, self.course, obs.time - prev.time)
        terminated = bool(me.race.finished or me.capsized)
        truncated = bool(not terminated and obs.time >= self.max_time)
        return self._observation(obs), float(reward), terminated, truncated, self._info(obs)

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        w, h = self.image_size
        return self.client.render_array(self.boat, "chase", w, h)

    def close(self):
        if self._own_client and getattr(self, "client", None) is not None:
            self.client.close()

    # ── conversions ─────────────────────────────────────────────────────────

    def action_to_command(self, action) -> Action:
        """An action of the action space as the protocol's command, in degrees."""
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(2), self.action_space.low, self.action_space.high)
        lim = self.limits
        if self.action_units == "normalized":
            rudder = a[0] * lim.rudder_max
            low, high = lim.boom_range
            sail = low + (a[1] + 1.0) / 2.0 * (high - low)
        else:
            rudder, sail = a
        return Action(rudder=float(np.clip(rudder, -45, 45)), sail=float(np.clip(sail, 0, 90)))

    def command_to_action(self, rudder: float, sail: float) -> np.ndarray:
        """Degrees as an action of the action space (the inverse of action_to_command)."""
        lim = self.limits
        if self.action_units == "degrees":
            a = np.array([rudder, sail], dtype=np.float32)
        else:
            low, high = lim.boom_range
            a = np.array([rudder / lim.rudder_max, 2.0 * (sail - low) / (high - low) - 1.0], dtype=np.float32)
        return np.clip(a, self.action_space.low, self.action_space.high).astype(np.float32)

    def state_vector(self, obs: Observation) -> np.ndarray:
        """The flat observation vector (OBS_FIELDS) of the agent's boat."""
        b: BoatState = obs.boats[self.boat]
        lim = self.limits
        hdg = math.radians(b.heading)
        fwd = b.velocity.east * math.sin(hdg) + b.velocity.north * math.cos(hdg)
        side = b.velocity.east * math.cos(hdg) - b.velocity.north * math.sin(hdg)
        awa = math.radians(b.apparent_wind.angle)
        twa = math.radians(wrap180(b.wind.direction - b.heading))
        low, high = lim.boom_range
        n = len(self.course)
        i = self.course.next_index(b)
        nxt = [0.0, 0.0, 1.0]
        after = [0.0, 0.0, 1.0]
        kind = [0.0] * 4
        side_flag = 0.0
        if i is not None:
            p = self.course.point(i)
            rel = math.radians(wrap180(bearing((b.east, b.north), p) - b.heading))
            nxt = [distance_to(b, p) / 100.0, math.sin(rel), math.cos(rel)]
            kind[_KINDS.index(self.course.kind(i))] = 1.0
            side_flag = {"port": 1.0, "starboard": -1.0}.get(self.course.side(i), 0.0)
            if i + 1 < n:
                q = self.course.point(i + 1)
                rel2 = math.radians(wrap180(bearing(p, q) - b.heading))
                after = [math.dist(p, q) / 100.0, math.sin(rel2), math.cos(rel2)]
        clock = obs.race_clock
        values = [
            fwd / 5.0, side / 5.0, b.yaw_rate / 30.0, (b.heel or 0.0) / 45.0,
            b.rudder / lim.rudder_max, 2.0 * (b.sail - low) / (high - low) - 1.0, (b.boom or 0.0) / 90.0,
            math.sin(awa), math.cos(awa), b.apparent_wind.speed / 10.0,
            math.sin(twa), math.cos(twa), b.wind.speed / 10.0,
            *nxt, *after, *kind, side_flag,
            max(0.0, -clock) / 60.0 if clock is not None else 0.0,
            float(b.race.ocs), min(b.race.next, n) / n,
            min(b.depth, 30.0) / 30.0 if b.depth is not None else 1.0,
            float(b.aground), float(b.collision), float(b.capsized),
        ]
        return np.clip(np.asarray(values, dtype=np.float32), self._low, self._high)

    def _observation(self, obs: Observation):
        state = self.state_vector(obs)
        if not self.camera:
            return state
        w, h = self.image_size
        return {"state": state, "image": self.client.render_array(self.boat, self.camera, w, h)}

    def _info(self, obs: Observation, **extra) -> dict:
        b = obs.boats[self.boat]
        return {"time": obs.time, "race_clock": obs.race_clock, "next": b.race.next, "finished": b.race.finished,
                "events": [e.model_dump() for e in obs.events], **extra}

    @property
    def last_observation(self) -> Observation | None:
        """The simulator's full observation of the last reset or step (every boat, the events)."""
        return self._obs


if "SailSim-v0" not in gym.registry:
    gym.register(id="SailSim-v0", entry_point="sim_protocol.env:SailEnv")
