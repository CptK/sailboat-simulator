"""A Gymnasium environment on the simulator protocol: one boat, a race course, lockstep.

```python
from sim_protocol.env import SailEnv

env = SailEnv("ws://127.0.0.1:8765", scenario="sprint", control_period=0.5)
obs, info = env.reset(seed=1)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

Or ``gym.make("SailSim-v0", scenario="sprint")`` after ``import sim_protocol.env``. It needs
gymnasium: pip install 'sim-protocol[gym]'. The README (the Python client page) has the
observation table and the reward terms.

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

**Sensors**: a scenario's ``sensors`` / ``chart`` / ``instruction`` (or the
``sensors=`` argument) limit the observation to what the policy may know
(sim_protocol.sensors): the vector keeps only the fields whose sensors and
chart items the profile has (``env.obs_fields``), ``"image"`` comes from the
profile's camera, ``"instruction"`` is a Text space. ``vla``: ``{"image",
"instruction"}``. Reward, termination and judging still use the full state;
``env.unwrapped.full_observation`` holds it, for the harness only.

**Reward**: ``ProgressReward`` (replaceable with ``reward_fn``).

**Episode**: terminated when the boat finishes or capsizes, truncated at
``max_time`` simulated seconds.

**Seeds**: ``reset(seed=s)`` resets the simulator with weather seed ``s``;
``reset()`` without a seed draws the weather seed from the env's RNG, so a
seeded first reset makes the whole sequence of episodes reproducible.
"""

from __future__ import annotations

import math
import string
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
from sim_protocol.sensors import SensorProfile, view

__all__ = ["SailEnv", "ProgressReward", "OBS_FIELDS", "OBS_NEEDS", "RewardFn"]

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
    ("true_wind_sin", -1.0, 1.0),      # true wind at the boat: where it comes from, from the bow
    ("true_wind_cos", -1.0, 1.0),
    ("true_wind_speed", 0.0, 4.0),     # m/s / 10
    ("next_distance", 0.0, 10.0),      # m / 100 to the next element's point (mark, line middle)
    ("next_bearing_sin", -1.0, 1.0),   # its bearing relative to the bow, + = to starboard
    ("next_bearing_cos", -1.0, 1.0),
    ("after_distance", 0.0, 10.0),     # the element after it, from the next one (0 if none)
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
"""The observation vector: (name, low, high). Values are scaled as the comments say and clipped
to [low, high]."""
_KINDS = ("start", "round", "gate", "finish")

_NEXT = ("gps", "compass", "race", "chart.marks")    # where the next element is, from the bow
OBS_NEEDS: dict[str, tuple[str, ...]] = {
    "speed_forward": ("gps", "compass"), "speed_sideways": ("gps", "compass"),
    "yaw_rate": ("compass",), "heel": ("compass",),
    "rudder": ("rig",), "sail": ("rig",), "boom": ("rig",),
    "apparent_wind_sin": ("wind",), "apparent_wind_cos": ("wind",),
    "apparent_wind_speed": ("wind",),
    "true_wind_sin": ("wind", "compass"), "true_wind_cos": ("wind", "compass"),
    "true_wind_speed": ("wind",),
    "next_distance": _NEXT, "next_bearing_sin": _NEXT, "next_bearing_cos": _NEXT,
    "after_distance": ("race", "chart.marks"),
    "after_bearing_sin": ("compass", "race", "chart.marks"),
    "after_bearing_cos": ("compass", "race", "chart.marks"),
    "next_is_start": ("race", "chart.marks"), "next_is_round": ("race", "chart.marks"),
    "next_is_gate": ("race", "chart.marks"), "next_is_finish": ("race", "chart.marks"),
    "next_side": ("race", "chart.marks"),
    "time_to_gun": ("race",), "ocs": ("race",), "progress": ("race",),
    "depth": ("depth",),
    "aground": ("contact",), "collision": ("contact",), "capsized": ("contact",),
}
"""What each OBS_FIELDS value needs (sim_protocol.sensors): sensors, and chart items as
"chart.<item>". A restricted profile keeps the fields whose needs it has, in OBS_FIELDS order."""

RewardFn = Callable[[Observation, Observation, str, RaceCourse, float], float]
"""reward_fn(previous observation, observation, boat id, course, seconds) -> reward."""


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
    """Per metre gained towards the next element's point."""
    element: float = 10.0
    """Per element passed."""
    finish: float = 50.0
    """On finishing."""
    collision: float = 5.0
    """Subtracted per collision event."""
    aground: float = 10.0
    """Subtracted on running aground."""
    aground_per_second: float = 1.0
    """Subtracted per second aground."""
    capsize: float = 50.0
    """Subtracted on capsizing."""
    ocs: float = 5.0
    """Subtracted for being over the line early."""

    def __call__(self, prev: Observation, obs: Observation, boat: str, course: RaceCourse,
                 seconds: float) -> float:
        """The reward for the step from prev to obs, which took seconds."""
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
        scenario: A built-in scenario name ("sprint"), a scenario YAML path or a dict; it needs a
            course.
        boat: The id of the boat the agent sails.
        opponents: How many builtin boats to race (ids "bot1", ...; they take the
            scenario's next start slots), or a list of boat specs (dicts).
        options: `load` options; default ``{"hazards": False}`` (Unity: no barrels, whales).
        control_period: Simulated seconds per env step (the action holds that long).
        max_time: Simulated seconds after reset at which an episode is truncated.
        action_units: "normalized" ([-1, 1] mapped to the boat's limits) or "degrees".
        camera: Add a camera image to the observation ("onboard", "chase", "chart"); needs
            cameras. With a restricted sensor profile the camera is the profile's own
            (``camera.onboard``).
        image_size: (width, height) of that image.
        sensors: What the policy may know (sim_protocol.sensors): a preset ("full",
            "navigator", "sailor", "vla"), a list of sensors, or a SensorProfile. None: the
            scenario's own (``sensors`` / ``chart`` / ``instruction`` in its file; full for a
            simulator's built-in one).
        instruction: The task in words; replaces the scenario's. Adds "instruction" to the
            observation.
        action_mode: "direct" (``[rudder, sail]``) or "heading" (``[heading]``: the compass
            heading to sail, normalized -1..1 = -180..180 deg, or degrees 0..360; the stack's
            controller steers and trims, sim_protocol.pilot; needs scipy and src/controller).
        reward_fn: Replaces ``ProgressReward()``.
        render_mode: None or "rgb_array" (a "chase" image; needs cameras).
        client: An open SimClient to use instead of connecting (it is not closed by `close`).

    Raises:
        ValueError: An argument out of its choices, a scenario without a course, a camera the
            simulator or the profile lacks, or a profile that leaves nothing to observe.
        ConnectionRefusedError: No simulator listens at url.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 4}

    def __init__(self, url: str = DEFAULT_URL, scenario: str | Mapping[str, Any] = "sprint", *,
                 boat: str = "agent", opponents: int | Sequence[Mapping[str, Any]] = 0,
                 options: Mapping[str, Any] | None = None, control_period: float = 0.5,
                 max_time: float = 400.0, action_units: str = "normalized",
                 camera: str | None = None, image_size: tuple[int, int] = (96, 96),
                 reward_fn: RewardFn | None = None, render_mode: str | None = None,
                 client: SimClient | None = None,
                 sensors: str | Sequence[str] | SensorProfile | None = None,
                 instruction: str | None = None, action_mode: str = "direct") -> None:
        if action_units not in ("normalized", "degrees"):
            raise ValueError(f"action_units: 'normalized' or 'degrees', got {action_units!r}")
        if action_mode not in ("direct", "heading"):
            raise ValueError(f"action_mode: 'direct' or 'heading', got {action_mode!r}")
        if render_mode not in (None, *self.metadata["render_modes"]):
            raise ValueError(f"render_mode: None or 'rgb_array', got {render_mode!r}")
        self.boat: str = boat
        """The id of the boat the agent sails."""
        self.control_period: float = float(control_period)
        """Simulated seconds per step."""
        self.max_time: float = float(max_time)
        """Simulated seconds at which an episode is truncated."""
        self.action_units: str = action_units
        """"normalized" or "degrees"."""
        self.action_mode: str = action_mode
        """"direct" or "heading"."""
        self.image_size: tuple[int, int] = tuple(image_size)
        """(width, height) of camera images."""
        self.reward_fn: RewardFn = reward_fn or ProgressReward()
        """Computes each step's reward."""
        self.render_mode: str | None = render_mode
        """None or "rgb_array"."""

        self._own_client = client is None
        self.client: SimClient = client or SimClient(url, mode="lockstep",
                                                     client="sim_protocol-gym/0.2")
        """The session with the simulator."""
        ticks = self.control_period / self.client.hello.tick
        if abs(ticks - round(ticks)) > 1e-6:
            warnings.warn(f"control_period {control_period} s is {ticks:g} ticks of "
                          f"{self.client.hello.tick} s; the simulator rounds each step to whole "
                          "ticks", stacklevel=2)
        if isinstance(opponents, int):
            opponents = [{"id": f"bot{k + 1}", "controller": "builtin"} for k in range(opponents)]
        loaded = self.client.load(scenario, boats=[{"id": boat}, *opponents],
                                  options={"hazards": False} if options is None else options)
        if self.client.course is None:
            self.close()
            raise ValueError("SailEnv needs a scenario with a course")
        self.course: RaceCourse = self.client.course
        """The race course."""
        self.limits: BoatLimits = next(b.limits for b in loaded.boats if b.id == boat)
        """The agent's boat's limits: the action space follows them."""
        try:
            own = self.client.sensor_profile               # the scenario's
            text = instruction if instruction is not None else own.instruction
            profile = (SensorProfile.from_spec(sensors) if sensors is not None
                       else own).with_instruction(text)
        except ValueError:
            self.close()
            raise
        self.profile: SensorProfile = profile
        """What the policy is given (sim_protocol.sensors)."""

        # the camera: the profile's own; with a full profile also the camera argument, as before
        if len(profile.cameras) > 1:
            self.close()
            raise ValueError(
                f"SailEnv takes one camera; the sensor profile has {', '.join(profile.cameras)}")
        if camera and not profile.is_full and camera not in profile.cameras:
            self.close()
            raise ValueError(
                f"camera {camera!r} is not a sensor of the profile ({profile.describe()})")
        self.camera: str | None = profile.cameras[0] if profile.cameras else camera
        """The camera whose image is in the observation; None without one."""
        cameras = self.client.hello.cameras
        for wanted in filter(None, (self.camera, "chase" if render_mode else None)):
            if wanted not in cameras:
                self.close()
                raise ValueError(f"camera {wanted!r} needs a simulator with cameras; "
                                 f"this one has {cameras or 'none'}")

        lim = self.limits
        if action_mode == "heading":
            from sim_protocol.pilot import Autopilot
            self.pilot = Autopilot(self.client)
            """action_mode "heading": steers the boat by heading."""
            if action_units == "normalized":
                self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
            else:
                self.action_space = spaces.Box(0.0, 360.0, shape=(1,), dtype=np.float32)
        elif action_units == "normalized":
            self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        else:
            self.action_space = spaces.Box(
                np.array([-lim.rudder_max, lim.boom_range[0]], dtype=np.float32),
                np.array([lim.rudder_max, lim.boom_range[1]], dtype=np.float32),
                dtype=np.float32)
        self._low = np.array([f[1] for f in OBS_FIELDS], dtype=np.float32)
        self._high = np.array([f[2] for f in OBS_FIELDS], dtype=np.float32)
        self.obs_fields: list[str] = [name for name, _, _ in OBS_FIELDS
                                      if all(profile.has(n) for n in OBS_NEEDS[name])]
        """The names of the observation vector's values: OBS_FIELDS, or those the profile
        allows."""
        self._keep = np.array([i for i, (name, _, _) in enumerate(OBS_FIELDS)
                               if name in self.obs_fields], dtype=np.intp)
        parts: dict[str, spaces.Space] = {}
        if self.obs_fields:
            parts["state"] = spaces.Box(self._low[self._keep], self._high[self._keep],
                                        dtype=np.float32)
        if self.camera:
            w, h = self.image_size
            parts["image"] = spaces.Box(0, 255, shape=(h, w, 3), dtype=np.uint8)
        if profile.instruction:
            text = profile.instruction
            charset = string.printable + "".join(sorted(set(text) - set(string.printable)))
            parts["instruction"] = spaces.Text(max_length=max(1024, len(text)), min_length=1,
                                               charset=charset)
        if not parts:
            self.close()
            raise ValueError("the sensor profile gives the policy nothing to observe "
                             f"({profile.describe()})")
        self.observation_space = parts["state"] if list(parts) == ["state"] else spaces.Dict(parts)
        self._obs: Observation | None = None

    # ── gymnasium API ───────────────────────────────────────────────────────

    def reset(self, *, seed: int | None = None,
              options: dict | None = None) -> tuple[Any, dict]:
        """Start an episode: the simulator reset with a weather seed.

        Args:
            seed: The weather seed; None draws one from the env's random generator.
            options: Unused (Gymnasium's API).

        Returns:
            (observation, info); info["weather"] is the seed used.
        """
        super().reset(seed=seed)
        weather = seed if seed is not None else int(self.np_random.integers(0, 2**31 - 1))
        if self.action_mode == "heading":
            self._obs = self.pilot.reset(seed=weather)
        else:
            self._obs = self.client.reset(seed=weather)
        return self._observation(self._obs), self._info(self._obs, weather=weather)

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict]:
        """Hold the action for control_period simulated seconds.

        Returns:
            (observation, reward, terminated, truncated, info). Terminated: finished or capsized;
            truncated: max_time reached.

        Raises:
            RuntimeError: Before the first reset.
        """
        if self._obs is None:
            raise RuntimeError("call reset() before step()")
        prev = self._obs
        if self.action_mode == "heading":
            obs = self.pilot.step(self.control_period, {self.boat: self.action_to_heading(action)})
        else:
            obs = self.client.step(self.control_period, {self.boat: self.action_to_command(action)})
        self._obs = obs
        me = obs.boats[self.boat]
        reward = self.reward_fn(prev, obs, self.boat, self.course, obs.time - prev.time)
        terminated = bool(me.race.finished or me.capsized)
        truncated = bool(not terminated and obs.time >= self.max_time)
        return self._observation(obs), float(reward), terminated, truncated, self._info(obs)

    def render(self) -> np.ndarray | None:
        """render_mode "rgb_array": the chase camera's image; otherwise None."""
        if self.render_mode != "rgb_array":
            return None
        w, h = self.image_size
        return self.client.render_array(self.boat, "chase", w, h)

    def close(self) -> None:
        """Close the session, unless the client was passed in."""
        if self._own_client and getattr(self, "client", None) is not None:
            self.client.close()

    # ── conversions ─────────────────────────────────────────────────────────

    def action_to_command(self, action: Any) -> Action:
        """An action of the action space as the protocol's command, in degrees."""
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(2), self.action_space.low,
                    self.action_space.high)
        lim = self.limits
        if self.action_units == "normalized":
            rudder = a[0] * lim.rudder_max
            low, high = lim.boom_range
            sail = low + (a[1] + 1.0) / 2.0 * (high - low)
        else:
            rudder, sail = a
        return Action(rudder=float(np.clip(rudder, -45, 45)), sail=float(np.clip(sail, 0, 90)))

    def action_to_heading(self, action: Any) -> float:
        """action_mode "heading": an action as the compass heading to sail (degrees, [0, 360))."""
        a = float(np.clip(np.asarray(action, dtype=np.float64).reshape(1), self.action_space.low,
                          self.action_space.high)[0])
        return (a * 180.0) % 360.0 if self.action_units == "normalized" else a % 360.0

    def command_to_action(self, rudder: float, sail: float) -> np.ndarray:
        """Degrees as an action of the action space (the inverse of action_to_command)."""
        lim = self.limits
        if self.action_units == "degrees":
            a = np.array([rudder, sail], dtype=np.float32)
        else:
            low, high = lim.boom_range
            a = np.array([rudder / lim.rudder_max, 2.0 * (sail - low) / (high - low) - 1.0],
                         dtype=np.float32)
        return np.clip(a, self.action_space.low, self.action_space.high).astype(np.float32)

    def state_vector(self, obs: Observation) -> np.ndarray:
        """The whole flat vector (every OBS_FIELDS value) of the agent's boat, from the full state.

        For the harness; the policy gets ``policy_vector`` (the fields its profile allows).
        """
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
            b.rudder / lim.rudder_max, 2.0 * (b.sail - low) / (high - low) - 1.0,
            (b.boom or 0.0) / 90.0,
            math.sin(awa), math.cos(awa), b.apparent_wind.speed / 10.0,
            math.sin(twa), math.cos(twa), b.wind.speed / 10.0,
            *nxt, *after, *kind, side_flag,
            max(0.0, -clock) / 60.0 if clock is not None else 0.0,
            float(b.race.ocs), min(b.race.next, n) / n,
            min(b.depth, 30.0) / 30.0 if b.depth is not None else 1.0,
            float(b.aground), float(b.collision), float(b.capsized),
        ]
        return np.clip(np.asarray(values, dtype=np.float32), self._low, self._high)

    def policy_vector(self, obs: Observation) -> np.ndarray:
        """The observation vector the policy gets: the values of ``obs_fields``."""
        full = self.state_vector(obs)
        return full if len(self._keep) == len(OBS_FIELDS) else full[self._keep]

    def _observation(self, obs: Observation) -> Any:
        """The policy's observation: the vector, or a dict with the image and instruction."""
        parts = {}
        if self.obs_fields:
            parts["state"] = self.policy_vector(obs)
        if self.camera:
            w, h = self.image_size
            parts["image"] = self.client.render_array(self.boat, self.camera, w, h)
        if self.profile.instruction:
            parts["instruction"] = self.profile.instruction
        return parts["state"] if list(parts) == ["state"] else parts

    def _info(self, obs: Observation, **extra: Any) -> dict:
        """The info dict: under a restricted profile only the time and the events it shows."""
        if not self.profile.is_full:
            # nothing the profile hides: the policy's clock and the events it may see
            seen = view(obs, self.profile, self.boat)
            return {"time": obs.time, "events": seen["events"], **extra}
        b = obs.boats[self.boat]
        return {"time": obs.time, "race_clock": obs.race_clock, "next": b.race.next,
                "finished": b.race.finished, "events": [e.model_dump() for e in obs.events],
                **extra}

    @property
    def full_observation(self) -> Observation | None:
        """The simulator's full observation of the last reset or step: every boat, the events.

        Harness only (rewards, success checks, logs): under a restricted sensor profile it holds
        what the policy must not see. Same as ``last_observation``.
        """
        return self._obs

    @property
    def last_observation(self) -> Observation | None:
        """The simulator's full observation of the last reset or step (every boat, the events)."""
        return self._obs


if "SailSim-v0" not in gym.registry:
    gym.register(id="SailSim-v0", entry_point="sim_protocol.env:SailEnv")
