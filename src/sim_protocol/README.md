# sim_protocol: sail a simulated boat from Python

A Python package for the [simulator protocol](../../docs/sim_protocol.md) (version 0.2). You
don't need ROS for it. It contains:

- a **client** (`SimClient`) that connects to a simulator, loads a race, steps time and
  sends rudder and sail commands;
- a **starter bot** (`examples/starter_bot.py`) that sails a whole course;
- a **Gymnasium environment** (`SailEnv`) for training;
- the protocol's **message models** (pydantic), the **scenario format** and its checks;
- **sensor profiles** (`sim_protocol.sensors`): what a policy may know of the race.

Unity's sailing game (`unity-sailboat`) serves the protocol. This repository's MuJoCo
simulation does not: it is the standalone simulator behind the ROS stack, so this package needs
Unity to sail.

## Install

```bash
pip install -e src/sim_protocol             # client: pydantic, websockets, pyyaml, numpy
pip install -e "src/sim_protocol[gym]"      # + gymnasium and pillow, for SailEnv
pip install -e "src/sim_protocol[images]"   # + pillow, to decode camera images
pip install -e "src/sim_protocol[pilot]"    # + scipy, for the Autopilot (steer by heading)
pip install -e "src/sim_protocol[test]"     # everything the tests use
```

Python 3.10 or newer.

## Start a simulator

The Unity game, headless, from a copy of the project (batch mode can't open a project the
editor has open):

```bash
/Applications/Unity/Hub/Editor/6000.3.28f1/Unity.app/Contents/MacOS/Unity -batchmode -nographics \
  -projectPath <copy of unity-sailboat> \
  -executeMethod SailSim.Protocol.EditorTools.ProtocolServerRunner.Run \
  -sailsim-server 8765 -logFile server.log
grep SAILSIM server.log        # "SAILSIM protocol server listening on ws://127.0.0.1:8765 ..."
```

Without `-nographics` it also renders camera images. A simulator holds one session at a time:
while your client is connected, a second one is refused.

## Connect and sail

```python
from sim_protocol import SimClient

with SimClient("ws://127.0.0.1:8765") as sim:           # connects and says hello
    loaded = sim.load("sprint", boats=["me"], options={"hazards": False})
    obs = sim.reset(seed=1)                              # time 0; the gun fires at loaded.start_time
    while not obs.boats["me"].race.finished and obs.time < 300:
        me = obs.boats["me"]
        obs = sim.step(0.2, {"me": (5.0, 60.0)})        # rudder, sail in degrees, for 0.2 s
        for event in obs.events:                         # what happened during the step
            print(event.time, event.kind, event.boat)
```

Units are the protocol's: positions in metres `east`/`north`, compass degrees (0 = north,
clockwise). Wind is given as the direction it blows **from**. **Rudder** is in degrees,
+ = turn right (the protocol allows ±45; the boat's own limit is `loaded.boats[i].limits.rudder_max`).
**Sail** is the maximum boom angle in degrees, 0 = sheeted in, 90 = fully out (the boat's own range
is `limits.boom_range`). A command beyond the boat's limit saturates there; one outside the
protocol's range raises `ValueError` before anything is sent.

| Call | Does |
|---|---|
| `SimClient(url, mode="lockstep")` | connect and `hello`; checks the protocol version. `mode="realtime"` with `realtime_factor`, `observe_hz` |
| `load(scenario, boats=, seed=, options=, name=)` | load a scenario, see below. Returns `Loaded`; sets `sim.loaded`, `sim.course` and `sim.sensor_profile` |
| `reset(seed=None)` | every boat to its start, race cleared, time 0. Returns the `Observation` |
| `step(seconds, actions)` | lockstep: apply the actions, advance time. Returns the `Observation` |
| `act(actions)` | set the actions; they hold until the next ones (useful in real time) |
| `observe()` | the current `Observation` |
| `render(boat, camera, width, height)` | a camera image (`"onboard"`, `"chase"`, `"chart"`); `render_array(...)` gives numpy |
| `close()` | end the session (or use `with`) |

Actions map a boat id to `(rudder, sail)`, `{"rudder": .., "sail": ..}` or `Action(...)`. Leave
a field out (or `None`) to keep its last value.

`boats` lists the boats in the session: ids, or dicts with `id`, `start`
(`{"east", "north", "heading"}`) and `controller`. The controller is `"external"` (you sail it),
`"builtin"` (the simulator's own bot, a sparring partner) or `"human"` (a person at the
simulator; real time only).

**Errors.** When the simulator answers `error`, the client raises `SimError`. Its `code` is
the protocol's (`bad_request`, `not_ready`, `unknown_boat`, `wrong_mode`, `unsupported`,
...), and `request` is the message that caused it. The session goes on. The client also uses
`SimError` with `version_mismatch` when the simulator speaks another protocol version, and with
`invalid_scenario` when a scenario fails its checks. Other failures have their own subclasses:
`ProtocolViolation` when the simulator sends something invalid, and `SimConnectionClosed`.
`TimeoutError` is raised when no reply arrives within `timeout`, and `ConnectionRefusedError`
when no simulator is listening.

### Scenarios

```python
sim.load("sprint")                                  # built into the simulator (Unity: sprint, archipelago)
sim.load("scenarios/my_course.yaml")                # a scenario file: checked here, sent inline
sim.load("landgraben_race")                         # a file in this repository's scenarios/: inline too
sim.load({"map": "sprint", "boat": ..., "course": ...}, name="short")   # a dict: checked, inline
```

The client checks a file or dict before sending it, with the same code as the navigation stack
(`sim_protocol.scenario`, which `scripts/scenarios/scenario.py` re-exports). It checks the structure and
the course (a start first, a finish last, sides, lines crossed at an angle). It also checks
that everything is on water, but only when the map is in this repository's `maps/catalog.yaml`
and shapely is installed. Unity's `sprint` and `archipelago` are in the catalog too, exported
from the game (`scripts/scenarios/export_unity_maps.py`); maps only a simulator knows are checked by that
simulator. A scenario that fails raises `SimError("invalid_scenario")` and is not sent.
A scenario's `sensors`, `chart` and `instruction` are not sent either: the client keeps them as
`sim.sensor_profile` (see [Sensor profiles](#sensor-profiles)); the simulator always answers in
full.

### Course geometry

After `load`, `sim.course` is a `RaceCourse` (None without a course). It holds the course
`loaded` reports, plus the buoys:

```python
me = obs.boats["me"]
i = sim.course.next_index(me)            # the element to pass next (me.race.next), None once finished
sim.course.kind(i), sim.course.side(i)   # "round", "port": leave the mark to port (turn counter-clockwise)
sim.course.next_point(me)                # (east, north): the mark, or the middle of a line
sim.course.line_ends(i)                  # a start, gate or finish line's two ends
sim.course.via(i)                        # the course's hints for getting there round islands
sim.course.marks, sim.course.mark("m1")  # every course mark
sim.course.leg_directions(i)             # unit vectors of the legs into and out of element i
sim.course.rounding_ray(i)               # where "rounded" is judged: from the mark, outside the turn
sim.course.buoy_points()                 # obstacles that are not marks: (east, north, radius)
bearing_to(me, point), distance_to(me, point), wrap180(angle)
```

The rules for passing each element are in [`scenarios/README.md`](../../scenarios/README.md#course).
`course_waypoints(sim.course)` lists points that sail the course for a bot that only follows
waypoints: a point 25 m out on each rounding ray, the middle of each line and a little beyond.

### Land

`sim.loaded.land` is where a boat cannot sail, as a grid round the course (Unity sends it; see
the spec's `loaded`). `sim_protocol.land` reads it:

```python
from sim_protocol.land import is_land, land_polygons, water_polygon
is_land(sim.loaded.land, east, north)    # True, False, or None outside the grid
water_polygon(sim.loaded.land)           # shapely, for planning (pip install 'sim-protocol[maps]')
```

### Hazards

`sim.loaded.hazards` lists the static hazards (Unity: rock spires `"rock"` and barrels
`"barrel"`) as `Hazard(kind, east, north, radius)`, the radius how far each reaches at the
waterline. It is empty with `options={"hazards": False}`, and None from a simulator that does not
send it. Things that move (whales, motorboats, whirlpools) are not in it.

### Real time

```python
with SimClient(url, mode="realtime", realtime_factor=1, observe_hz=10) as sim:
    sim.load("sprint", boats=["me", {"id": "you", "controller": "human"}])
    sim.reset()
    while True:
        obs = sim.wait_observation(timeout=1)       # the next observation the simulator sends
        for event in sim.poll_events():             # event messages received since the last call
            print(event.kind, event.boat)
        sim.act({"me": my_bot(obs)})
```

A background thread reads the connection, so pushed messages are never lost. It keeps
`latest_observation` and an event queue (`sim.events`). In lockstep, events arrive in each
observation's `events` instead.

### Camera images

A simulator with graphics lists its cameras in `sim.hello.cameras`. Headless Unity lists none,
and `render` then raises `SimError("unsupported")`.

```python
img = sim.render("me", "onboard", 224, 224)         # the reply: img.data is base64 JPEG
array = image_array(img)                            # numpy (224, 224, 3) uint8 RGB; needs pillow
picture = image_pil(img)
```

## Your first bot

[`examples/starter_bot.py`](examples/starter_bot.py) sails any course on its own, in about 100
lines:

```bash
python src/sim_protocol/examples/starter_bot.py                 # Island Sprint on ws://127.0.0.1:8765
python src/sim_protocol/examples/starter_bot.py --opponent      # race Unity's built-in bot
python src/sim_protocol/examples/starter_bot.py --hazards --seed 5
python src/sim_protocol/examples/starter_bot.py --direct        # its own rudder and trim, no autopilot
```

- **Plan.** For each course element it builds a list of points to sail through. These are the
  course's via points, then three points around a mark on the side the course says, or a point
  just through the middle of a line.
- **Head.** It picks a heading for the next point. If the point is upwind (closer than 45° to
  the wind), it beats: close-hauled on one tack, tacking when it gets too far off the direct
  line. The [autopilot](#steer-by-heading-autopilot) steers that heading and trims the sail.
- **Start.** Before the start it lets the sail flap until it is time to go. If it is over the
  line early, it returns behind the line.

It finishes Island Sprint in 176 s, 171 s and 171 s (seeds 0, 3, 7), and 192 s with hazards on
(seed 5). With `--direct` (a proportional rudder, the sail eased with the apparent wind) it takes
172 s, 185 s and 172 s, and with hazards it gets stuck at the third mark. Unity's built-in bot
takes about 160 s, so there is room to improve. Ideas: laylines, a better start, a planner that
knows the islands (`sim.loaded.land`; it does not finish Archipelago), or avoiding the other
boats.

## Steer by heading: Autopilot

A bot can leave rudder and sail to the navigation stack's own controller and decide only the
heading. `Autopilot` runs the same code as the stack's `controller_node` (`src/controller`): the
LQR rudder controller with the boat's config (`resource/lqr/unity.yaml` for the Unity game,
`mujoco.yaml` for MuJoCo, chosen from `sim.hello.simulator`) and the sail table.

```python
from sim_protocol.pilot import Autopilot

pilot = Autopilot(sim)                                  # after sim.load(...)
obs = pilot.reset(seed=0)
obs = pilot.step(0.5, {"me": 245.0})                    # sail compass heading 245 for 0.5 s
obs = pilot.step(0.5, {"me": {"heading": 245.0, "sail": 30.0}})   # set the sail yourself
obs = pilot.step(0.5, {"me": (5.0, 60.0)})              # direct rudder and sail, as sim.step
```

`step(seconds, commands)` advances in control periods of 0.04 s (two Unity ticks), recomputing
rudder and sail from each observation, and returns the last observation with the events of the
whole step. A command holds until the next one. Lockstep only. `Autopilot(sim, lqr_config=...)`
picks another config (a name in `src/controller/resource/lqr/` or a path);
`HeadingController(lqr_config, limits)` is the controller for one boat, without stepping:
`rudder(boat, heading)`, `sail(boat)`, `command(boat, heading, sail=None)`.

It needs scipy (`[pilot]`) and this repository's `src/controller`, which it imports from next to
`src/sim_protocol` (or as an installed `controller` package). It holds whatever heading it is
given: steering clear of the wind's no-go zone and of land is the bot's job.

## Sensor profiles

`sim_protocol.sensors` says what a policy may know: its **sensors** (read every step), its
**chart** (known beforehand) and an **instruction**. The scenario format is in
[Scenarios and courses](../../scenarios/README.md#sensors-and-chart); the tables `SENSORS`,
`CHART` and `PRESETS` in the module are the one definition every way in (Python, Gymnasium, ROS)
follows.

```python
from sim_protocol.sensors import SensorProfile, chart, view

profile = SensorProfile.from_spec("navigator")             # a preset, a list of sensors, or scenario data
profile = SensorProfile.build(["gps", "compass", "camera"], {"land": True}, "Head for the gap.")
sim.load("unity_sprint_vla", boats=["me"]); profile = sim.sensor_profile   # the scenario's own

known = chart(sim.loaded, profile, "me")                   # dict: `loaded` cut down to the chart
seen = view(obs, profile, "me", images={"onboard": img})   # dict: the observation cut down to the sensors
```

| | |
|---|---|
| `SensorProfile.from_preset(name, instruction)` | `full`, `navigator`, `sailor`, `vla` |
| `SensorProfile.build(sensors, chart, instruction)` | the scenario keys' values (None: not given); raises `SensorsError` |
| `SensorProfile.from_spec(spec, instruction)` | None (full), a preset, a list, `"gps,compass"`, a SensorProfile, or scenario data |
| `profile.has("gps")`, `profile.has("chart.land")` | whether a sensor or chart item is in it |
| `profile.cameras`, `profile.boat_fields`, `profile.is_full` | the cameras, the own-boat fields it allows, whether it is everything |
| `view(observation, profile, boat, images=)` | `{"time", "race_clock"?, "wind"?, "boats": {boat: {...}, others?}, "events", "images"?, "instruction"?}` |
| `chart(loaded, profile, boat)` | `{"boats": [own], "map"?, "land"?, "course"?, "start_time"?, "buoys"?, "hazards"?, "instruction"?}` |

Both return plain dicts in the protocol's shape, with the fields the profile does not allow left
out. Under `full`, `view` is the whole observation and `chart` the whole `loaded`. The harness
(whatever holds the connection) keeps the full state for judging and rewards.

## Gymnasium

```python
import gymnasium as gym
import sim_protocol.env                            # registers "SailSim-v0"

env = gym.make("SailSim-v0", url="ws://127.0.0.1:8765", scenario="sprint", control_period=0.5)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

[`examples/random_agent.py`](examples/random_agent.py) is the loop to start a training script
from. `SailEnv(...)` takes:

| Argument | Default | |
|---|---|---|
| `url`, `scenario` | local, `"sprint"` | any scenario `load` accepts; it needs a course |
| `boat` | `"agent"` | the id of the boat the agent sails |
| `opponents` | 0 | how many builtin boats to race (`bot1`, ...), or a list of boat specs |
| `options` | `{"hazards": False}` | `load` options |
| `control_period` | 0.5 | simulated seconds per `step` (a warning if it is not whole ticks) |
| `max_time` | 400 | simulated seconds before the episode is truncated |
| `action_units` | `"normalized"` | or `"degrees"` |
| `camera`, `image_size` | None, (96, 96) | add a camera image to the observation |
| `reward_fn` | `ProgressReward()` | any `f(prev_obs, obs, boat, course, seconds) -> float` |
| `render_mode` | None | `"rgb_array"`: a chase-camera image (needs cameras) |
| `client` | None | use an open `SimClient` instead of connecting |
| `sensors` | the scenario's | a preset, a list of sensors or a `SensorProfile`: what the policy observes, see below |
| `instruction` | the scenario's | the task in words; adds `"instruction"` to the observation |
| `action_mode` | `"direct"` | or `"heading"`: the action is a compass heading the [autopilot](#steer-by-heading-autopilot) steers |

The environment runs in lockstep, which makes it deterministic. On the same simulator build and
machine, the same seed and actions give the same observations bit for bit (the integration
tests check this on Unity, with hazards and a builtin opponent).

**Action**: `[rudder, sail]`, float32.
- `normalized` (the default, as RL libraries prefer):
  - rudder −1..1 maps to −`rudder_max`..`rudder_max` (Unity: ±35°);
  - sail −1..1 maps to the boom range (Unity: 5°..85°), where −1 is sheeted in and +1 is fully
    out.
- `degrees`: the protocol's units, bounded by the boat's limits.
- `action_mode="heading"`: one value, the compass heading to sail; normalized −1..1 maps to
  −180°..180° (0 = north, 0.5 = east), degrees are 0..360. The autopilot sets rudder and sail
  every 0.04 s (needs scipy and `src/controller`).

Out-of-bounds actions are clipped. `env.action_to_command(a)` and
`env.command_to_action(rudder, sail)` convert between the two units.

**Observation**: a flat float32 vector of 31 values, centred on the boat. Each is scaled to
about [−1, 1] and clipped to its bounds; `sim_protocol.env.OBS_FIELDS` lists the names and
bounds.

| # | Field | Scaling |
|---|---|---|
| 0–1 | speed along / across the bow (+ = to starboard) | m/s ÷ 5 |
| 2 | yaw rate (+ = turning right) | deg/s ÷ 30 |
| 3 | heel (+ = starboard down; 0 where not modelled) | deg ÷ 45 |
| 4 | rudder (actual) | ÷ rudder_max |
| 5 | sail in force | boom range → −1..1 |
| 6 | boom (actual, + = to starboard; 0 where not modelled) | deg ÷ 90 |
| 7–9 | apparent wind: sin, cos of its angle from the bow; speed | speed ÷ 10 |
| 10–12 | true wind at the boat: sin, cos of the angle it comes from, relative to the bow; speed | speed ÷ 10 |
| 13–15 | next element: distance; sin, cos of its bearing relative to the bow | m ÷ 100 |
| 16–18 | the element after it: distance from the next one; sin, cos of the bearing from the next one, relative to the bow | m ÷ 100 |
| 19–22 | next element is a start / round / gate / finish | one-hot |
| 23 | rounding side: +1 port, −1 starboard, 0 not a round | |
| 24 | time to the gun | s ÷ 60, 0 after it |
| 25 | over the line early | 0/1 |
| 26 | progress: elements passed ÷ elements | |
| 27 | depth (1 where not modelled) | m ÷ 30 |
| 28–30 | aground, collision, capsized | 0/1 |

With `camera="onboard"` the observation is a Dict: `{"state": the vector, "image": uint8
(height, width, 3)}`. This needs a simulator with cameras. `env.last_observation` holds the full
protocol observation: every boat and the events.

**Sensor profiles.** Under a profile other than `full` (from the scenario, or `sensors=`), the
observation holds only what the profile allows:

- the vector keeps the values whose sensors and chart items the profile has, in table order
  (`env.obs_fields` lists them; `OBS_NEEDS` says what each needs, e.g. the next element's distance
  and bearing need gps, compass, race and the marks);
- `"image"` is the profile's camera (`camera=` must be that camera or left out);
- `"instruction"` is a `gymnasium.spaces.Text`.

The vector alone when there is no image and no instruction, else a Dict of the parts there are.
`vla` gives `{"image", "instruction"}`. `info` then holds only `time` and the events the profile
shows. Rewards and termination still come from the full state, which `env.unwrapped.full_observation`
holds for the harness (logs, success checks); never feed it to the policy.

**Reward** (`ProgressReward`, per step; change its weights or pass your own `reward_fn`):

| Term | Default |
|---|---|
| metres gained towards the next element's point | +0.1 per m |
| each element passed (start, rounding, gate) | +10 |
| finishing | +50 |
| a collision event (another boat, a mark, a buoy, a hazard) | −5 |
| running aground | −10, then −1 per second aground |
| capsizing | −50 |
| over the line early | −5 |

**Episodes** are terminated when the boat finishes or capsizes, and truncated at `max_time`.

**Seeds**:
- `reset(seed=s)` resets the simulator with weather seed `s` (wind gusts and shifts, waves).
- `reset()` without a seed draws the weather seed from the env's random generator, so seeding
  the first reset makes the whole run reproducible.
- `info["weather"]` after a reset is the seed used.

## Tests

```bash
pytest src/sim_protocol/test                    # unit tests: a fake simulator in-process, no Unity
pytest src/sim_protocol/test/test_unity.py -s   # against a running server (skipped when none is reachable)
SIM_URL=ws://host:9000 pytest src/sim_protocol/test/test_unity.py
```

## Layout

```
src/sim_protocol/
  pyproject.toml            the package (pip install -e src/sim_protocol); COLCON_IGNORE: not a ROS package
  sim_protocol/
    messages.py             the protocol's messages (pydantic), parse_client / parse_sim
    client.py               SimClient, SimError, image helpers, check_scenario
    course.py               RaceCourse, course_waypoints and bearing helpers
    land.py                 loaded.land as lookups, polygons and GeoJSON map files
    scenario.py             the scenario format and its checks (scripts/scenarios/scenario.py re-exports it)
    sensors.py              sensor profiles: SENSORS, CHART, PRESETS, SensorProfile, view, chart
    env.py                  SailEnv, ProgressReward, OBS_FIELDS (needs gymnasium)
    pilot.py                Autopilot, HeadingController: steer by heading with src/controller
  examples/                 starter_bot.py, random_agent.py
  test/                     unit tests, fake_sim.py, test_unity.py (integration)
```
