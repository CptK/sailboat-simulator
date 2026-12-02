# Build your own bot

A bot is a program that, again and again, reads the state of the race and
decides what the boat should do. It can answer at one of two levels:

| | Your bot sends | Who sets rudder and sail |
|---|---|---|
| **Heading** (default) | a compass heading to sail, and the sail if it wants | the **autopilot**: the navigation stack's own controller (LQR rudder, trim table), tuned for each simulator's boat |
| **Direct** | a rudder angle and a sail setting | your bot |

Start with **heading**: it lets you work on tactics (where to go, when to tack,
how to start) with a controller that is known to hold a course on this boat.
Go **direct** when steering and trim are what you want to beat, or for
learning low-level control. Both can be mixed: per boat and per step.

The [simulator protocol](sim_protocol.md) is the whole interface between a bot
and the simulator; this page is the part of it a bot needs. There are four ways
in:

| | Use | For |
|---|---|---|
| **Python client** | `SimClient` and `Autopilot` from `src/sim_protocol` | most bots: a loop of observe → decide → act, with course helpers |
| **Gymnasium** | `SailEnv` (`"SailSim-v0"`) | reinforcement learning: a flat observation vector, a reward (direct control) |
| **Any language** | a WebSocket and JSON | bots in Rust, C++, JavaScript, ...: [the messages](#any-language) are small (direct control) |
| **ROS 2** | the stack's topics | replacing a part of the navigation stack: [topics](#as-ros-nodes); heading via `/planning/desired_heading` |

Start the simulator first ([Sailing with Unity](unity.md#1-start-the-simulator)),
and install the client with the autopilot:

```bash
pip install -e "src/sim_protocol[pilot]"
```

## The loop

=== "Heading (default)"

    ```python
    from sim_protocol import SimClient, bearing
    from sim_protocol.pilot import Autopilot

    def decide(obs, me, sim):
        """Where to go: a compass heading for boat `me`."""
        boat = obs.boats[me]
        target = sim.course.next_point(boat)             # the next mark, or the middle of the next line
        return bearing((boat.east, boat.north), target)

    with SimClient("ws://127.0.0.1:8765", client="my-bot/0.1") as sim:
        sim.load("sprint", boats=["me"], options={"hazards": False})
        pilot = Autopilot(sim)                           # the controller for this simulator's boat
        obs = pilot.reset(seed=0)
        while not obs.boats["me"].race.finished and obs.time < 600:
            obs = pilot.step(0.5, {"me": decide(obs, "me", sim)})   # sail that heading for 0.5 s
            for event in obs.events:
                print(f"{event.time:6.1f} {event.kind} {event.boat}")
    ```

=== "Direct"

    ```python
    from sim_protocol import SimClient, bearing, wrap180

    def act(obs, me, sim):
        """Rudder and sail for boat `me`, in degrees."""
        boat = obs.boats[me]
        target = sim.course.next_point(boat)
        error = wrap180(bearing((boat.east, boat.north), target) - boat.heading)
        rudder = max(-35, min(35, 1.0 * error))          # + = turn right
        sail = 0.55 * abs(boat.apparent_wind.angle)       # ease the sail as the wind comes aft
        return {"rudder": rudder, "sail": sail}

    with SimClient("ws://127.0.0.1:8765", client="my-bot/0.1") as sim:
        sim.load("sprint", boats=["me"], options={"hazards": False})
        obs = sim.reset(seed=0)
        while not obs.boats["me"].race.finished and obs.time < 600:
            obs = sim.step(0.2, {"me": act(obs, "me", sim)})        # apply, then advance 0.2 s
    ```

Either bot sails straight at every mark, so it stalls the moment a mark is
upwind (a boat cannot sail closer than about 45° to the wind) and runs into
islands. [`examples/starter_bot.py`](../src/sim_protocol/examples/starter_bot.py)
is the next step: it tacks upwind, rounds marks on the correct side, and times
the start, steering by heading (`--direct` for its own rudder and trim). Copy
it and improve it.

## Before the race: `loaded`

`sim.load(...)` returns what does not change during the race:

| Field | What it gives your bot |
|---|---|
| `course` | the marks (`name: [east, north]`) and the `sequence` of elements to pass: a `start` line, `round`s (with the `side`), `gate`s, a `finish` line, and optional `via` points round islands. `sim.course` wraps it with [helpers](python-client.md#course-geometry). |
| `start_time` | seconds after reset when the start gun fires |
| `boats[i].limits` | what the boat can do: `rudder_max` (Unity: 35°), `boom_range` (5°–85°), `rudder_rate` (70°/s), `sheet_rate` (60°/s) |
| `buoys` | obstacles that are not course marks: `east`, `north`, `radius` |
| `land` | where the boat cannot sail, as a grid of 4 m cells round the course. `sim_protocol.land.is_land(grid, east, north)` looks it up; `water_polygon(grid)` gives a shapely polygon for planning. |
| `map` | the map's name; this repository has the same map in `maps/` (`sprint`, `archipelago`) |

## Every step: what your bot sees

`obs = sim.step(...)` (or `sim.observe()`) gives:

| Field | |
|---|---|
| `time` | seconds since reset |
| `race_clock` | seconds since the gun: **negative during the countdown** |
| `wind` | the mean true wind: `direction` it blows **from** (compass degrees), `speed` m/s |
| `boats[id]` | every boat in the race, yours and the others, below |
| `events` | what happened during the step, below |

Each boat:

| Field | Unit | |
|---|---|---|
| `east`, `north` | m | position on the map |
| `heading` | deg | compass: 0 north, 90 east |
| `speed`, `velocity` | m/s | over ground |
| `yaw_rate` | deg/s | + = turning right |
| `heel` | deg | + = starboard side down |
| `rudder`, `sail`, `boom` | deg | what is in force (rudder and sheet move at limited rates) |
| `wind` | from, m/s | the true wind **at the boat**: with gusts, calms and shifts |
| `apparent_wind` | deg, m/s | the wind the sail feels, relative to the bow: + = from starboard (the right) |
| `depth` | m | water under the boat |
| `aground`, `collision`, `capsized` | bool | right now |
| `race` | | `next`: index of the course element to pass next; `ocs`: over the line early; `finished`; `passed`: race clock at each element passed; `mark_touches` |

Events: `gun`, `started`, `ocs`, `ocs_cleared`, `rounded`, `gate`, `finished`,
`mark_touched`, `aground`, `afloat`, `collision` (with `other`: a boat id,
`mark`, `buoy`, `barrel`, `whale`, `motorboat`, `rock`), `capsized`, `righted`.

## Every step: what your bot sends

### Heading

`pilot.step(seconds, commands)` takes, per boat you sail:

| Command | Means |
|---|---|
| `245.0` | sail compass heading 245°; the autopilot trims the sail |
| `{"heading": 245.0, "sail": 30.0}` | the heading, with the sail set by you (`"sail": None`: the autopilot's) |
| `{"rudder": 5.0, "sail": 60.0}` or `(5.0, 60.0)` | direct, for this boat and step |

A command holds until the next one; a boat left out keeps its last. Within
the step the autopilot recomputes rudder and sail every 0.04 s of simulated
time, from the boat's heading, yaw rate and speed and the wind at the boat,
as the stack's `controller_node` does. It returns the last observation, with
the events of the whole step.

What the autopilot does not do: decide where to go. It holds the heading you
give it, also one too close to the wind (where the boat stalls) or onto land.
Tacking, laylines and keeping clear of islands are your bot's job.

Under the hood: `HeadingController(lqr_config, limits)` is the controller for
one boat (`rudder(boat, heading)`, `sail(boat)`), with the LQR config from
`src/controller/resource/lqr/` (`unity` for the Unity game, chosen from
`sim.hello.simulator`). See [Python client](python-client.md#steer-by-heading-autopilot).

### Direct

`{"rudder": degrees, "sail": degrees}` per boat you sail (`sim.step(seconds, ...)`):

- **rudder**: + turns the boat to the right (starboard). The protocol accepts
  −45 to 45; the boat stops at its `rudder_max`.
- **sail**: how far the sheet lets the boom out, 0 = pulled in tight, 90 =
  fully out. The boat stops at its `boom_range`. Close-hauled wants it in;
  running before the wind wants it out. Too far out and the sail flaps.

A value outside the protocol's range is an error (`SimError: bad_request`), not
clamped: a sign or unit mistake should fail loudly. A field left out keeps its
last value. After a reset: rudder 0, sail 45. The rudder holds for the whole
step, so the step length is your steering rate: the starter bot's simple
rudder works at 0.2 s; the autopilot updates every 0.04 s.

## The race

The full rules are in [Scenarios and courses](scenarios.md#course); in short:

- **Start.** The gun fires `start_time` s after reset. A start counts when the
  boat crosses the start line, towards the first mark, after the gun. A boat
  on the course side of the line at the gun is **over early** (`race.ocs`): it
  must go back behind the line, then start. Use the countdown to get to the
  line at speed.
- **Rounding a mark.** `side: port` means keep the mark on your left (sail
  round it counter-clockwise); `starboard` the other way. It counts when the
  boat crosses the mark's rounding ray, on the outside of the turn, within the
  rounding radius.
- **Gates and finish.** Cross the line between its two marks, in the direction
  of the leg into it.
- Elements count strictly in order: only `race.next` is checked.
- **Result:** the race clock at the finish, `race.passed[-1]`. Touching a
  mark (`mark_touches`), running aground and collisions cost time and are
  reported.

## Time

The client runs in **lockstep**: the world stands still between your steps,
however long your bot thinks, and the same seed and actions give the same
race. Unity's physics tick is 0.02 s (`sim.hello.tick`); a step advances a
whole number of ticks, so use multiples of it. With the autopilot, 0.2–1 s
per decision is plenty (it steers in between); a direct bot steps as often as
its steering needs.

**Seeds** set the weather (gusts, shifts, waves): `sim.reset(seed=s)`, with
0 ≤ s < 2³¹. Test on several. The obstacles stay the same for every seed.

**Options** for `load`: `hazards` (barrels, whales, whirlpools, motorboats;
off is easier to start with), `wave_height` (m), `boat_collisions`.

**Real time** (`SimClient(url, mode="realtime")`) runs the world at wall-clock
speed instead: for racing a person at the keyboard (`controller: "human"`).
See [Python client](python-client.md#real-time). The autopilot steers in lockstep only.

## Racing other boats

Add boats in `load`. Unity's own bot is a sparring partner:

```python
sim.load("sprint", boats=["me", {"id": "rival", "controller": "builtin"}])
```

Every boat appears in `obs.boats` with its race state, so your bot can see
where the others are. Boats collide unless `options={"boat_collisions": False}`.
A simulator serves one client at a time; several bots racing each other run in
one program that holds the connection and sends actions for each.

## Any language

The protocol is JSON over a WebSocket at `ws://127.0.0.1:8765`, one object per
message. A session, with `→` from your bot and `←` from the simulator:

```text
→ {"type": "hello", "id": 1, "protocol": "0.2", "client": "my-bot/0.1", "mode": "lockstep"}
← {"type": "hello", "re": 1, "protocol": "0.2", "simulator": "unity-sailboat", "tick": 0.02, ...}
→ {"type": "load", "id": 2, "scenario": "sprint", "boats": [{"id": "me"}], "options": {"hazards": false}}
← {"type": "loaded", "re": 2, "start_time": 10, "course": {...}, "boats": [...], "land": {...}, ...}
→ {"type": "reset", "id": 3, "seed": 0}
← {"type": "observe", "re": 3, "time": 0.0, "race_clock": -10.0, "boats": {"me": {...}}, "events": []}
→ {"type": "step", "id": 4, "seconds": 0.2, "boats": {"me": {"rudder": 5, "sail": 60}}}
← {"type": "observe", "re": 4, "time": 0.2, ...}
```

The protocol itself only knows rudder and sail: to steer by heading from
another language, port the controller (`src/controller/controller/lqr.py` and
`sail_controller.py`, about 150 lines, with the boat's config from
`resource/lqr/`) or run your bot's decisions through the ROS stack.

Every request carries an `id`; the reply echoes it as `re`. An error comes back
as `{"type": "error", "re": 4, "code": "bad_request", "message": "..."}` and
changes nothing. Every message and field: [Simulator protocol](sim_protocol.md).

## As ROS nodes

To replace a part of the navigation stack (say, a planner of your own), write
a ROS 2 node against the stack's topics. `sim_bridge_node` provides them for
Unity and `simulation_node` for MuJoCo, so the same node runs in both.
Message types are in `src/boat_msgs/msg`. The heading level is
`/planning/desired_heading`: publish it from your node and leave
`controller_node` running; for direct control, publish `/control/*` and leave
it out.

| Topic | Type | |
|---|---|---|
| `/sense/boat_info` | `BoatInfo` | position `x` (east), `y` (north), velocity, `heading` (deg), `yaw_rate` (**rad/s, + = turning left**), rudder, sail |
| `/sense/heading` | `Heading` | compass degrees |
| `/sense/wind` | `Wind` | `angle` (from, deg), `speed` (m/s) |
| `/sense/collision` | `Bool` | aground or colliding |
| `/planning/desired_heading` | `Heading` | the heading `controller_node` steers (the autopilot) |
| `/control/rudder` | `RudderAngle` | `angle`, degrees, + = turn right |
| `/control/sail` | `SailAngle` | `sail_angle`, degrees, 0 = in |
| `/planning/mission` | `Route` | the waypoints to sail (from the scenario) |
| `/planning/target_route` | `Route` | the planner's route, which the follower sails |
| `/clock` | `Clock` | simulated time: run nodes with `use_sim_time` |

The stack has no race logic yet (start timing, the course rules): it sails the
scenario's waypoints. That is where a node of your own can start.

## Checklist

- Wind **from**, not to: `wind.direction` 0 means wind from the north, blowing
  south.
- Heading is **compass**: 0 north, 90 east. Rudder **+ = right**. Sail **0 = in**, 90 = out.
- `race_clock < 0` is the countdown; don't cross the start line before 0.
- Rounding side: **port = mark on your left**.
- Close the connection when done (`with SimClient(...)`), or the next client
  is refused.
- Test with several seeds, with `hazards` on, and against the built-in bot.
