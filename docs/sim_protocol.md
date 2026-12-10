[](){#sim-protocol-page}
# Simulator protocol

Version **0.2** (draft). One small protocol that every simulator implements
(MuJoCo here, the Unity game in `unity-sailboat`) and every client speaks: the
ROS stack through an adapter node, hackathon bots through a Python client
without ROS, and training code through a Gymnasium wrapper. The design is in
[Simulation architecture](https://claude.ai/artifact/4rBvUmr24Wcyx5LPdVSAne);
the course format it carries is in [`scenarios/README.md`](../scenarios/README.md#course).

The messages are also Python models: [`src/sim_protocol`](../src/sim_protocol)
(pydantic). Every JSON example on this page is checked against them by
`pytest src/sim_protocol/test`. The same package holds the Python client and a
Gymnasium environment ([its README](../src/sim_protocol/README.md)).

Changes from 0.1: `hello.protocol` is required; `load` takes an optional
`name`; `loaded` lists the `buoys` that are not course marks, and
`loaded.course.marks` only the marks the sequence uses; `race.next` after the
finish is defined; a collision with such a buoy names `"buoy"`; a second
client is refused. Added within 0.2 (optional, so older clients and
simulators are unaffected): `loaded.hazards`, the static hazards; an inline
scenario's `sensors`, `chart` and `instruction`, which a simulator ignores.

## Contents

- [Transport](#transport)
- [Conventions](#conventions)
- [Session](#session)
- [Messages](#messages)
- [Modes: lockstep and real time](#modes-lockstep-and-real-time)
- [Several boats](#several-boats)
- [Errors](#errors)
- [Examples](#examples)
- [Mapping to ROS and to Unity](#mapping-to-ros-and-to-unity)
- [Open questions](#open-questions)

## Transport

- The simulator is the server, the client connects: a WebSocket, by default
  `ws://127.0.0.1:8765`. Port and host are a simulator setting.
- One JSON object per WebSocket text message, UTF-8.
- One connection is one session: one loaded scenario, its boats, its clock.
  Closing the connection ends the session.
- A simulator holds one session at a time (one controlling connection, see
  [Open questions](#open-questions) 3). While it lasts, the simulator answers
  any further connection with `error` `unsupported` (no `re`) and closes it.
- Every message has a `type`. Every request from the client carries an integer
  `id`, chosen by the client; the simulator answers every request with exactly
  one reply carrying `re` (that `id`), in the order the requests came. Messages
  the simulator sends on its own (real time only) have no `re`.
- A receiver ignores fields it does not know (a newer minor version may add
  some). An unknown `type` is an error.

## Conventions

The same as `src/boat_msgs/msg`, so the ROS adapter only renames fields and
converts yaw rate.

| Quantity | Unit | Convention |
|---|---|---|
| Position | m | `east`, `north` in the map's local frame (as `render_maps.py` draws it) |
| Heading, bearing | deg | compass, [0, 360): 0 = north, 90 = east, clockwise |
| Wind direction | deg | compass, the direction the wind blows **from** |
| Velocity | m/s | over ground, `east` / `north` components |
| Yaw rate | deg/s | + = clockwise (turning to starboard), the sign of the heading's change |
| Rudder | deg | [−45, 45], + = the boat turns right (to starboard) |
| Sail | deg | [0, 90], the maximum boom angle the sheet allows: 0 = sheeted in, 90 = fully out |
| Boom | deg | actual boom angle, + = boom out to starboard |
| Heel | deg | + = starboard side down |
| Apparent wind angle | deg | (−180, 180] relative to the bow, + = from starboard |
| Depth | m | water below mean water level at the boat, + = down |
| Time | s | simulated seconds since the last reset |
| Race clock | s | simulated seconds since the start gun, negative before it |

A value a simulator does not model is `null`, never made up: MuJoCo sails on
flat water and reports no `heel` and no `depth`.

## Session

```
client                         simulator
  hello  ─────────────────────▶
         ◀───────────────────── hello        (or error version_mismatch, then close)
  load   ─────────────────────▶
         ◀───────────────────── loaded
  reset  ─────────────────────▶
         ◀───────────────────── observe      (time 0)
  step / act / observe / render ...          (repeat; reset again for a new episode)
```

`hello` must come first, `load` before anything else that touches the world,
and `reset` after every `load`. A `load` may come again at any time and
replaces the scenario and all boats.

**Version check.** The client's `hello` names the protocol version it speaks
as `"major.minor"`. The simulator refuses a different major version with
`version_mismatch` and closes the connection. While the major version is 0,
the minor must match too. Later, a simulator answers older minor versions of
its major version (minor versions only add optional fields and messages).

## Messages

Fields marked *opt* may be left out; their default is given.

### Client → simulator

**`hello`**

| Field | Type | |
|---|---|---|
| `protocol` | string | protocol version, e.g. `"0.2"`; required |
| `client` | string | name and version of the client, for logs |
| `mode` | `"lockstep"` \| `"realtime"` | fixed for the session |
| `realtime_factor` | number, *opt* 1 | real time only: simulated seconds per wall second |
| `observe_hz` | number, *opt* 0 | real time only: send `observe` this often on its own; 0 = only when asked |

**`load`**

| Field | Type | |
|---|---|---|
| `scenario` | string or object | a scenario name the simulator knows, or a whole scenario inline: the scenario YAML as JSON (`map`, `boat`, `wind`, `waypoints`, `course`, ...). `sensors`, `chart` and `instruction` say what a policy may know; they are the harness's business, so a simulator accepts and ignores them (the Python client does not send them) |
| `name` | string, *opt* | the name of an inline scenario, echoed in `loaded.scenario` (default `"inline"`; a scenario file has no name field, its name is its file name); ignored when `scenario` is a name |
| `seed` | integer, *opt* 0 | 0 ≤ seed < 2³¹; seeds the weather: wind (gusts, shifts) and waves; see [Seeds](#seeds) |
| `boats` | list, *opt* one boat `"boat"` at the scenario's start | the boats in the session, see below |
| `options` | object, *opt* `{}` | simulator settings, see below |

Each boat: `id` (string, a letter then letters, digits, `_` or `-`), `start`
*opt* (`east`, `north`, `heading`; default: the scenario's start, i.e. for a
scenario file its `boat`, heading towards the first course element, or the
first waypoint without a course; a simulator's built-in scenario uses its own
start slots in order, as Unity's `startSlots` and `startHeadingDeg`; without
slots only the first boat may leave it out), `controller` *opt*:

- `"external"` (default): this client sends its actions.
- `"builtin"`: the simulator's own bot sails it, e.g. Unity's C# autopilot as a
  sparring partner.
- `"human"`: a person sails it with the simulator's own input (keyboard,
  gamepad), as at an event. Real time only; in lockstep `load` refuses it with
  `bad_request`.

Standard `options`; a simulator answers `unsupported` for one it does not know:

| Option | Type | |
|---|---|---|
| `physics` | string | physics profile, e.g. `"realistic"`, `"arcade"` (Unity) |
| `hazards` | boolean | Unity's barrels, whales, whirlpools, motorboats on or off |
| `wave_height` | number, m | significant wave height; 0 = flat water |
| `boat_collisions` | boolean, default true | boats collide with each other; false: they sail through each other (Unity's `SetBoatCollisions`) |
| `randomise_hazards` | boolean, default false | derive the hazard layouts from `seed` instead of the map's authored seeds (see [Seeds](#seeds)) |

#### Seeds

`seed` (in `load`, or a new one in `reset`) drives the weather only:

- **Wind**: gusts and shifts. Unity: `wind.seed = seed`.
- **Waves**. Unity: `waves.seed = seed + 1`, so wind and waves differ even
  though one number seeds both.
- **Hazards stay as authored**: the barrel fields, rock spires and how each
  barrel floats keep the seeds written in the map, and motorboats, whales and
  whirlpools follow their fixed routes and schedules. So the same course has
  the same obstacles for everyone, whatever the seed. With
  `randomise_hazards: true` each authored hazard seed `h` becomes
  `h + seed` instead (routes and schedules stay fixed).
- MuJoCo has no randomness today (constant wind, flat water), so `seed`
  changes nothing there.

**`reset`**: `seed` *opt* (0 ≤ seed < 2³¹; default: keep the current one). Puts every boat at
its start, clears the race, sets the time to 0. Answered with `observe`.

**`act`**: `boats`, an object from boat id to `{rudder, sail}` (degrees, see
[Conventions](#conventions); only boats with `controller: "external"`). Either field may be left out to keep its last
value; boats left out keep theirs. After a reset every boat has rudder 0,
sail 45. Answered with `ok`.

**`step`** (lockstep only): `seconds` (> 0) to advance, and *opt* `boats` as
in `act`, applied first. The simulator advances by the whole number of ticks
nearest to `seconds` (at least one; exactly halfway between two rounds up) and
answers with `observe`; its `time` shows how far it went. Use whole multiples
of `hello.tick` to step exactly what you ask for.

**`observe`**: no fields. Answered with `observe`.

**`render`**: a camera image. `boat` (id), `camera` (`"onboard"` looking over
the bow, `"chase"` behind the boat, `"chart"` top-down, north up), `width` and
`height` *opt* (224), `format` *opt* (`"jpeg"` or `"png"`, default jpeg).
Answered with `render`. Rendering never advances time.

### Simulator → client

**`hello`**

| Field | Type | |
|---|---|---|
| `protocol` | string | the version the simulator speaks |
| `simulator` | string | e.g. `"mujoco"`, `"unity-sailboat"` |
| `simulator_version` | string | build or commit, for logs and for reproducing runs |
| `mode` | string | the mode of this session |
| `tick` | number, s | physics timestep (MuJoCo 0.005, Unity 0.02) |
| `cameras` | list of strings | cameras `render` accepts; empty when headless |
| `options` | list of strings | the `load` options it understands |
| `max_boats` | integer | |

**`loaded`**: `scenario` (its name: the name it was loaded by, `load.name`,
or `"inline"`), `map`, `boats` (in order, below), `course` (the course as in
the scenario, `null` if it has none), `start_time` (seconds after reset of the
start gun, `null` without a course), `buoys` (below), `hazards` (below; absent
or `null` when the simulator does not send it), `land` (below; absent
or `null` when the simulator does not send it).

`course.marks` lists exactly the marks the sequence uses. A mark that no
element uses is not placed in the world; to have a buoy there, make it one of
the scenario's `buoys`.

`buoys` lists every buoy in the world that is not a course mark: a map's own
buoys (Unity's channel buoys and danger marks) and the scenario's `buoys`. They
are obstacles for a planner. Each is in the scenario format's buoy form
(`east`, `north`, `color`: a colour name or `[r, g, b]`) plus `radius`, the
metres from (`east`, `north`) that the buoy reaches (its collision radius at the
waterline). An empty list when there are none.

`hazards` lists the static hazards of the world as it was built, for a chart:
each has a `kind` (the name a collision event gives it in `other`), `east`,
`north`, and `radius`, the metres from (`east`, `north`) it reaches at the
waterline. Hazards that move (Unity's whales, motorboats, whirlpools) are not
listed. An empty list when there are none, e.g. with the `hazards` option off.
Unity lists its rock spires (`"rock"`, the radius an upper bound of the
spire's waterline; spires widen below it) and its barrels (`"barrel"`, at
the anchor each one drifts round, the radius covering the drift). With
`randomise_hazards`, a `reset` with another seed rebuilds the layouts, and
`hazards` then describes the world of the `load`'s seed: load again with the
new seed for its list.

| Field | Type | |
|---|---|---|
| `kind` | string | `"rock"`, `"barrel"`, or another kind the simulator names |
| `east`, `north` | m | the hazard's centre (a barrel: its anchor) |
| `radius` | m | how far from there it reaches at the waterline |

`land` is where a boat cannot sail, as a grid round the course, so a bot or
planner can route round islands it has no map of. Cell (row `i`, column `j`)
covers east `east + j·cell` to `east + (j+1)·cell` and north `north + i·cell`
to `north + (i+1)·cell`; rows run south to north. `mask` is `rows` strings of
`cols` characters each: `"1"` where the water at the cell's centre is
shallower than `depth` metres (land included), `"0"` where it is deeper.
Outside the grid: unknown. Unity sends it for every map (4 m cells, 200 m
round the course, `depth` 3, the shallows its own bot avoids in flat water);
MuJoCo's maps are this repository's, so it need not.
`sim_protocol.land` turns the grid into lookups and polygons, and
`scripts/export_unity_maps.py` into map files the planner loads
(maps/unity_*.geojson).

| Field | Type | |
|---|---|---|
| `east`, `north` | m | the grid's south-west corner |
| `cell` | m | side of a cell |
| `cols`, `rows` | integer | the grid's size |
| `depth` | m | shallower than this is marked |
| `mask` | list of strings | `rows` strings of `cols` characters, `"0"` or `"1"`, south row first |

Each boat in `loaded`: `id`, `controller`, `profile` (the physics profile it
sails with, e.g. `"realistic"`, `"arcade"`), and `limits`, what the boat can
actually do, so a client can scale its commands and a policy can tell which
boat it is on:

| Limit | Unit | MuJoCo | Unity |
|---|---|---|---|
| `rudder_max` | deg | 45 | 35 (`maxRudderAngle`) |
| `boom_range` | [min, max] deg | [0, 90] | [5, 85] (`minBoomAngle`, `maxBoomAngle`) |
| `rudder_rate` | deg/s | 30 | 70 (`rudderRateDegPerSec`) |
| `sheet_rate` | deg/s, of the maximum boom angle | 9 | 60 (`sheetRateDegPerSec`) |

**`ok`**: the request worked; nothing to report.

**`observe`**

| Field | Type | |
|---|---|---|
| `time` | number, s | since reset |
| `race_clock` | number or null, s | since the gun; null without a course |
| `wind` | `{direction, speed}` | the scenario's mean true wind (deg from, m/s) |
| `boats` | object | boat id → boat state, below |
| `events` | list | lockstep: everything that happened since the previous `observe` this session sent; always empty in real time |

Boat state:

| Field | Type | |
|---|---|---|
| `east`, `north` | m | position |
| `heading` | deg | compass |
| `speed` | m/s | over ground |
| `velocity` | `{east, north}` m/s | over ground |
| `yaw_rate` | deg/s | + = clockwise |
| `heel` | deg or null | + = starboard down |
| `rudder` | deg | actual rudder angle (it moves at a limited rate, and is clamped to the boat's limit) |
| `sail` | deg | the maximum boom angle in force (the sheet also moves at a limited rate) |
| `boom` | deg or null | actual boom angle, + = to starboard |
| `wind` | `{direction, speed}` | true wind at the boat (with gusts and calms) |
| `apparent_wind` | `{angle, speed}` | relative to the bow, + = from starboard |
| `depth` | m or null | null where not modelled |
| `aground` | boolean | touching land or the seabed |
| `collision` | boolean | touching another boat or an object |
| `capsized` | boolean | |
| `race` | object or null | null without a course; otherwise below |

Race state of a boat: `next` (index into the course sequence of the element to
pass next; 0 = the start; once the boat has finished, the length of the
sequence), `ocs` (over early, must return behind the start
line), `finished`, `passed` (race clock at which each element was passed, null
for those not yet), `mark_touches` (how often the boat touched a course mark;
buoys do not count).

**`event`** (real time only, sent the moment it happens; in lockstep the same
objects arrive in `observe.events`):

| Field | Type | |
|---|---|---|
| `time` | number, s | since reset |
| `kind` | string | see below |
| `boat` | string or null | the boat it happened to; null for `gun` |
| `element` | integer or null | course element index, for race events |
| `mark` | string or null | mark name, for `mark_touched` |
| `other` | string or null | what the boat collided with: a boat id, `"mark"` (a course mark), `"buoy"` (one of `loaded.buoys`), or another object kind the simulator names (Unity: `barrel`, `motorboat`, `whale`, `rock`, `object`) |

Kinds: `gun`; `started`, `ocs`, `ocs_cleared`, `rounded`, `gate`, `finished`,
`mark_touched` (race: a course mark, which also gives a `collision` with
`"mark"`); `aground`, `afloat`, `collision`, `capsized`, `righted`.
`aground` and `capsized` are sent when the state begins, `afloat` and
`righted` when it ends.

**`render`**: `time`, `boat`, `camera`, `width`, `height`, `format`, and
`data`: the image file (JPEG or PNG) in base64.

**`error`**: `code`, `message` (for people), `re` when it answers a request.

## Modes: lockstep and real time

**Lockstep** (`mode: "lockstep"`): tests, training, the hackathon.

- Time advances only inside `step`. Between steps the world is frozen, however
  long the client thinks; there is no timeout.
- An action applies from the first tick after it arrives and holds until the
  next one.
- Deterministic: the same simulator build, scenario, seed and sequence of
  requests give the same observations, bit for bit on the same machine.
  Rendering never changes the state.
- Headless and faster than real time where the simulator can run without
  graphics (`cameras` is empty then).

**Real time** (`mode: "realtime"`): a person playing at an event, a bot racing
them.

- The world runs at wall-clock speed times `realtime_factor`, from the moment
  the simulator answers `reset`. `step` is refused with `wrong_mode`.
- The simulator applies the latest `act` for each boat at its next tick; a
  boat whose client goes quiet keeps its last action.
- With `observe_hz` > 0 the simulator sends `observe` (without `re`) at that
  rate; `observe` on request still works. Events are sent as `event` messages
  as they happen.
- Not deterministic: timing depends on the machine and the network.

## Several boats

- One session, one controlling client, any number of boats (up to
  `max_boats`). The client names the boats in `load`; every per-boat field,
  in requests and replies, is an object keyed by boat id.
- A boat with `controller: "builtin"` is sailed by the simulator's bot, one
  with `controller: "human"` by a person at the simulator (real time only).
  Actions for either are refused with `bad_request`. Both appear in `observe`
  like every other boat, with their race state, so a client bot can race a
  person.
- Boats collide with each other unless `load` sets `boat_collisions: false`
  (then `collision` and the `collision` event never name another boat). A
  simulator that cannot switch them answers `unsupported` for `false`.
- Hackathon races with several participants run their bots in one runner
  process that holds the connection (see [Open questions](#open-questions)).

## Errors

An error answers the request that caused it; the request has no effect, so the
session is in the same state as before it. Codes:

| Code | When | Connection |
|---|---|---|
| `version_mismatch` | `hello` with another major version (or minor, while major is 0) | closed |
| `bad_request` | malformed JSON, a missing or mistyped field, a value out of range (rudder beyond ±45, sail outside 0–90, `seconds` ≤ 0) | stays |
| `unknown_type` | a `type` the simulator does not know | stays |
| `not_ready` | a request before `hello`, or one that needs a scenario before `load` / `reset` | stays |
| `unknown_scenario`, `unknown_map` | `load` names something the simulator does not have | stays |
| `invalid_scenario` | an inline scenario that fails the checks of `scripts/scenario.py` | stays |
| `unknown_boat` | a boat id not in the session | stays |
| `wrong_mode` | `step` in real time | stays |
| `unsupported` | an option, camera or feature this simulator lacks (e.g. `render` when headless) | stays |
| `unsupported` | a second client connects while a session lasts (no `re`) | that connection closed |
| `internal` | the simulator failed | closed |

Values out of the protocol's range are errors, not clamped: a sign or unit
mistake in a bot should fail loudly. Within that range, the boat's own limits
(Unity's rudder stops at 35°, its boom between 5° and 85°) apply: the simulator
saturates the command there and reports the actual angle in `observe`. The
limits are in `loaded`, so a client never has to find out by saturating.

## Examples

A lockstep session with Unity: handshake, a two-boat race on its built-in
Island Sprint (`RaceMaps.Sprint`, which Unity can load today), one step with
an action, a camera image. Messages from the client are marked →, from the
simulator ←. With MuJoCo the same session would load a scenario file such as
`landgraben_race`, with one boat (`max_boats` 1, no built-in bot), and report
`heel` and `depth` as null.

→
```json
{"type": "hello", "id": 1, "protocol": "0.2", "client": "example-bot/0.1", "mode": "lockstep"}
```
←
```json
{"type": "hello", "re": 1, "protocol": "0.2", "simulator": "unity-sailboat",
 "simulator_version": "8173c84", "mode": "lockstep", "tick": 0.02,
 "cameras": ["onboard", "chase", "chart"],
 "options": ["physics", "hazards", "wave_height", "boat_collisions", "randomise_hazards"],
 "max_boats": 8}
```
→ (`blue` takes the first start slot; `red` is Unity's C# bot)
```json
{"type": "load", "id": 2, "scenario": "sprint", "seed": 7,
 "boats": [{"id": "blue"},
           {"id": "red", "start": {"east": -45, "north": -14, "heading": 90}, "controller": "builtin"}],
 "options": {"hazards": false, "boat_collisions": true}}
```
←
```json
{"type": "loaded", "re": 2, "scenario": "sprint", "map": "sprint", "start_time": 10,
 "boats": [{"id": "blue", "controller": "external", "profile": "arcade",
            "limits": {"rudder_max": 35, "boom_range": [5, 85], "rudder_rate": 70, "sheet_rate": 60}},
           {"id": "red", "controller": "builtin", "profile": "arcade",
            "limits": {"rudder_max": 35, "boom_range": [5, 85], "rudder_rate": 70, "sheet_rate": 60}}],
 "course": {"marks": {"committee": [0, -25], "pin": [0, 25], "m1": [145, 32], "m2": [48, -120],
                      "m3": [185, -208], "finish-boat": [62, -337], "finish-pin": [34, -303]},
            "sequence": [{"start": ["committee", "pin"], "time": 10},
                         {"round": "m1", "side": "starboard", "via": [[78, 72]]},
                         {"round": "m2", "side": "port"},
                         {"round": "m3", "side": "starboard"},
                         {"finish": ["finish-boat", "finish-pin"], "via": [[132, -224], [108, -268]]}]},
 "buoys": [],
 "hazards": [],
 "land": {"east": -248, "north": -540, "cell": 4, "cols": 159, "rows": 193, "depth": 3,
          "mask": ["000000…", "…"]}}
```
→
```json
{"type": "reset", "id": 3}
```
←
```json
{"type": "observe", "re": 3, "time": 0.0, "race_clock": -10.0,
 "wind": {"direction": 0, "speed": 8.0},
 "boats": {
   "blue": {"east": -45.0, "north": 0.0, "heading": 90.0, "speed": 0.0,
            "velocity": {"east": 0.0, "north": 0.0}, "yaw_rate": 0.0, "heel": 0.0,
            "rudder": 0.0, "sail": 45.0, "boom": 0.0,
            "wind": {"direction": 0, "speed": 8.0}, "apparent_wind": {"angle": -90.0, "speed": 8.0},
            "depth": 20.0, "aground": false, "collision": false, "capsized": false,
            "race": {"next": 0, "ocs": false, "finished": false,
                     "passed": [null, null, null, null, null], "mark_touches": 0}},
   "red": {"east": -45.0, "north": -14.0, "heading": 90.0, "speed": 0.0,
           "velocity": {"east": 0.0, "north": 0.0}, "yaw_rate": 0.0, "heel": 0.0,
           "rudder": 0.0, "sail": 45.0, "boom": 0.0,
           "wind": {"direction": 0, "speed": 8.0}, "apparent_wind": {"angle": -90.0, "speed": 8.0},
           "depth": 20.0, "aground": false, "collision": false, "capsized": false,
           "race": {"next": 0, "ocs": false, "finished": false,
                    "passed": [null, null, null, null, null], "mark_touches": 0}}},
 "events": []}
```
Head up a little and ease the sheet, then sail 12 s: past the gun and over
the start line.

→
```json
{"type": "step", "id": 4, "seconds": 12.0, "boats": {"blue": {"rudder": -3, "sail": 50}}}
```
←
```json
{"type": "observe", "re": 4, "time": 12.0, "race_clock": 2.0,
 "wind": {"direction": 0, "speed": 8.0},
 "boats": {
   "blue": {"east": 3.1, "north": 1.8, "heading": 86.0, "speed": 4.6,
            "velocity": {"east": 4.59, "north": 0.32}, "yaw_rate": -0.8, "heel": 11.0,
            "rudder": -3.0, "sail": 50.0, "boom": 47.0,
            "wind": {"direction": 0, "speed": 8.0}, "apparent_wind": {"angle": -64.0, "speed": 9.4},
            "depth": 20.0, "aground": false, "collision": false, "capsized": false,
            "race": {"next": 1, "ocs": false, "finished": false,
                     "passed": [1.3, null, null, null, null], "mark_touches": 0}},
   "red": {"east": 5.2, "north": -12.6, "heading": 88.0, "speed": 4.9,
           "velocity": {"east": 4.9, "north": 0.17}, "yaw_rate": 0.3, "heel": 12.0,
           "rudder": 1.0, "sail": 48.0, "boom": 46.0,
           "wind": {"direction": 0, "speed": 8.0}, "apparent_wind": {"angle": -62.0, "speed": 9.5},
           "depth": 20.0, "aground": false, "collision": false, "capsized": false,
           "race": {"next": 1, "ocs": false, "finished": false,
                    "passed": [0.8, null, null, null, null], "mark_touches": 0}}},
 "events": [{"time": 10.0, "kind": "gun", "boat": null},
            {"time": 10.8, "kind": "started", "boat": "red", "element": 0},
            {"time": 11.3, "kind": "started", "boat": "blue", "element": 0}]}
```
→
```json
{"type": "render", "id": 5, "boat": "blue", "camera": "onboard", "width": 224, "height": 224}
```
←
```json
{"type": "render", "re": 5, "time": 12.0, "boat": "blue", "camera": "onboard",
 "width": 224, "height": 224, "format": "jpeg", "data": "/9j/4AAQSkZJRgABAQAAAQABAAD..."}
```

Real time at an event: a person sails `yellow`, a bot sails `blue` and wants
an observation five times a second.

→
```json
{"type": "hello", "id": 1, "protocol": "0.2", "client": "event-bot/0.1", "mode": "realtime", "observe_hz": 5}
```
→
```json
{"type": "load", "id": 2, "scenario": "sprint",
 "boats": [{"id": "yellow", "controller": "human"}, {"id": "blue"}]}
```
→ (after `loaded` and a `reset`: bear away round Mark 1, left to starboard)
```json
{"type": "act", "id": 4, "boats": {"blue": {"rudder": 8, "sail": 75}}}
```
←
```json
{"type": "ok", "re": 4}
```
← (sent on its own; `events` is always empty in real time; `yellow` left out
here only to keep the example short)
```json
{"type": "observe", "time": 38.4, "race_clock": 28.4, "wind": {"direction": 0, "speed": 8.0},
 "boats": {"blue": {"east": 151.6, "north": 40.2, "heading": 118.0, "speed": 5.1,
                    "velocity": {"east": 4.5, "north": -2.39}, "yaw_rate": 9.0, "heel": 8.0,
                    "rudder": 8.0, "sail": 75.0, "boom": 71.0,
                    "wind": {"direction": 0, "speed": 8.0},
                    "apparent_wind": {"angle": -95.0, "speed": 7.1},
                    "depth": 20.0, "aground": false, "collision": false, "capsized": false,
                    "race": {"next": 1, "ocs": false, "finished": false,
                             "passed": [1.3, null, null, null, null], "mark_touches": 0}}},
 "events": []}
```
←
```json
{"type": "event", "time": 39.1, "kind": "rounded", "boat": "blue", "element": 1}
```

An inline scenario on Unity's Island Sprint map with a name, its own course
and a buoy to keep clear of. The buoy comes back in `loaded.buoys` with the
radius it has in Unity; the course comes back as sent (every mark is used).
The map's hazards stay on (no `hazards: false` option): `loaded.hazards` lists
its 7 rock spires and 27 barrels, two of them shown here.

→
```json
{"type": "load", "id": 2, "name": "sprint_short",
 "scenario": {"map": "sprint", "boat": {"east": -45, "north": 0}, "wind": {"direction": 0, "speed": 8},
              "waypoints": [[145, 45], [-10, 40]],
              "buoys": [{"east": 70, "north": 16, "color": "yellow"}],
              "course": {"marks": {"pin": [0, 25], "committee": [0, -25], "top": [145, 32],
                                   "fin_a": [-20, 60], "fin_b": [-20, 20]},
                         "sequence": [{"start": ["pin", "committee"], "time": 5},
                                      {"round": "top", "side": "port"},
                                      {"finish": ["fin_a", "fin_b"]}]}}}
```
←
```json
{"type": "loaded", "re": 2, "scenario": "sprint_short", "map": "sprint", "start_time": 5,
 "boats": [{"id": "boat", "controller": "external", "profile": "arcade",
            "limits": {"rudder_max": 35, "boom_range": [5, 85], "rudder_rate": 70, "sheet_rate": 60}}],
 "course": {"marks": {"pin": [0, 25], "committee": [0, -25], "top": [145, 32],
                      "fin_a": [-20, 60], "fin_b": [-20, 20]},
            "sequence": [{"start": ["pin", "committee"], "time": 5},
                         {"round": "top", "side": "port"},
                         {"finish": ["fin_a", "fin_b"]}]},
 "buoys": [{"east": 70, "north": 16, "color": "yellow", "radius": 0.8}],
 "hazards": [{"kind": "rock", "east": 72.47, "north": -133.92, "radius": 1.88},
             {"kind": "barrel", "east": 68.15, "north": 49.1, "radius": 1.63}]}
```

Errors: a client of another major version, and a lockstep request in real
time.

→
```json
{"type": "hello", "id": 1, "protocol": "1.0", "client": "future-bot/2.0", "mode": "lockstep"}
```
← (then the simulator closes the connection)
```json
{"type": "error", "re": 1, "code": "version_mismatch",
 "message": "client speaks protocol 1.0, this simulator speaks 0.2"}
```
→
```json
{"type": "step", "id": 9, "seconds": 0.1}
```
←
```json
{"type": "error", "re": 9, "code": "wrong_mode",
 "message": "step is for lockstep sessions; this one runs in real time"}
```

## Mapping to ROS and to Unity

What the adapters do; neither needs more than renaming and the conversions
listed.

| Protocol | ROS (`boat_msgs`) | Unity (`SailboatEnv`, `BoatObservation`) |
|---|---|---|
| `east`, `north` | `BoatInfo.x`, `.y` | `position.x`, `position.z` |
| `velocity` | `BoatInfo.velocity_x`, `.velocity_y` | rigid body velocity x, z |
| `speed` | `BoatInfo.velocity_magnitude` | horizontal speed over ground, \|(x, z)\| of the rigid body's velocity (not `speedMps`, the signed speed along the bow) |
| `heading` | `BoatInfo.heading`, `/sense/heading` | `headingDeg` |
| `yaw_rate` (deg/s, + = clockwise) | `BoatInfo.yaw_rate`: rad/s, + = clockwise as published (see open questions) | angular velocity about y, in deg/s |
| `rudder` | `RudderAngle.angle`, `BoatInfo.rudder_angle` | `SetAction(rudder = deg / maxRudderAngle)`, clamped to [−1, 1]; reported `rudderAngleDeg` |
| `sail` | `SailAngle.sail_angle`, `BoatInfo.sail_angle` | `SetAction(sheet = (deg − minBoomAngle) / (maxBoomAngle − minBoomAngle))`, clamped to [0, 1] |
| `boom` | — | `boomAngleDeg` |
| `heel` | — (MuJoCo: null) | `heelDeg` |
| `wind` | `Wind.angle`, `.speed` (`/sense/wind`) | `trueWind` is the air's velocity: direction = bearing of −`trueWind` |
| `apparent_wind` | — | `apparentWindAngleDeg`, `apparentWindSpeed` |
| `depth` | — (MuJoCo: null) | `waterDepth` |
| `aground` | `/sense/collision` | keel or hull on the seabed |
| `capsized` | — (false) | `capsized` |
| `race.next`, `ocs`, `finished`, `passed` | — (race logic in the stack: roadmap step 6) | `RaceEntrant.NextWaypoint` (course length once `Finished`), `Ocs`, `Finished`, `PassTimes` |
| `loaded.land` | the map (`map_path`): `maps/unity_<map>.geojson`, exported by `scripts/export_unity_maps.py` | `IslandManager.GetWaterDepth` at each cell's centre |
| `loaded.buoys` | `/chart/buoys` (JSON, with chart `buoys`) | `RaceMapDefinition.marks` the course does not use (channel buoys, danger marks) and the scenario's `buoys`, spawned as `FloatingMark`s |
| `loaded.hazards` | `/chart/hazards` (JSON, with chart `hazards`) | `RaceManager.Rocks` (radius × 1.25, the spire's widest waterline) and `RaceManager.Barrels` (`anchor`; radius: the barrel's collider plus `driftRadius`) |
| `race_clock` | — | `RaceManager.RaceClock` |
| `time` | the simulated `/clock` | `EnvironmentManager.SimTime` |
| `load.scenario` | `/env/create` (`EnvironmentCreation`) + map name | built in: `"sprint"` (`RaceMaps.Sprint`), `"archipelago"` (`RaceMaps.Archipelago`); inline: a scenario on one of those maps (`"map": "sprint"` or `"archipelago"`), built as a `RaceMapDefinition` (course mapping in `scenarios/README.md`); scenarios on the KML maps only after shared maps (roadmap step 7) |
| `reset` | `/env/reset_simulation` | `SailboatEnv.ResetEpisode(windSeed: seed, waveSeed: seed + 1)` |
| `load.options.boat_collisions` | — (one boat) | `GameBootstrap.SetBoatCollisions` |
| `controller: "builtin"` / `"human"` | — | `CourseAutopilot` / the keyboard's `IBoatControlSource` |

The ROS adapter is `src/protocol_bridge`: `protocol_bridge_node` takes the place of
`simulation_node` (`launch_graph.py sim:=unity scenario:=…`), steps the
simulator in lockstep and owns the simulated clock (`/clock`), paced at
`realtime_factor`; `scripts/closed_loop.py --sim unity` runs the same nodes
in-process through `protocol_bridge.physics.ProtocolPhysics`, deterministically.
`loaded.land` reaches the planner as a map file (`maps/unity_<map>.geojson`,
catalog name = the simulator's map name).

## Open questions

Each with the recommendation taken in this draft, and the alternative.

1. **Encoding.** *Recommended:* JSON. Observations are about 1 KB; at tens of
   steps per second that is nothing, and JSON is readable in logs and from a
   browser. *Alternative:* MessagePack or CBOR with the same structure, if
   profiling of training runs asks for it; it would be negotiated in `hello`
   (an `encoding` field), so JSON clients keep working.
2. **Images.** *Recommended:* base64 in the `render` reply (one message, one
   parser; costs a third more bytes). *Alternative:* the `render` reply as a
   JSON header followed by one binary WebSocket message with the raw JPEG,
   once training needs many images per second.
3. **Several clients in one race.** *Recommended:* one controlling connection
   per session; a hackathon runner loads each participant's bot (a Python
   function `act(observation) -> action`) and holds the connection. Simple,
   and lockstep stays trivially deterministic. *Alternative:* one connection
   per boat (`join` a session by name), with a lockstep barrier: the world
   steps when every boat's client has sent its `step`. Needed if bots must run
   as separate processes or on other machines; it can be added later without
   changing the messages above.
4. **Addressing boats.** *Recommended:* string ids chosen by the client in
   `load`, per-boat data in objects keyed by id (readable, and stable when a
   boat is added). *Alternative:* indices, as Unity's `RaceEntrant.Index`;
   shorter but easy to mix up.
5. **Rudder and sail units.** *Recommended:* degrees, as `boat_msgs`; each
   simulator saturates at its own boat's limits (MuJoCo ±45°, Unity ±35°,
   boom 5–85°), announces them in `loaded` and reports the actual angles. *Alternative:* normalised commands in [−1, 1]
   and [0, 1], as Unity's `BoatControls`; boat-independent, but a policy
   trained on one boat would mean a different angle on the other.
6. **Out-of-range actions.** *Recommended:* `bad_request`. *Alternative:*
   clamp silently, kinder to quick hackathon bots, but it hides sign errors.
7. **Yaw rate in `boat_msgs`.** `BoatInfo.msg` documents `yaw_rate` as
   + = turning left, but the simulation publishes + = clockwise
   (`sailboat_simulation.py` negates MuJoCo's value) and the LQR controller
   relies on that. The protocol uses + = clockwise in deg/s. *Recommended:*
   correct the comment in `BoatInfo.msg` (a comment only; no consumer
   changes).
8. **Scenarios by name or inline.** *Recommended:* the Python client always
   sends scenarios inline (it reads the YAML and checks it with
   `scripts/scenario.py`), so a simulator does not need this repository's
   `scenarios/`. By name stays allowed for scenarios built into a simulator.
   Maps are by name either way: until the shared maps of roadmap step 7,
   Unity only knows its own maps and answers `unknown_map` for the KML ones,
   and MuJoCo does not know Unity's.
9. **Determinism.** *Recommended:* promise bit-identical replays only for the
   same build on the same machine; across machines, "the same within
   floating-point noise". Unity's physics is not guaranteed bit-identical
   across platforms.
10. **Start time.** The course gives the gun as seconds after reset (Unity's
    `countdownSeconds`, measured from `RaceManager.Restart`, which
    `ResetEpisode` calls). A wall-clock start time for the real boat would be
    the adapter's business, not the course's.
