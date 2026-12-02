# Scenarios

One YAML file per scenario: a map from `maps/catalog.yaml` plus the boat's
start, the wind, buoys and the via points of the course, and optionally a race
course with racing rules (see [Course](#course)).

The easy way to make or change one is the editor — click to place the boat,
waypoints and buoys, drag to move, see the planned route live, save:

```bash
python scripts/scenario_editor.py landgraben                 # edit an existing one
python scripts/scenario_editor.py my_course --map kornaten   # start a new one
```

(It needs a display; in the container, `export DISPLAY=host.docker.internal:0`.
Saving rewrites the file, so comments inside it are not kept; the description
is.) Run one with

```bash
python scripts/run_simulation_graph.py --scenario landgraben
python scripts/run_simulation_graph.py --list           # what is there
python scripts/render_maps.py landgraben --scenarios    # see the course on its map
```

The format, with every field (see [`sim_protocol/scenario.py`](../src/sim_protocol/sim_protocol/scenario.py)
for details; `scripts/scenario.py` re-exports it, and the Python client runs the same checks):

```yaml
description: A lap around the island.          # optional, free text
map: landgraben                                 # name from maps/catalog.yaml
boat: {east: 0, north: -38}                     # start, local metres
wind: {direction: 180, speed: 4}                # degrees it blows FROM (0 = north), m/s
buoys:                                          # optional
  - {east: -10, north: -30, color: orange}      # orange red green yellow blue white black
  - {east: 22, north: -22, color: [1, 0, 0]}    # ... or RGB in [0, 1]
waypoints:                                      # via points, rounded in order
  - [27, -12]
  - {east: 27, north: 8}
planner:                                        # optional
  grid_spacing: 6          # tacking grid, metres (default 10; ~20 for big maps)
  max_leg_distance: 120    # longest leg, metres; 0 = whole map (default)
  planning_delay: 15       # seconds to wait for the first route (default 5)
video:                                          # optional
  speedup: 4               # simulated seconds per video second (default 4)
  fps: 30                  # video frame rate (default 30)
  enabled: true            # false: record the sail, render no video
course:                                         # optional: a race, see below
  marks: {...}
  sequence: [...]
```

Positions are the map's local (east, north) metres, as `render_maps.py` draws
them. Before anything is launched, the run script checks the file and that the
boat, buoys and via points are on water.

## Course

A scenario can also describe a race: an optional `course` section with marks
and the elements to pass, in order. It is the same course format the Unity
game uses (`RaceMapDefinition` in `Assets/Scripts/Race/RaceCourse.cs`), and the
rules below are the ones its `RaceManager` enforces, so a race judged by
either simulator, or later by the boat itself, agrees.
[`scenarios/landgraben_race.yaml`](landgraben_race.yaml) is a full example.

```yaml
course:
  rounding_radius: 40          # optional, m (default 250, as in the Unity game)
  marks:                       # name: [east, north] or {east, north}
    pin: [10, -62]
    committee: [10, -42]
    red: [44, -44]
    gate_w: [52, 0]
    gate_e: [61, 0]
    top: [10, 76]
    finish_pin: [-25, -30]
    finish_boat: [-8, -30]
  sequence:                    # a start, any rounds and gates, a finish
    - {start: [pin, committee], time: 20}
    - {round: red, side: port}
    - {gate: [gate_w, gate_e]}
    - {round: top, side: port, via: [[50, 52]]}
    - {finish: [finish_pin, finish_boat], via: [[-64, 20], [-50, -15]]}
```

| Element | Written as | Counts when the boat ... |
|---|---|---|
| start | `{start: [a, b], time: s}` | crosses the line a–b towards the next element, after the gun, and was not over early |
| round | `{round: m, side: port\|starboard}` | crosses the rounding ray of mark m in the rounding direction, within `rounding_radius` of m |
| gate | `{gate: [a, b]}` | crosses the line a–b in the direction of the leg into it |
| finish | `{finish: [a, b]}` | crosses the line a–b in the direction of the leg into it; the race is then over |
| via | `via: [[e, n], ...]` on a round, gate or finish | never: soft points a planner may sail through on the way to that element |

Marks are named (a letter, then letters, digits, `_` or `-`), so one mark can
serve twice, e.g. the same pin and committee boat for start and finish. The
precise rules:

- **Element point**: a round's mark, or the middle of a line or gate.
  **Legs** run between element points: the leg into an element comes from the
  previous point, the leg out of it goes to the next. Before the start the leg
  comes from the south; after the finish it goes on north. Via points never
  bend legs and never affect a rule.
- **Crossing a line**: between two physics ticks the boat's position moves
  from the back of the line to its front (or onto it), and the crossing point
  lies between the two ends, ends included. The front of a start line is the
  side the leg out of it points to; of a gate or finish line, the side the leg
  into it points to. Which end is written first does not matter.
- **Start**: the gun fires `time` seconds of simulated time after a reset
  (default 0); the race clock is the time since the gun, negative before it.
  Nothing counts before the gun. A boat on the front of the start line at the
  first tick at or after the gun is **over early** (OCS): it must return behind the
  line before its crossing counts.
- **Rounding**: the mark's rounding ray points from the mark to the outside of
  the turn, along (leg in − leg out). If the course runs straight past the mark
  (|leg in − leg out| < 0.1), the ray points to the side the boat passes on:
  right of the leg in for `port`, left of it for `starboard`. A rounding counts
  when the boat crosses the ray no farther than `rounding_radius` from the
  mark, moving counter-clockwise round the mark (seen from above, north up) for
  `port`, clockwise for `starboard`. Port means the mark is on the boat's left.
- Elements are passed strictly in order: only the next one is checked. A jump
  of more than 5 m between two ticks (a reset, a teleport) never counts as a
  crossing.

The loader checks that the course is well-formed: a start first and a finish
last (and nowhere else), every name a known mark, a side on every round, lines
of two different marks at least 1 m apart, consecutive elements at least 1 m
apart, and every line crossed at 10° or more by its leg (a leg along its line
leaves the crossing direction undefined). `check_positions` also requires the
marks and via points to be on water. It does not judge races; that is the
simulators' job (and later the race logic in the navigation stack).

For now `waypoints` stay required: they are what the current navigation stack
sails, which does not read the course yet. Marks are not drawn in MuJoCo
either; add buoys at the same positions to see them.

**In Unity** the course maps one to one: `start` → `WaypointKind.StartLine`,
`round` → `RoundPort` / `RoundStarboard`, `gate` → `Gate`, `finish` →
`FinishLine`, `via` → `CourseWaypoint.autopilotVia`, `time` →
`countdownSeconds`, `rounding_radius` → `RaceManager.roundingRadius`, marks →
`MarkSpec` at (x, z) = (east, north), its kind taken from its first use (line
ends: `StartPin` / `CommitteeBoat`, gate ends: `GateMark`, rounded: `CourseMark`).
Which end of a line is drawn as the committee boat (Unity: the starboard end,
seen crossing the line) is visual only: the rules treat both ends alike, and the
order the ends are written in changes nothing. Buoys become floating marks
that boats can hit and the built-in bot steers round; they are not course
marks.

## Depth (proposal, not implemented)

The maps here know land and water only. The Unity game also has depth: a
seabed that shelves up to each island, and shallows that grow with the waves
(its autopilot treats water shallower than 3 m plus the wave height as
ground). Depth belongs to the map, not the scenario, so the proposal is an
optional `depth` entry in `maps/catalog.yaml`:

```yaml
kornaten:
  file: Kornaten.kml
  # ...
  depth:
    contours:                  # water shallower than this many metres, as polygons
      2: Kornaten_2m.kml
      5: Kornaten_5m.kml
    default: 20                # m, depth of water outside every contour
```

Each contour file holds polygons in the same local frame and scale as the map;
the 2 m contour lies inside the 5 m one. A planner that needs `d` metres of
water (draft plus wave height) subtracts the shallowest contour of at least
`d` from the water, which is the same shapely operation it already does with
land, so nothing else in the planner changes. Maps without `depth` work as
today.

A depth raster (a grid of depths in local metres) is the alternative: exact,
and what Unity's depth field is, but planners would have to contour it
themselves, and it is harder to draw by hand or to take from OpenStreetMap
(which has no depths; sea charts do). Contours first, a raster only if a
planner needs continuous depth. Live depth at the boat comes through the
simulator protocol either way (`depth` in each boat's observation).

## Runs and videos

Every run is kept in its own directory, `runs/<scenario>_<date>_<time>/`: a
copy of the scenario, the recording of the sail (`recording.npz`) and the
video (`video_4x.mp4`, named after its speedup). The video is rendered after
the sail, as the scenario's `video` section says; rendering costs about 1 s per
15 frames here, so a higher speedup (fewer frames) renders faster.

`--video-speedup` and `--no-video` override the scenario for one run. To render
a run again, e.g. at real speed (it adds `video_1x.mp4`, keeping the other):

```bash
ros2 run simulation render_video --speedup 1             # the latest run
ros2 run simulation render_video runs/<run> --speedup 1  # a given one
```
