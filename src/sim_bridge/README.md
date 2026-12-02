# sim_bridge

A simulator behind the [simulator protocol](../../docs/sim_protocol.md) (the
Unity game's headless server, or any other) in place of the MuJoCo
`simulation_node`. The planner, route follower and controller run unchanged and
sail the Unity boat: waves, gusts, wind shifts and heel included.

| | |
|---|---|
| `sim_bridge.physics.ProtocolPhysics` | The simulator as physics with `SailboatSimulation`'s methods (`step`, `get_status`, `set_rudder`, ...), stepped in lockstep. No ROS. |
| `sim_bridge_node` | The simulation node's topics over it: publishes `/sense/boat_info`, `/sense/heading`, `/sense/wind`, `/sense/collision`, `/clock`, and, as the scenario's [sensor profile](#sensor-profiles) allows, `/sense/depth`, `/sense/race`, `/sense/camera/<camera>`, `/chart/*`, `/mission/instruction`; subscribes `/control/rudder`, `/control/sail`, `/env/reset_simulation`. |
| `resource/unity_profile.yaml` | The stack's parameters for the Unity boat (6.5 m hull, turns at 10-15 deg/s), layered over each package's `parameters.yaml`. |

Needs `sim_protocol` (`pip install -e src/sim_protocol`, in `requirements.txt`).

## Run

Start the Unity server first (in the unity-sailboat project):

    Unity -batchmode -nographics -projectPath . \
      -executeMethod SailSim.Protocol.EditorTools.ProtocolServerRunner.Run -logFile server.log

Deterministic, in one process, as fast as the simulator steps (about 3x real
time on a laptop; the planner's replanning is most of it):

    python3 scripts/closed_loop.py unity_sprint --sim unity --plot run.png
    python3 scripts/closed_loop.py unity_sprint --sim unity --wind 0 14 --wave-height 1.5 --opponent

`--opponent` adds Unity's own bot as a second boat (sailing through ours), so
one run times both. `--hazards` leaves barrels, whales and motorboats on.
`--profile none` keeps the MuJoCo-tuned parameters.

Live, with ROS nodes and the ROS clock (from a Docker container the server is
`ws://host.docker.internal:8765`):

    python3 scripts/run_simulation_graph.py -s unity_sprint --sim unity
    ros2 launch launch/launch_graph.py sim:=unity scenario:=scenarios/unity_sprint.yaml map:=sprint

## What it does

- Loads the scenario (sent inline) and steps it every `step` seconds (0.04,
  two Unity ticks) with the latest rudder and sail; publishes what the
  simulator observed. `/sense/wind` is the true wind at the boat (gusts and
  shifts, as a wind sensor measures it); `wind_source: mean` gives the
  scenario's wind instead, as MuJoCo's.
- Holds the boat until the start gun (rudder centred, sail eased): the stack
  has no start logic yet (roadmap step 6), and its controller would steer for a
  default heading at once.
- Sends the scenario's wind and waypoints (`/env/wind`, `/planning/mission`),
  repeating until the planner publishes a route, and keeps simulated time still
  until then (the planner takes tens of wall seconds to build its graph).
- `/env/create` and `/env/wind` changes do nothing: the scenario sets both.

## Sensor profiles

A scenario's `sensors`, `chart` and `instruction` (format:
[scenarios/README.md](../../scenarios/README.md#sensors-and-chart)) decide which topics a
policy may use, and the bridge publishes those. The bridge holds the
full state; the simulator judges the race. Without them the profile is `full`: every topic below
but the camera, as before.

| Topic | Type | Published with |
|---|---|---|
| `/sense/boat_info` | `BoatInfo` | `gps`, `compass` and `speed` (rudder and sail with `rig`, else NaN) |
| `/sense/heading` | `Heading` | `compass` |
| `/sense/wind` | `Wind` | `wind`: the true wind at the boat |
| `/sense/collision` | `Bool` | `contact`: aground |
| `/sense/depth` | `std_msgs/Float32` | `depth`, m (NaN where the simulator has none) |
| `/sense/race` | `std_msgs/String` | `race`: JSON `{"time", "race_clock", "race"}`, every step |
| `/sense/camera/<camera>` | `sensor_msgs/Image` | `camera.<camera>`, if the simulator renders (Unity with graphics): rgb8, `camera_width` × `camera_height`, `camera_rate` images per simulated second |
| `/chart/land`, `/chart/marks`, `/chart/buoys`, `/chart/hazards` | `std_msgs/String`, latched | the chart item: JSON of its `loaded` fields (`{"map", "land"}`, `{"course", "start_time"}`, `{"buoys"}`, `{"hazards"}`) |
| `/mission/instruction` | `std_msgs/String`, latched | an instruction |
| `/planning/mission`, `/env/wind` | `Route`, `Wind` | `chart.marks`: the scenario's waypoints sail the course |
Other boats (sensor `boats`) are not published.

**The autopilot's inputs.** `controller_node` steers `/planning/desired_heading` from
`/sense/boat_info` and `/sense/wind`, so with `autopilot` (the default) the bridge publishes
those two whatever the profile says. Under a profile without them (`vla`) they are there for the
controller only: a policy node must not subscribe to them. The profile says what a policy may
use; `sim_bridge/topics.py` holds that table (the bridge publishes by it), and
`scripts/check_policy_topics.py` checks running nodes against it:

    python3 scripts/check_policy_topics.py --scenario scenarios/unity_sprint_vla.yaml --watch 120

It lists every node but the stack's own, with what it subscribes to and publishes, and exits 1
when one goes beyond the profile (a policy publishes only `/planning/desired_heading`, or
`/control/*` with `--commands direct`). For a competition: hand out the launch file, run each
submission in its own container, and run the check beside it. It sees ROS topics only; files and
other network access are the container's to restrict.

What runs with each preset:

| Preset | Planner and route follower | Your node |
|---|---|---|
| `full`, `navigator` | sail the mission as before | may replace any of them |
| `sailor` | have `/sense/boat_info` but no mission (no marks on the chart) | publishes `/planning/mission` or `/planning/desired_heading` from the camera and the land |
| `vla` | idle: no mission (and they must not read the autopilot's inputs) | publishes `/planning/desired_heading` from `/sense/camera/onboard` and `/mission/instruction` |

The planner and route follower load the land from `maps/` (the `map` launch argument), not from
`/chart/land`, so the bridge cannot take it away from them: with `chart.land` off, leave them
out.

Parameters (launch arguments of `sim_bridge.launch.py`; `sensors` and `camera_rate` also of
`launch_graph.py`):

| Parameter | Default | |
|---|---|---|
| `sensors` | `""` | the scenario's profile; or a preset (`navigator`), or sensors `gps,compass,...` (the chart then: everything) |
| `instruction` | `""` | the scenario's; or this text |
| `camera_rate` | 2.0 | images per simulated second; each costs a render (Unity: about 7 ms for 224 × 224 on a laptop) |
| `camera_width`, `camera_height` | 224, 224 | pixels |
| `autopilot` | true | publish `/sense/boat_info` and `/sense/wind` for `controller_node` whatever the profile; false when a policy steers `/control/*` itself |

    scripts/unity_live.sh unity_sprint_vla                   # the scenario's profile
    scripts/unity_live.sh unity_sprint sensors:=navigator    # another one

## Maps

The planner needs the land. Unity sends it as `loaded.land`;
`scripts/export_unity_maps.py` turns it into `maps/unity_sprint.geojson` and
`maps/unity_archipelago.geojson`, catalogued as `sprint` and `archipelago`,
the names Unity uses. So `map: sprint` means the same water in Unity, in the
planner and route follower, in scenario checks, and in MuJoCo.

## Unity scenarios

`scenarios/unity_sprint.yaml` and `scenarios/unity_archipelago.yaml` are Unity's
own courses, with `course_waypoints(course, via=False)` as the mission: a
point 25 m out on each rounding ray, through each line. The course's via
points are left out: they steer the C# bot, which has no map, through gaps
too tight for this boat to turn in; the planner finds its own way.
