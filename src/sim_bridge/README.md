# sim_bridge

A simulator behind the [simulator protocol](../../docs/sim_protocol.md) (the
Unity game's headless server, or any other) in place of the MuJoCo
`simulation_node`. The planner, route follower and controller run unchanged and
sail the Unity boat: waves, gusts, wind shifts and heel included.

| | |
|---|---|
| `sim_bridge.physics.ProtocolPhysics` | The simulator as physics with `SailboatSimulation`'s methods (`step`, `get_status`, `set_rudder`, ...), stepped in lockstep. No ROS. |
| `sim_bridge_node` | The simulation node's topics over it: publishes `/sense/boat_info`, `/sense/heading`, `/sense/wind`, `/sense/collision`, `/clock`; subscribes `/control/rudder`, `/control/sail`, `/env/reset_simulation`. |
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
