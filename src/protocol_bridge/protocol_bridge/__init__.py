"""Puts a protocol simulator, such as the Unity game, in place of the MuJoCo simulation.

The [simulator protocol][sim-protocol-page] is how simulators and their clients talk: a WebSocket,
JSON messages, one session at a time. Unity's sailing game serves it. This package lets the ROS
navigation stack sail such a simulator's boat unchanged, waves, gusts, wind shifts and heel
included. How to start Unity and run the stack on it is in
[Sailing with Unity][unity-page].

## How it works

protocol_bridge_node takes mujoco_sim_node's place. It loads the scenario into the simulator,
steps it in lockstep with the latest rudder and sail from /control, and publishes what the
simulator observed on the same /sense topics as the MuJoCo node, and the ROS clock. Until the
planner has a route it keeps the simulator still and sends the scenario's waypoints; until the
start gun it holds the boat.

ProtocolPhysics (protocol_bridge.physics) is the simulator with SailboatSimulation's methods,
without ROS: the node steps it, and so does scripts/sim/closed_loop.py --sim unity, which runs the
whole stack in one process.

## Running it in ROS

    ros2 launch launch/launch_graph.py sim:=unity scenario:=scenarios/unity_sprint.yaml map:=sprint

sim:=unity starts protocol_bridge_node instead of mujoco_sim_node, and layers
resource/unity_profile.yaml over the other nodes' parameters: the Unity boat has a 6.5 m hull
(MuJoCo's: 2.5 m) and turns at 10 to 15 degrees per second, so it needs wider waypoints, more
room from the shore and its own LQR config. Its topics and parameters are in
protocol_bridge.node.

## Without ROS

```python
from protocol_bridge.physics import ProtocolPhysics

physics = ProtocolPhysics("scenarios/unity_sprint.yaml", step=0.04)
physics.set_rudder(5.0)
physics.set_sail_angle(40.0)
while physics.time < 60.0:
    physics.step()
print(physics.get_status()["speed"])
physics.close()
```

Or the whole stack, deterministic and as fast as the simulator steps:

    python3 scripts/sim/closed_loop.py unity_sprint --sim unity --plot run.png

## Sensor profiles

A scenario's sensors, chart and instruction say what a policy may know (sim_protocol.sensors),
and the node publishes only those topics; the `sensors` parameter overrides the scenario's.
protocol_bridge.topics is the table, and scripts/bots/check_policy_topics.py checks running nodes
against it:

    python3 scripts/bots/check_policy_topics.py --scenario scenarios/unity_sprint_vla.yaml \\
        --watch 120

What runs with each preset:

| Preset | Planner and route follower | Your node publishes |
|---|---|---|
| full, navigator | sail the mission | anything: it may replace them |
| sailor | no mission: no marks on the chart | /planning/mission or a desired heading |
| vla | idle, and must not read /sense/boat_info | a desired heading, from camera and instruction |

The planner and route follower load the land from maps/, not from /chart/land, so with the
chart's land off, leave them out. For a competition, hand out the launch file, run each
submission in its own container, and run the check beside it: it sees ROS topics only, and files
and other network access are the container's to restrict.

## Maps

The planner needs the land. Unity sends it in its answer to the load, and
scripts/scenarios/export_unity_maps.py turns it into maps/unity_sprint.geojson and
maps/unity_archipelago.geojson, catalogued as sprint and archipelago, the names Unity uses. The
scenarios unity_sprint and unity_archipelago are Unity's own courses, with
sim_protocol.course.course_waypoints(course, via=False) as the mission.

The package needs sim_protocol: `pip install -e src/sim_protocol` (in requirements.txt).
"""
