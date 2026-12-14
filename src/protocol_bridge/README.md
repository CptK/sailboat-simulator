# protocol_bridge

Puts a simulator that serves the [simulator protocol](../../docs/sim_protocol.md), such as the
Unity sailing game, in place of `mujoco_sim_node` (MuJoCo). The planner, route follower and
controller run unchanged and sail the Unity boat: waves, gusts, wind shifts and heel included.

```bash
ros2 launch launch/launch_graph.py sim:=unity scenario:=scenarios/unity_sprint.yaml map:=sprint
python3 scripts/sim/closed_loop.py unity_sprint --sim unity --plot run.png   # no ROS, one process
```

- `protocol_bridge_node` publishes the simulation node's `/sense` topics, and as the scenario's
  sensor profile allows, `/chart/*`, `/mission/instruction` and the camera; it subscribes to
  `/control/rudder` and `/control/sail`.
- `protocol_bridge.physics.ProtocolPhysics` is the simulator with `SailboatSimulation`'s
  methods, without ROS.
- `resource/unity_profile.yaml` holds the stack's parameters for the Unity boat.

It needs `sim_protocol` (`pip install -e src/sim_protocol`, in `requirements.txt`).

## Documentation

- [Sailing with Unity](../../docs/unity.md): start the simulator and run the stack on it
- [Package overview and API](https://cptk.github.io/sailboat-simulator/ros/api/protocol_bridge/):
  how the bridge works, sensor profiles, use without ROS
- [Node reference](https://cptk.github.io/sailboat-simulator/ros/protocol_bridge_node/): topics
  and parameters

## Tests

```bash
python3 -m pytest src/protocol_bridge/test
```
