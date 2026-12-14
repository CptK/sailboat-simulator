# route_follower

Steers the boat along a route it is given, without replanning it: straight at each waypoint,
tacking and jibing where the leg needs it, cutting soft tacking corners, and turning away from land
it sees ahead. It pairs with `graph_route_planner`, which plans the route, and the `controller`,
which turns the desired heading into rudder and sail commands.

```
/planning/target_route ──> route_follower ──> /planning/desired_heading ──> controller_node
```

## Documentation

- [Package overview](https://cptk.github.io/sailboat-simulator/ros/api/route_follower/): how it
  steers, running it with and without ROS
- [The node](https://cptk.github.io/sailboat-simulator/ros/route_follower_node/): topics and
  parameters
- The same text is in the docstrings, starting with `route_follower/__init__.py`

## Quick start

```bash
colcon build --packages-select route_follower

python3 scripts/sim/run_simulation_graph.py                       # the whole stack
ros2 launch route_follower route_follower.launch.py           # the node alone
pytest src/route_follower/test                                # needs ROS (rclpy)
```

Parameters are in [`resource/parameters.yaml`](resource/parameters.yaml).
