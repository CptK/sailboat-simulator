# graph_route_planner

Turns a mission's via points into a route the boat can actually sail: around land and islands,
keeping a margin from shore, and tacking where a leg points into the wind. The ROS node publishes
the route for `route_follower` and replans it when it goes stale.

```
/planning/mission ──> graph_route_planner ──> /planning/target_route ──> route_follower
```

## Documentation

- [Package overview](https://cptk.github.io/sailboat-simulator/ros/api/graph_route_planner/):
  how the planner works, running it with and without ROS, maps
- [The node](https://cptk.github.io/sailboat-simulator/ros/graph_route_planner_node/): topics and
  parameters
- The same text is in the docstrings, starting with `graph_route_planner/__init__.py`

## Quick start

```bash
colcon build --packages-select graph_route_planner

python3 scripts/sim/run_simulation_graph.py                                    # the whole stack
ros2 run graph_route_planner graph_route_planner_cli kornaten --wind 90    # plan once, plot
ros2 run graph_route_planner graph_route_planner_viewer landgraben         # click, tune, replan
pytest src/graph_route_planner/test                                        # most need no ROS
```

Parameters are in [`resource/parameters.yaml`](resource/parameters.yaml); maps are in the
repository's [`maps/`](../../maps) directory.
