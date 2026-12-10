# route_planner

Plans a route through waypoints on open water, tacking where a leg points into the wind, and
publishes the heading to steer along it. It knows nothing of land: on maps,
`graph_route_planner` and `route_follower` do this job.

```bash
ros2 launch route_planner route_planner.launch.py
ros2 topic pub --once /planning/target_route boat_msgs/msg/Route \
  "{waypoints: [{east: 40.0, north: 100.0}]}"
```

`launch/launch.py` starts it with the simulation and the controller.

- Subscribes to `/planning/target_route`, `/sense/boat_info` and `/sense/wind`.
- Publishes `/planning/desired_heading`, `/planning/current_route` and
  `/planning/route_completed`.

Parameters are in `resource/parameters.yaml`.

## Documentation

- [Package overview and API](https://cptk.github.io/sailboat-simulator/ros/api/route_planner/):
  how planning and maneuvers work, and how to use the planner without ROS
- [Node reference](https://cptk.github.io/sailboat-simulator/ros/route_planner_node/): topics and
  parameters

## Tests

```bash
cd src/route_planner && python3 -m pytest test
```
