"""Plans a route through waypoints on open water, tacking where it must, and steers along it.

## How it works

The mission's waypoints arrive on /planning/target_route. Each leg between them that the boat
can sail directly is kept straight; a leg too close to the wind becomes a zigzag of soft
waypoints, tacks at min_tack_angle either side of the wind. Every step the planner publishes
the heading to steer: the bearing to the next waypoint, or, when that is more than 70 degrees
from the boat's heading, the next heading of a tack or jibe that turns the boat in steps. It
replans when a waypoint is reached, when the wind shifts so that the leg ahead is no longer
sailable, and when the boat drifts off it. The controller steers the heading.

The planner knows nothing of land. On maps, graph_route_planner plans around it and
route_follower steers; route_follower started as a copy of this package.

## Running it in ROS

    ros2 launch route_planner route_planner.launch.py
    ros2 topic pub --once /planning/target_route boat_msgs/msg/Route \\
      "{waypoints: [{east: 40.0, north: 100.0}]}"

launch/launch.py starts it with the simulation and the controller, and scripts/sim/run_simulation.py
sends the scene and the route. Its topics and parameters are in route_planner.node.

## Without ROS

route_planner.planner.Mission does the planning and steering:

```python
from route_planner.planner import Mission
from route_planner.waypoint import WayPoint

mission = Mission([WayPoint(40.0, 100.0)], dist_threshold=5.0, min_tack_angle=50.0)
route = mission.plan(WayPoint(0.0, 0.0), wind_direction=0.0)    # five tacks, then the target
heading = mission.step(WayPoint(0.0, 0.0), heading=45.0, wind_direction=0.0, wind_speed=4.0)
```

Call step() with the boat's position, heading and the wind at a steady rate; it returns the
heading to steer and sets mission.completed at the last waypoint.

Headings are compass degrees, positions metres east and north (see [Conventions][conventions-page]).
"""
