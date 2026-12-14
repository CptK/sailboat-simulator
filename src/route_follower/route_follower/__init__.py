"""Route follower: sails a route someone else planned, tacking and jibing where it must.

The planner (graph_route_planner) decides where to go; this package decides how to steer there.
Its node turns the route into a desired heading every step_interval seconds, for the controller
to hold. It never changes the route, apart from cutting tacking corners the boat no longer needs,
and between two plans it keeps the boat off land. Headings are compass degrees (0 = north,
clockwise), positions metres east and north; see [Conventions][conventions-page].

    /planning/target_route ──> route_follower ──> /planning/desired_heading ──> controller_node

## How it steers

- **Straight legs**: steer the bearing to the next waypoint.
- **Turns across the wind** (more than maneuver_threshold degrees): a tack or a jibe
  (maneuver_action). A tack commands the target heading directly and relies on the boat's
  momentum, so it is started only above min_tack_speed; a jibe steers dead downwind first so it
  turns away from the wind. A tack that stalls becomes a jibe.
- **Room to turn**: before a maneuver, the boat's path through it is predicted (a model fitted to
  simulated maneuvers) and checked against the land; without room, the other maneuver is tried or
  the boat holds its course. Planned tacking corners lie close to shore, so the boat may turn
  before one.
- **Land ahead**: every step, a few seconds of the path ahead are checked; if they run onto land,
  the nearest clear sailable heading is steered instead (clearance).

Land checks need the map (map_path); without one the boat steers as if on open water.

## Running it in ROS

It runs in the full stack with the graph planner:

```sh
python scripts/sim/run_simulation_graph.py --scenario landgraben
```

On its own, fed a route by hand:

```sh
ros2 launch route_follower route_follower.launch.py map_path:=landgraben
ros2 topic pub --once /planning/target_route boat_msgs/msg/Route \\
  "{waypoints: [{east: -10.0, north: -10.0}, {east: 60.0, north: -10.0}]}"
```

It also needs /sense/boat_info and /sense/wind. Its parameters, each explained, are in
`src/route_follower/resource/parameters.yaml`; the ones to reach for first:

```yaml
route_follower_node:
  ros__parameters:
    dist_threshold: 5          # metres: a waypoint this close counts as reached
    maneuver_threshold: 70     # degrees: a bigger turn is a tack or jibe
    hull_clearance: 1.5        # metres the boat keeps from land
    min_tack_speed: 0.8        # m/s: slower, and it bears away to build speed first
```

A simulator profile overrides them (launch_graph.py sim:=unity passes
src/protocol_bridge/resource/unity_profile.yaml).

## Without ROS

The maneuvers and the land checks are plain Python; the vision_pilot harness uses the maneuvers
too:

```python
from graph_route_planner.map_loader import load_map
from route_follower.clearance import Clearance, choose_heading

clearance = Clearance(load_map("landgraben").water, clearance=1.5)
choice = choose_heading(clearance, 0.0, -60.0, desired=180.0, wind_direction=0.0,
                        no_go_angle=45.0, lookahead=30.0, current_heading=180.0)
print(choice.heading, choice.reason)   # 200.0 land 26.2 m ahead on 180°: correcting to 200°
```

utils and waypoint are trimmed copies of route_planner's, so the package does not depend on it.
The maneuvers started as copies too, but no longer ramp the heading towards the target: that was too
gentle to carry the bow through the wind.
"""
