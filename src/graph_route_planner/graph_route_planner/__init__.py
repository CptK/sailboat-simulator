r"""Graph route planner: turns a mission's via points into a route the boat can actually sail.

A mission says which marks to round, in order. This package plans the water between them: around
land and islands, keeping a margin from shore, and tacking where a leg points into the wind. The
ROS node (graph_route_planner.node) is the only part that touches ROS; the planning itself is plain
Python, used without ROS by the command-line tool, the viewer and the tests. Coordinates are
``(east, north)`` in metres, wind bearings nautical degrees (0 = from north, clockwise); see
[Conventions][conventions-page].

    /planning/mission ──> graph_route_planner ──> /planning/target_route ──> route_follower

## How the planner works

1. **Map.** A KML or GeoJSON map is projected to metres and split into water and land by nesting
   (a lake on an island is water again). See map_loader.
2. **Water.** The planner takes the body of water the boat is in and shrinks it by the margin, so
   every leg inside it keeps that distance from shore and islands. See planner.
3. **Graph.** Candidate waypoints are the corners of that area (the shortest way round an island
   touches them) plus a grid over open water (tacking points for beating upwind). Two waypoints
   are joined by a leg if the straight line between them stays on the water. See graph.
4. **Costs.** Each leg costs its sailing time in the current wind, from the boat's polar diagram;
   a leg inside the no-go zone is left out, so going upwind means a zigzag of legs. Every leg also
   pays a small fixed charge, which avoids needless turns. See sailing.
5. **Search.** Dijkstra finds the cheapest path from start to goal.

Steps 1 to 3 do not depend on the wind, so CachedPlanner keeps the graph: after the first plan, a
wind shift or a new boat position costs milliseconds rather than seconds. A boat that has drifted
inside the margin is routed out of it first instead of being refused.

The node plans each pair of consecutive via points like this and publishes the joined route,
starting at the boat. It replans when the boat drifts off course, runs aground, gets too close to
shore, finds a clearly shorter way, or the wind shifts; see graph_route_planner.node.

## Running it in ROS

The full simulation stack with this planner:

```sh
python scripts/sim/run_simulation_graph.py --scenario landgraben
ros2 launch launch/launch_graph.py map:=kornaten     # or launch it directly
```

The node alone, fed by hand:

```sh
ros2 launch graph_route_planner graph_route_planner.launch.py
ros2 topic pub --once /sense/wind boat_msgs/msg/Wind "{angle: 0.0, speed: 4.0}"
ros2 topic pub --once /planning/mission boat_msgs/msg/Route \
  "{waypoints: [{east: -10.0, north: -10.0}, {east: 60.0, north: -10.0}]}"
```

It also needs the boat's position on /sense/boat_info before it plans. Its parameters, each
explained, are in `src/graph_route_planner/resource/parameters.yaml`; the ones to reach for first:

```yaml
graph_route_planner_node:
  ros__parameters:
    map_path: ""         # a name from maps/catalog.yaml, a file in maps/, or a path
    margin: 3.0          # metres kept from shore and islands
    grid_spacing: 6.0    # metres between tacking points: finer is better and much slower
```

On a large map, use a coarser grid (launch_graph.py has a grid_spacing argument) or the first
plan takes minutes.

## Using it without ROS

```python
from graph_route_planner.map_loader import load_map
from graph_route_planner.planner import CachedPlanner, PlannerConfig
from graph_route_planner.sailing import SailingModel

sail_map = load_map("landgraben")
planner = CachedPlanner(sail_map.water, PlannerConfig(margin=3.0, grid_spacing=6.0))
route = planner.plan((-60.0, -70.0), (40.0, 70.0), SailingModel.from_bearing(0.0))
if route.found:
    print(route.waypoints)
```

Use plan_route for a single plan, and plotting to draw the result. Two tools try it on a map
without writing code:

```sh
ros2 run graph_route_planner graph_route_planner_cli kornaten --wind 90   # plan once, plot
ros2 run graph_route_planner graph_route_planner_viewer landgraben        # click, tune, replan
```

(or ``python -m graph_route_planner.cli`` / ``.viewer`` from `src/graph_route_planner`).

## Maps

Maps live in the repository's maps/ directory (the sail_maps package), shared with the
simulation, and maps/catalog.yaml names them: the pond landgraben (and test, the same pond with
a lake on its island), openwater, the Croatian archipelagos kornaten and zirje_kaprije (from
OpenStreetMap, scaled 1:30), and the Unity game's archipelago and sprint.
`python scripts/scenarios/render_maps.py` draws them all. To add one, see map_loader. MAPS_DIR
below says where they are found.
"""

import os
from pathlib import Path


MAPS_DIR_ENV = "SAIL_MAPS_DIR"
"""Environment variable that, when set, overrides where maps are looked up."""

_CATALOG = "catalog.yaml"
"""The file every maps directory must contain."""


def _maps_dir_candidates() -> list[Path]:
    """Where the shared maps (the sail_maps package) may be, best first."""
    here = Path(__file__).resolve()
    candidates = []
    if os.environ.get(MAPS_DIR_ENV):
        candidates.append(Path(os.environ[MAPS_DIR_ENV]))
    # Source checkout or --symlink-install: <repo>/src/graph_route_planner/
    # graph_route_planner/__init__.py, maps at <repo>/maps.
    candidates.append(here.parents[3] / "maps")
    # The installed sail_maps package, if the workspace was sourced after it
    # was first built.
    try:
        from ament_index_python.packages import get_package_share_directory

        candidates.append(Path(get_package_share_directory("sail_maps")))
    except Exception:      # not on the ament path, or ament unavailable
        pass
    # Installed without sourcing: <ws>/install/graph_route_planner/lib/
    # pythonX.Y/site-packages/graph_route_planner/__init__.py. A shell sourced
    # before sail_maps existed does not know the package, but it sits right
    # next to this one (isolated layout) or in the same prefix (merged layout),
    # and the workspace itself holds the maps/ it was built from.
    for parent in here.parents:
        if parent.name == "install":
            candidates += [parent / "sail_maps" / "share" / "sail_maps",
                           parent / "share" / "sail_maps",
                           parent.parent / "maps"]
            break
    return candidates


def _maps_dir() -> Path:
    """Locate the shared maps: the repository's maps/ directory.

    Every map, and the catalog naming them (catalog.yaml), lives there so the
    simulation and the planners agree on what a map name means. It is the
    sail_maps ROS package; see _maps_dir_candidates for where it is looked
    for. Set SAIL_MAPS_DIR to use another directory.
    """
    candidates = _maps_dir_candidates()
    for path in candidates:
        if (path / _CATALOG).is_file():
            return path
    return candidates[0]


MAPS_DIR = _maps_dir()
"""Where every map and the map catalog live.

Looked up in this order, using the first that has a catalog.yaml: SAIL_MAPS_DIR, the repository's
maps/ (source checkout or --symlink-install), the installed sail_maps package, and the workspace
next to an install/ this package was installed into.
"""

DEFAULT_MAP = MAPS_DIR / "Test.kml"
"""The map the node and the viewer use when none is given; the command-line tool uses landgraben."""

__all__ = ["MAPS_DIR", "DEFAULT_MAP"]
