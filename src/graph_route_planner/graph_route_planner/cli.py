"""Plan one route on a map from the command line: print the legs, save and show the plots.

A quick check that a map and the planner work together, without ROS or a simulation. For tuning
the planner interactively, use the viewer instead.

```sh
python -m graph_route_planner.cli                     # the landgraben map, wind from the north
python -m graph_route_planner.cli kornaten --wind 90  # a catalog name, a file in maps/, a path
ros2 run graph_route_planner graph_route_planner_cli landgraben --wind 45 --grid 8
```

A map has no start or goal, so the route runs between the two points of the largest body of
water that lie farthest apart (at least 1.5 margins from shore).

## Options

- `map`: a name from maps/catalog.yaml, a KML file in maps/, or a path; default landgraben.
- `--wind`: the bearing the wind blows from, degrees (0 = north, the default).
- `--margin`, `--grid`, `--merge`, `--min-leg`, `--max-leg`: the planner's settings, in metres;
  see PlannerConfig. The defaults are 5, 12, 3, 0 and the map's own span.
- `-v`: log the planner's internals (timings, graph size).

## Output

- On the terminal: the endpoints, a check that every leg is sailable, and a table of the
  waypoints with each leg's angle off the wind and its polar speed.
- `sail_path_wind.png` (the route on the map, next to the polar diagram) and `full_graph.png`
  (the whole search graph), written to the current directory and then shown in windows. With a
  non-interactive backend (`MPLBACKEND=Agg`) only the files are written.

If the map cannot be loaded, the settings leave no legal leg, the endpoints are not connected by
water, or no route is found, it prints why and exits with status 1, without plotting. A route with an unsailable leg (a planner bug) is still plotted, but
also exits with status 1.
"""

import argparse
import logging
import math
import sys

import matplotlib.pyplot as plt
from shapely.geometry.base import BaseGeometry

from graph_route_planner.geometry import polygons_of
from graph_route_planner.map_loader import load_map
from graph_route_planner.planner import NoWaterError, PlannerConfig, Position, Route, plan_route
from graph_route_planner.plotting import plot_environment, plot_graph, plot_polar
from graph_route_planner.sailing import SailingModel

log = logging.getLogger(__name__)

DEFAULT_CLI_MAP = "landgraben"
"""The map planned on when none is given: a catalog name in maps/catalog.yaml."""


def farthest_pair(navigable: BaseGeometry) -> tuple[Position, Position]:
    """Pick two far-apart navigable points, for demoing a map with no endpoints.

    A KML has no start or goal, so the CLI invents them. Uses the eroded
    area's own vertices, which are guaranteed to be on water.

    Args:
        navigable: The area to pick endpoints from.

    Returns:
        The two most distant vertices, as ``(east, north)`` tuples.

    Raises:
        NoWaterError: If the area is empty, e.g. a margin that erodes the whole
            map. Without this the caller gets a bare IndexError.
    """
    pts: list[Position] = [(c[0], c[1]) for p in polygons_of(navigable)
                           for c in p.exterior.coords[:-1]]
    if not pts:
        raise NoWaterError("no navigable water left to pick endpoints from — "
                           "reduce the margin")
    best, pair = -1.0, (pts[0], pts[0])
    for i, a in enumerate(pts):
        for b in pts[i + 1:]:
            d = math.dist(a, b)
            if d > best:
                best, pair = d, (a, b)
    return pair


def describe(route: Route, model: SailingModel) -> None:
    """Print the route's waypoints, with each leg's angle off the wind and its polar speed.

    Args:
        route: A found route.
        model: The sailing model it was planned with.
    """
    print(f"\nPath found: {len(route.waypoints)} waypoints, "
          f"total time = {route.duration:.2f} units\n")
    print("Waypoint  |  Position         |  Heading vs wind  |  Speed")
    print("-" * 60)
    for i, wp in enumerate(route.waypoints):
        if i == 0:
            print(f"  [{i}]      ({wp[0]:5.1f}, {wp[1]:5.1f})   —  start")
            continue
        alpha = math.degrees(model.angle_off_wind(route.waypoints[i - 1], wp))
        spd = model.polar_speed(math.radians(alpha))
        print(f"  [{i}]      ({wp[0]:5.1f}, {wp[1]:5.1f})   "
              f"{alpha:5.1f}° from wind   {spd:.1f} kn")


def main() -> int:
    """Entry point: ``python -m graph_route_planner.cli [map] [options]``; see the module.

    Returns:
        The exit status: 0 for a sailable route, 1 if there is none or a leg is unsailable.
    """
    ap = argparse.ArgumentParser(description="Graph-based sailing route planner")
    ap.add_argument("map", nargs="?", default=DEFAULT_CLI_MAP,
                    help="map to plan on: a catalog name, a file in maps/, or a path "
                         f"(default: {DEFAULT_CLI_MAP})")
    ap.add_argument("--wind", type=float, default=0.0,
                    help="bearing the wind blows FROM, degrees (0 = north)")
    ap.add_argument("--margin", type=float, default=5.0, help="shore clearance, metres")
    ap.add_argument("--grid", type=float, default=12.0, help="waypoint grid spacing, metres")
    ap.add_argument("--merge", type=float, default=3.0, help="node merge threshold, metres")
    ap.add_argument("--min-leg", type=float, default=0.0,
                    help="shortest leg to consider, metres (0 disables)")
    ap.add_argument("--max-leg", type=float, default=None,
                    help="longest leg to consider, metres (default: the map's span)")
    ap.add_argument("-v", "--verbose", action="store_true", help="log planner internals")
    args = ap.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(message)s")

    model = SailingModel.from_bearing(args.wind)

    try:
        config = PlannerConfig(margin=args.margin, grid_spacing=args.grid,
                               merge_threshold=args.merge,
                               min_leg_distance=args.min_leg,
                               max_leg_distance=args.max_leg)
        sail_map = load_map(args.map)
        water = sail_map.water
        print(f"Loaded '{sail_map.name}': {len(sail_map.features)} features, "
              f"{len(sail_map.components)} navigable body(ies)")
        # Nudge the endpoints inside the shore margin so they stay on water.
        start, goal = farthest_pair(sail_map.components[0].buffer(-args.margin * 1.5))

        print(f"Planning from {start} to {goal} …")
        route = plan_route(water, start, goal, model=model, config=config)
    except (NoWaterError, ValueError, OSError) as e:
        # No water between the endpoints, leg bounds that leave no legal leg, a missing map.
        print(f"✗  {e}")
        return 1

    if not route.found:
        print("No route found. Try reducing the margin.")
        return 1

    unsailable = [i for i in range(len(route.waypoints) - 1)
                  if not model.heading_is_sailable(route.waypoints[i], route.waypoints[i + 1])]
    if unsailable:
        print(f"⚠  WARNING: {len(unsailable)} unsailable leg(s) — check build_graph!")
    else:
        print("✓  All path edges verified sailable.")

    describe(route, model)

    fig, axes = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={"width_ratios": [3, 1]})
    plot_environment(axes[0], water, route.navigable, route.waypoints, start, goal, model)
    plot_polar(axes[1], model)
    plt.tight_layout()
    plt.savefig("sail_path_wind.png", dpi=150)
    print("\nSaved → sail_path_wind.png")

    fig, ax = plt.subplots(figsize=(8, 8))
    plot_graph(ax, route.graph)
    ax.set_title("Full Graph (for debugging)", fontsize=10)
    plt.savefig("full_graph.png", dpi=150)
    print("Saved → full_graph.png")
    plt.show()
    return 1 if unsailable else 0


if __name__ == "__main__":
    sys.exit(main())
