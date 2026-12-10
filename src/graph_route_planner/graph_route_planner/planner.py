"""Plan a sailed route between two points on a map.

There are two ways in, which give the same routes:

- `plan_route` builds everything from scratch for one plan. Right for scripts, tests and the
  command-line tool.
- `CachedPlanner` keeps the wind-independent visibility graph between plans. Right for anything
  that plans again and again on one map, such as the ROS node and the viewer: after the first
  plan, a new wind or a new start and goal cost a fraction of it.

Both take the map's water, a start and a goal as ``(east, north)`` in metres, a SailingModel
(the wind) and a PlannerConfig, and return a Route.

```python
from graph_route_planner.map_loader import load_map
from graph_route_planner.planner import CachedPlanner, PlannerConfig, plan_route
from graph_route_planner.sailing import SailingModel

water = load_map("test").water
config = PlannerConfig(margin=2.0, grid_spacing=6.0)   # a pond: small margin, fine grid
start, goal = (-32.0, -40.0), (20.0, 38.0)

route = plan_route(water, start, goal, SailingModel.from_bearing(30), config)
if route.found:
    print(len(route.waypoints), "waypoints,", round(route.duration, 1), "time units")

planner = CachedPlanner(water, config)
route = planner.plan(start, goal, SailingModel.from_bearing(30))  # builds the graph
route = planner.plan(start, goal, SailingModel.from_bearing(60))  # only re-costs it
```

## How a plan runs

1. **Pick the water** (`select_water`): the body of water containing the start, shrunk by the
   margin. A goal elsewhere, on land, or too close to shore raises NoWaterError.
2. **Build the graph** of legs the boat can sail; see the graph module.
3. **Search** with Dijkstra. A leg costs its sailing time plus `PlannerConfig.segment_cost`.
4. **Report** the route with its true sailing time (`true_duration`), without the shaping costs
   the search added.

## Starting near the shore

A start inside the margin is not an error: a boat can drift there. It is connected through the
real water instead, time spent in the strip costs extra (`PlannerConfig.shore_penalty`), and
with a known heading the first leg is one the boat can take without tacking
(`PlannerConfig.escape_max_turn`). A start on land can be moved onto the water first with
`snap_to_water`, and a mark too close to shore moved clear with `snap_to_navigable`.

## Units

Positions and distances are in metres. Durations and costs are in the sailing model's time
units (metres per polar speed unit), not seconds; only comparisons between them mean anything.
See the sailing module.
"""

import logging
import math
import time
from dataclasses import dataclass

from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points
from shapely.prepared import prep

from graph_route_planner.geometry import bbox_diagonal, component_containing, polygons_of
from graph_route_planner.graph import (  # noqa: F401  (Graph, Position: re-exported)
    Graph,
    Position,
    build_graph,
    cost_pairs,
    dijkstra,
    escape_edges,
    extract_grid_nodes,
    extract_nodes,
    merge_nearby_nodes,
    navigable_area,
    prune_graph,
    visible_from,
    visible_pairs,
)
from graph_route_planner.sailing import SailingModel

log = logging.getLogger(__name__)


def true_duration(path: list[Position] | None, model: SailingModel) -> float:
    """The boat's own sailing time along `path`, with no shaping cost in it.

    Dijkstra's total includes `segment_cost`, which is a search bias rather than
    anything the boat experiences. Callers compare durations against each other
    and against the clock, so the reported figure has to be the real one.

    Args:
        path: The waypoints, or None/empty if no route was found.
        model: The boat's sailing model.

    Returns:
        Total time in the model's units; infinite if there is no route.
    """
    if not path:
        return math.inf
    return sum(model.sailing_time(u, v) for u, v in zip(path, path[1:]))


class NoWaterError(Exception):
    """Raised when start and goal cannot be connected by water at all.

    This is a statement about the map, not a planner failure: the points may
    be on land, on different bodies of water, or the goal may be too close to
    shore for the configured margin. A start that close is not an error — the
    route leads out of the strip first.
    """


@dataclass(frozen=True)
class PlannerConfig:
    """Tuning for a planning run.

    The defaults suit a lake of a few hundred metres; on a pond use a smaller margin and grid,
    on a large map a coarser grid and a max_leg_distance (as the viewer does by default).

    Raises:
        ValueError: If the leg bounds are negative or leave no legal range, or
            if segment_cost or shore_penalty is negative, or escape_max_turn
            is outside [0, 180].
    """

    margin: float = 5.0
    """Clearance kept from shore and islands, in metres."""

    grid_spacing: float = 15.0
    """Spacing of the open-water waypoint grid, in metres.

    Finer finds better tacks, but the graph grows with the square of the node count.
    """

    merge_threshold: float = 3.0
    """Nodes closer than this (metres) are merged into one; 0 disables."""

    enable_pruning: bool = True
    """Drop edges that lead away from the goal before searching (a heuristic; see graph)."""

    max_leg_distance: float | None = None
    """Longest leg considered, in metres, or None to derive it from the map.

    The derived limit is the navigable area's bounding-box diagonal, the smallest limit that
    never truncates a legal leg.

    Skipping long pairs is an optimisation: it avoids O(n^2) visibility checks. But a fixed
    limit is a scale assumption, and setting it below the map's longest crossing silently
    changes the answer: a leg the boat could sail in one go is never offered, so the route
    detours through a waypoint it does not need. Prefer None unless you are deliberately
    trading accuracy for speed on a large map.
    """

    min_leg_distance: float = 0.0
    """Shortest leg considered, in metres; 0 disables.

    Suppresses fiddly hops the boat cannot usefully sail. Raising it can disconnect the graph
    and leave no route at all, including between a start and goal closer together than this.
    """

    segment_cost: float = 1.0
    """A fixed charge added to every leg, in the sailing model's time units.

    Time alone prices an 8 m repositioning hop at 8 m of sailing and nothing else, so the
    search takes one to gain a fraction of a percent, producing routes that reach a mark via a
    stub and a sharp turn. Every leg boundary is a turn, and a turn is where the boat stops
    making progress while it settles, which time-only costing has no way to express. This
    charge is that missing term.

    It is a shaping cost, not a physical one: it steers the search but never appears in
    `Route.duration`. It cannot make an unsailable heading sailable, so a beat still tacks
    however high it is set. Set it to 0 to recover pure time-optimal routing.
    """

    shore_penalty: float = 20.0
    """Extra weight on time spent inside the margin, for a start that has drifted there.

    Such a start is attached through the real water rather than the eroded area, so the route
    can begin with a leg out of the strip. Each time unit of that leg spent in the strip costs
    ``1 + shore_penalty`` time units. At a large value the search first gets the boat off the
    shore as quickly as it can (on a sailable heading) and only then optimises the rest,
    rather than running along the shore inside the margin because it happens to point at the
    goal. 0 makes the strip legal but free. Like segment_cost it shapes the search only and
    never appears in `Route.duration`.
    """

    escape_max_turn: float = 45.0
    """Largest turn onto the first leg, in degrees, for a start inside the margin.

    Applies only when the boat's heading is known, and that leg must also stay on the boat's
    current tack. A boat near the shore may have no speed, and then it can neither tack (no
    momentum to carry the bow through the wind) nor bear away far (the bow swings into a lee
    shore). If no such leg leads anywhere, any sailable leg is allowed.
    """

    def __post_init__(self) -> None:
        if self.min_leg_distance < 0.0:
            raise ValueError(f"min_leg_distance must be >= 0, got {self.min_leg_distance}")
        if self.segment_cost < 0.0:
            raise ValueError(f"segment_cost must be >= 0, got {self.segment_cost}")
        if self.shore_penalty < 0.0:
            raise ValueError(f"shore_penalty must be >= 0, got {self.shore_penalty}")
        if not 0.0 <= self.escape_max_turn <= 180.0:
            raise ValueError(f"escape_max_turn must be in [0, 180], got {self.escape_max_turn}")
        # A derived maximum can only be checked once the map is known; see
        # resolve_max_leg.
        if (self.max_leg_distance is not None
                and self.min_leg_distance >= self.max_leg_distance):
            raise ValueError(
                f"min_leg_distance ({self.min_leg_distance}) must be below "
                f"max_leg_distance ({self.max_leg_distance}), or no leg is legal"
            )


def resolve_max_leg(config: PlannerConfig, navigable: BaseGeometry) -> float:
    """Settle the longest-leg limit for one planning run.

    An explicit ``max_leg_distance`` always wins. Otherwise it is derived from
    the navigable area, so the limit scales with the map instead of assuming
    one.

    Args:
        config: The run's tuning.
        navigable: The area being planned over.

    Returns:
        The limit in metres.

    Raises:
        ValueError: If the derived limit leaves no legal leg range.
    """
    if config.max_leg_distance is not None:
        return config.max_leg_distance

    derived = bbox_diagonal(navigable)
    if config.min_leg_distance >= derived:
        raise ValueError(
            f"min_leg_distance ({config.min_leg_distance}) exceeds the map's own "
            f"span ({derived:.1f} m), so no leg is legal"
        )
    return derived


@dataclass(frozen=True)
class Route:
    """The outcome of a planning run.

    "No route" is an empty path, not None. A failed search still carries the
    ``navigable`` area and the ``graph`` it searched — the viewer draws both
    either way — so returning None instead would throw that away. Keeping every
    field concrete also spares callers from narrowing an Optional just to take
    a length.
    """

    waypoints: list[Position]
    """The sailed path, start and goal included; empty if no route exists."""
    duration: float
    """Total sailing time in the model's units; infinite if no route exists."""
    navigable: BaseGeometry
    """The eroded water the search actually ran on."""
    graph: Graph
    """The graph that was searched, start and goal attached."""

    @property
    def found(self) -> bool:
        """Whether a route was found."""
        return bool(self.waypoints)


def safe_part_index(parts: list[Polygon], point: Position) -> int | None:
    """Which piece of eroded water a point belongs to.

    A point inside a piece belongs to it. A point in the shore strip belongs to
    the nearest piece — the safe water it would escape into. Picking the
    nearest, rather than whichever piece the goal is in, keeps the margin's
    meaning in a channel it has closed: a boat in the strip beside one piece
    cannot slip through the closed channel to reach another.

    Args:
        parts: The eroded water, as polygons.
        point: An ``(east, north)`` position in metres.

    Returns:
        An index into `parts`, or None if there are none.
    """
    if not parts:
        return None
    p = Point(point)
    for i, part in enumerate(parts):
        if part.covers(p):
            return i
    return min(range(len(parts)), key=lambda i: parts[i].distance(p))


def select_water(water: BaseGeometry, start: Position, goal: Position,
                 margin: float) -> tuple[Polygon, Polygon]:
    """Reduce a whole map to the water body and eroded area the boat can use.

    Two steps, either of which can legitimately fail:

    1. Pick the water body containing ``start``. Anything else on the map —
       another lake, or a lake on an island — is unreachable without a
       portage, so the goal must lie in the same body.
    2. Erode that body by ``margin``. Eroding can split it, when a channel
       narrower than twice the margin closes, or push the goal into the
       excluded strip near the shore, so the goal is re-checked afterwards.

    The start may lie inside the strip: a boat can drift there, and the planner
    then routes it out (see `PlannerConfig.shore_penalty`). It must still belong
    to the same eroded piece as the goal — the nearest one, if it is in the
    strip — or the margin has closed the way between them.

    Args:
        water: The map's navigable geometry.
        start: Start position, ``(east, north)`` in metres.
        goal: Goal position, ``(east, north)`` in metres.
        margin: Shore clearance in metres.

    Returns:
        ``(body, navigable)``: the un-eroded water body, and the single eroded
        polygon containing the goal.

    Raises:
        NoWaterError: If no such pair exists.
    """
    body = component_containing(water, start)
    if body is None:
        raise NoWaterError(f"start {start} is not on water")
    if not body.covers(Point(goal)):
        other = component_containing(water, goal)
        raise NoWaterError(
            f"goal {goal} is on a different body of water than start {start}"
            if other is not None else f"goal {goal} is not on water"
        )

    parts = polygons_of(navigable_area(body, margin))
    if not parts:
        raise NoWaterError(f"margin {margin} leaves no navigable water at all")

    target = Point(goal)
    goal_index = next((i for i, part in enumerate(parts) if part.covers(target)), None)
    if goal_index is None:
        raise NoWaterError(f"goal {goal} is within {margin} of shore — reduce the margin")
    if safe_part_index(parts, start) != goal_index:
        raise NoWaterError(
            f"goal {goal} is unreachable with margin {margin} "
            f"(shore clearance closes the route) — reduce the margin"
        )
    return body, parts[goal_index]


def select_navigable(water: BaseGeometry, start: Position, goal: Position,
                     margin: float) -> Polygon:
    """The eroded polygon to plan over; see `select_water`.

    Returns:
        The single eroded polygon containing the goal, and the start unless it
        lies in the shore strip next to it.

    Raises:
        NoWaterError: If start and goal cannot be connected by water.
    """
    return select_water(water, start, goal, margin)[1]


SNAP_INSET = 0.05
"""How far inside the eroded area a snapped point is placed, in metres.

A point exactly on the boundary is only inside up to floating-point error, so it is nudged
clear of it.
"""


def snap_to_navigable(water: BaseGeometry, point: Position, margin: float) -> Position:
    """Move a point that lies within the margin of shore just inside it.

    Used for mission via points: a mark placed closer to shore than the margin
    can never be reached by a route that keeps the margin, so it is moved to the
    nearest point that can. Points already clear of the shore are returned
    unchanged.

    Args:
        water: The map's navigable geometry.
        point: An ``(east, north)`` position in metres.
        margin: Shore clearance in metres.

    Returns:
        The point itself, or the nearest position inside the eroded water of
        its own body, `SNAP_INSET` clear of the boundary.

    Raises:
        NoWaterError: If the point is not on water, or its body has no water
            left once eroded.
    """
    body = component_containing(water, point)
    if body is None:
        raise NoWaterError(f"{point} is not on water")
    parts = polygons_of(navigable_area(body, margin))
    if not parts:
        raise NoWaterError(f"margin {margin} leaves no navigable water around {point}")

    return _move_inside(parts[safe_part_index(parts, point)], point,
                        f"the {margin} m shore margin")


def snap_to_water(water: BaseGeometry, point: Position) -> Position:
    """Move a point that lies on land onto the nearest water.

    A grounded boat's reference point can end up just over the shoreline, and
    the planner cannot start a route on land. Moving the start the few
    centimetres back onto the water lets it plan the boat out — the route then
    begins inside the shore margin, which the planner handles.

    Args:
        water: The map's navigable geometry.
        point: An ``(east, north)`` position in metres.

    Returns:
        The point itself if it is on water, else the nearest position on water,
        `SNAP_INSET` clear of the shoreline.

    Raises:
        NoWaterError: If the map has no water at all.
    """
    parts = polygons_of(water)
    if not parts:
        raise NoWaterError("the map has no water")
    return _move_inside(parts[safe_part_index(parts, point)], point, "land")


def _move_inside(area: Polygon, point: Position, what: str) -> Position:
    """The point, or the nearest position `SNAP_INSET` inside `area`.

    Args:
        area: A polygon.
        point: An ``(east, north)`` position in metres.
        what: What the point is being moved clear of, for the error message.

    Raises:
        NoWaterError: If no such position can be found.
    """
    p = Point(point)
    if area.covers(p):
        return point

    edge = nearest_points(area, p)[0]
    dx, dy = edge.x - p.x, edge.y - p.y
    gap = math.hypot(dx, dy)
    # The step from the point to its nearest boundary point is normal to the
    # boundary and points inwards, so continuing along it moves clear of it.
    candidates = ([(edge.x + dx / gap * SNAP_INSET, edge.y + dy / gap * SNAP_INSET)]
                  if gap > 0 else [])
    candidates.append((edge.x, edge.y))
    for candidate in candidates:
        if area.covers(Point(candidate)):
            return candidate
    raise NoWaterError(f"could not move {point} clear of {what}")


def search_from_strip(graph: Graph, start: Position, goal: Position,
                      candidates: list[Position], body: Polygon, navigable: BaseGeometry,
                      model: SailingModel, max_leg: float, config: PlannerConfig,
                      heading: float | None) -> tuple[list[Position] | None, float | None]:
    """Attach a start inside the margin to `graph`, then search.

    With a known heading, the first leg is limited to what the boat can do
    without a maneuver; only if that leads nowhere is every sailable leg
    offered. A route needing a tack is better than no route — a boat that does
    have way on can still make it.

    Args:
        graph: The searched graph, without the start's edges; modified.
        start: The start, inside the margin.
        goal: The goal.
        candidates: Nodes the start may connect to.
        body: The un-eroded water body.
        navigable: The eroded area.
        model: The boat's sailing model.
        max_leg: The longest leg, in metres.
        config: The run's tuning.
        heading: The boat's heading, compass degrees, or None.

    Returns:
        Dijkstra's ``(path, cost)``; ``(None, None)`` if there is no route.
    """
    def attempt(limit_heading: float | None) -> tuple[list[Position] | None, float | None]:
        graph[start] = escape_edges(
            start, candidates, body, navigable, model, max_leg,
            config.min_leg_distance, config.segment_cost, config.shore_penalty,
            limit_heading, config.escape_max_turn,
        )
        return dijkstra(graph, start, goal)

    if heading is not None:
        path, cost = attempt(heading)
        if path:
            return path, cost
        log.info("no way out of the margin within %.0f° of heading %.0f° on this tack; "
                 "allowing any sailable leg", config.escape_max_turn, heading)
    return attempt(None)


class CachedPlanner:
    """`plan_route` with the wind-independent geometry kept between calls.

    Planning the same water twice rebuilds the same visibility graph twice, and
    that graph is ~96% of the work. It depends on the map, the margin, the grid
    spacing and the leg bounds — not on the wind, and not on where the boat is.
    So it is built once and then:

      * a wind change re-costs the cached pairs, which is arithmetic, not
        geometry. The last few winds are memoised, so a steady wind costs
        nothing at all after the first plan.
      * a new start or goal is attached with one O(n) visibility pass each,
        against the O(n^2) pass that built the cache.

    The cache is rebuilt only when it cannot serve the query: a different body
    of water, a goal the eroded area does not cover, or a start that belongs to
    another piece of it. A start that has drifted into the shore strip beside
    the cached piece is served from the cache — that is exactly when the boat
    needs a route most. Configuration is fixed for the planner's lifetime, so in
    practice that means once.

    Args:
        water: Navigable geometry, e.g. ``SailMap.water``.
        config: Tuning. Defaults to ``PlannerConfig()``.
    """

    MEMO_SIZE = 4
    """How many winds to keep costed graphs for.

    Small on purpose: the graph is large, and a wind that drifts back and forth only needs the
    last few.
    """

    def __init__(self, water: BaseGeometry, config: PlannerConfig | None = None) -> None:
        self.water: BaseGeometry = water
        """The map's navigable geometry."""
        self.config: PlannerConfig = config or PlannerConfig()
        """The tuning, fixed for the planner's lifetime; make a new planner to change it."""
        # The cache, empty until the first plan; see _rebuild.
        self._body: Polygon | None = None
        self._parts: list[Polygon] = []
        self._part_index: int | None = None
        self._navigable: Polygon | None = None
        self._inside = None              # prepared self._navigable, for fast covers()
        self._nodes: list[Position] = []
        self._pairs: list[tuple[int, int]] = []
        self._max_leg = 0.0
        self._costed: dict[tuple, Graph] = {}
        self.builds: int = 0
        """How many times the visibility graph was built; for tests and logging."""

    def _usable(self, start: Position, goal: Position) -> bool:
        """Whether the cached area can serve this query."""
        if self._navigable is None:
            return False
        if not self._inside.covers(Point(goal)):
            return False
        if self._inside.covers(Point(start)):
            return True
        # In the shore strip: still ours if it is our body and the nearest safe
        # water is the cached piece.
        return (self._body.covers(Point(start))
                and safe_part_index(self._parts, start) == self._part_index)

    def _rebuild(self, start: Position, goal: Position) -> None:
        """Build the wind-independent half for the water containing `start`."""
        cfg = self.config
        self._body, self._navigable = select_water(self.water, start, goal, cfg.margin)
        self._parts = polygons_of(navigable_area(self._body, cfg.margin))
        self._part_index = safe_part_index(self._parts, goal)
        self._inside = prep(self._navigable)
        self._max_leg = resolve_max_leg(cfg, self._navigable)

        nodes = extract_grid_nodes(self._navigable, cfg.grid_spacing)
        if cfg.merge_threshold > 0:
            # No start or goal in this set, so nothing is protected from merging.
            nodes = merge_nearby_nodes(nodes, self._navigable, cfg.merge_threshold,
                                       protected=0)
        self._nodes = nodes
        self._pairs = visible_pairs(nodes, self._navigable, self._max_leg,
                                    cfg.min_leg_distance)
        self._costed = {}
        self.builds += 1
        log.info("visibility graph built: %d nodes, %d pairs (build #%d)",
                 len(self._nodes), len(self._pairs), self.builds)

    def _base_graph(self, model: SailingModel) -> Graph:
        """The cached graph costed for `model`, memoised per wind."""
        key = (model.wind_from, model.no_go_deg, self.config.segment_cost)
        graph = self._costed.get(key)
        if graph is None:
            graph = cost_pairs(self._nodes, self._pairs, model, self.config.segment_cost)
            if len(self._costed) >= self.MEMO_SIZE:
                self._costed.pop(next(iter(self._costed)))
            self._costed[key] = graph
        return graph

    def _attach(self, graph: Graph, point: Position, model: SailingModel) -> None:
        """Add one query point and its edges to `graph`, in place."""
        charge = self.config.segment_cost
        graph.setdefault(point, {})
        for i in visible_from(point, self._nodes, self._navigable, self._max_leg,
                              self.config.min_leg_distance):
            node = self._nodes[i]
            # The same charge as the cached edges. Penalising only those would
            # leave the route a free stub at either end, which is the failure
            # this whole term exists to remove.
            if model.heading_is_sailable(point, node):
                graph[point][node] = model.sailing_time(point, node) + charge
            if model.heading_is_sailable(node, point):
                graph.setdefault(node, {})[point] = model.sailing_time(node, point) + charge

    def plan(self, start: Position, goal: Position,
             model: SailingModel | None = None,
             heading: float | None = None) -> Route:
        """Plan a route, reusing the cached geometry wherever possible.

        Args:
            start: Start position, ``(east, north)`` in metres.
            goal: Goal position, ``(east, north)`` in metres.
            model: The boat's sailing model. Defaults to a northerly wind.
            heading: The boat's heading at `start`, compass degrees. Used only
                when the start is inside the margin; see
                `PlannerConfig.escape_max_turn`.

        Returns:
            A Route; check ``.found`` before using ``.waypoints``.

        Raises:
            NoWaterError: If start and goal cannot be connected by water.
            ValueError: If the leg bounds leave no legal range for this map.
        """
        model = model or SailingModel()
        if not self._usable(start, goal):
            self._rebuild(start, goal)

        t0 = time.perf_counter()
        base = self._base_graph(model)
        t_cost = time.perf_counter() - t0

        # Copy before splicing: the cached graph is shared with the next plan,
        # and attaching endpoints writes into its neighbours' adjacency.
        t0 = time.perf_counter()
        graph = {node: dict(edges) for node, edges in base.items()}
        in_strip = not self._inside.covers(Point(start))
        self._attach(graph, goal, model)
        if not in_strip:
            self._attach(graph, start, model)

            # The direct leg. Neither endpoint is in the cached node set, so this
            # pair is in neither attachment pass — and it is very often the answer.
            leg = math.dist(start, goal)
            if (self.config.min_leg_distance <= leg <= self._max_leg
                    and self._inside.covers(LineString([start, goal]))):
                if model.heading_is_sailable(start, goal):
                    graph[start][goal] = model.sailing_time(start, goal) + self.config.segment_cost
                if model.heading_is_sailable(goal, start):
                    graph[goal][start] = model.sailing_time(goal, start) + self.config.segment_cost
        t_attach = time.perf_counter() - t0

        t0 = time.perf_counter()
        if self.config.enable_pruning:
            graph = prune_graph(graph, start, goal)
        if in_strip:
            log.info("start %s is within the %.1f m shore margin; routing out of it first",
                     start, self.config.margin)
            # After pruning, so no escape is dropped for heading away from the
            # goal: getting off the shore comes first.
            found_path, cost = search_from_strip(
                graph, start, goal, self._nodes + [goal], self._body, self._navigable,
                model, self._max_leg, self.config, heading,
            )
        else:
            found_path, cost = dijkstra(graph, start, goal)
        t_search = time.perf_counter() - t0

        log.debug("cost %.3fs | attach %.3fs | prune+search %.3fs | total %.3fs",
                  t_cost, t_attach, t_search, t_cost + t_attach + t_search)
        return Route(waypoints=found_path or [],
                     duration=true_duration(found_path, model),
                     navigable=self._navigable, graph=graph)


def plan_route(water: BaseGeometry, start: Position, goal: Position,
               model: SailingModel | None = None,
               config: PlannerConfig | None = None,
               heading: float | None = None) -> Route:
    """Plan a sailing route between two points on a map.

    Args:
        water: Navigable geometry, e.g. ``SailMap.water``.
        start: Start position, ``(east, north)`` in metres.
        goal: Goal position, ``(east, north)`` in metres.
        model: The boat's sailing model. Defaults to a northerly wind.
        config: Tuning. Defaults to ``PlannerConfig()``, whose leg limit is
            derived from the map.
        heading: The boat's heading at `start`; see `CachedPlanner.plan`.

    Returns:
        A Route; check ``.found`` before using ``.waypoints``.

    Raises:
        NoWaterError: If start and goal cannot be connected by water.
        ValueError: If the leg bounds leave no legal range for this map.
    """
    model = model or SailingModel()
    config = config or PlannerConfig()

    body, navigable = select_water(water, start, goal, config.margin)
    max_leg = resolve_max_leg(config, navigable)
    nodes = extract_nodes(start, goal, navigable, config.grid_spacing)
    in_strip = not navigable.covers(Point(start))

    t0 = time.perf_counter()
    if config.merge_threshold > 0:
        nodes = merge_nearby_nodes(nodes, navigable, config.merge_threshold)
    t_merge = time.perf_counter() - t0

    t0 = time.perf_counter()
    graph = build_graph(nodes, navigable, model, max_leg, config.min_leg_distance,
                        config.segment_cost)
    t_build = time.perf_counter() - t0

    t0 = time.perf_counter()
    if config.enable_pruning:
        graph = prune_graph(graph, start, goal)
    t_prune = time.perf_counter() - t0

    t0 = time.perf_counter()
    if in_strip:
        # The start is in the node set but sees nothing through the eroded
        # area; give it its way out, after pruning — see CachedPlanner.plan.
        found_path, _ = search_from_strip(
            graph, start, goal, [n for n in graph if n != start], body, navigable,
            model, max_leg, config, heading,
        )
    else:
        found_path, _ = dijkstra(graph, start, goal)
    t_search = time.perf_counter() - t0
    waypoints = found_path or []
    duration = true_duration(found_path, model)

    log.debug("merge %.3fs | build %.3fs | prune %.3fs | search %.3fs | total %.3fs",
              t_merge, t_build, t_prune, t_search,
              t_merge + t_build + t_prune + t_search)
    log.info("%d nodes, %d edges -> %s",
             len(graph), sum(len(v) for v in graph.values()) // 2,
             f"{len(waypoints)} waypoints" if waypoints else "no route")

    return Route(waypoints=waypoints, duration=duration, navigable=navigable, graph=graph)
