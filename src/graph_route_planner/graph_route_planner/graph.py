"""Building and searching the visibility graph over navigable water.

The planner turns "sail from here to there" into a shortest-path search. The graph's nodes are
candidate waypoints on the water, and an edge u → v is a straight leg the boat can sail: it stays
clear of land and is not inside the no-go zone. Its cost is the time the leg takes in the current
wind. The fastest route is the cheapest path. Building the graph goes in five steps, which is
also the order of this file:

1. **Navigable area** (`navigable_area`): the water shrunk by a safety margin, so any leg inside it
   keeps the boat that far from land.
2. **Nodes** (`extract_nodes`, `extract_grid_nodes`, `merge_nearby_nodes`): every corner of the
   navigable area, since the shortest way round an island touches its corners, plus a grid over
   open water, since a boat beating upwind needs tacking points away from land. Nodes closer
   together than a threshold are merged.
3. **Visibility** (`visible_pairs`, `visible_from`): which pairs of nodes a straight leg connects
   without touching land. This is the expensive part, O(n²), and it does not depend on the wind,
   so the planner caches it per map.
4. **Costs** (`cost_pairs`, `build_graph`): each visible pair becomes up to two directed edges,
   costed with the sailing model for the current wind. A leg can be sailable one way and inside
   the no-go zone the other. `escape_edges` adds the special edges out of the shore margin for a
   boat that has drifted into it.
5. **Search** (`prune_graph`, `dijkstra`): optionally drop edges that lead away from the goal,
   then find the cheapest path.

All positions are (east, north) metres in the map's local frame; costs are sailing times in the
sailing model's units (metres per polar speed unit, only ratios matter), plus a fixed charge per
leg if `segment_cost` is set.
"""

import heapq
import logging
import math

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.prepared import prep

from graph_route_planner.geometry import polygons_of
from graph_route_planner.sailing import SailingModel

log = logging.getLogger(__name__)

Position = tuple[float, float]
"""A point in the map's local frame: (east, north) in metres. Nodes are positions."""

Graph = dict[Position, dict[Position, float]]
"""Directed adjacency: node -> {neighbour: cost of the leg}, cost in the sailing model's time units
(plus the per-leg charge, if any)."""

Water = Polygon | MultiPolygon
"""An area of water: one body, or several disjoint ones."""


# ── 1. Navigable area ──────────────────────────────────────────────────────────


def navigable_area(water: Water, margin: float) -> BaseGeometry:
    """
    Shrink the water by `margin` to keep the boat off everything solid.

    A negative buffer erodes each water body away from its shoreline *and*
    away from every island hole in one operation, which is why obstacles no
    longer need inflating separately. Eroding can split a body in two (a
    narrow channel closes up) or erase it entirely (a pond narrower than the
    margin) — both are correct answers, not errors.

    Corners are mitred, not rounded. A rounded offset replaces every corner
    of the coastline with an arc of ~8 vertices, and every vertex becomes a
    graph node — on a real coastline that is 5x the map's own vertices and
    a visibility graph too large to build. A mitred corner adds no vertices
    and lies further from land than the arc would, never closer, so the
    clearance is still at least `margin`. Corners sharper than the mitre
    limit are bevelled at twice the margin, which keeps the same guarantee
    without long spikes into narrow inlets.

    Returns:
        The eroded water: a Polygon, a MultiPolygon if it split, or empty if nothing is left.
    """
    return water.buffer(-margin, join_style="mitre", mitre_limit=2.0)


# ── 2. Nodes ───────────────────────────────────────────────────────────────────

def extract_nodes(start: Position, goal: Position, navigable: BaseGeometry,
                  grid_spacing: float = 15.0) -> list[Position]:
    """The graph's nodes for one route: start and goal first, then the map's own nodes.

    The map's own nodes are every vertex of the navigable area (shoreline and island corners) and
    a regular grid of open-water points (tacking waypoints). Grid points outside the navigable
    area are dropped. The grid is sized to the area itself, so it adapts to whatever map was
    loaded. Start and goal come first because `merge_nearby_nodes` protects the first two.

    Args:
        start: Where the route starts.
        goal: Where it ends.
        navigable: The area to cover.
        grid_spacing: Spacing of the open-water grid, in metres.

    Returns:
        ``[start, goal, *corners, *grid points]``.
    """
    return [start, goal, *extract_grid_nodes(navigable, grid_spacing)]


def merge_nearby_nodes(nodes: list[Position], navigable: BaseGeometry, threshold: float = 3.0,
                       protected: int = 2) -> list[Position]:
    """Merge nodes that are closer than `threshold` metres apart.

    Nodes are grouped into clusters, each node joining a cluster if it is within `threshold` of
    any member (so a chain of close nodes becomes one cluster). Each cluster is replaced by its
    centroid, or, if the centroid lies outside the navigable area (e.g. across a narrow inlet), by
    the first member that lies inside.

    This reduces graph size significantly when grid nodes cluster near the shoreline or when a
    hand-drawn outline has many closely spaced vertices. The greedy clustering is O(n²).

    Args:
        nodes: The nodes to merge.
        navigable: The area the representatives must lie in.
        threshold: Merge distance in metres; 0 or less returns `nodes` unchanged.
        protected: How many nodes at the front are never merged: 2 keeps start and goal (as
            `extract_nodes` puts them first), 0 for a node set without them.

    Returns:
        The protected nodes, then one node per cluster.
    """
    if threshold <= 0:
        return nodes

    inside = prep(navigable)

    # The first `protected` nodes are never merged. With the default of 2 that
    # is start and goal; a cached node set has neither, and passes 0.
    keep = nodes[:protected]
    other_nodes = nodes[protected:]
    
    # Build clusters using simple greedy approach
    used = [False] * len(other_nodes)
    clusters = []
    
    for i, node in enumerate(other_nodes):
        if used[i]:
            continue
        cluster = [node]
        used[i] = True
        
        # Find all nodes within threshold of any node in cluster
        changed = True
        while changed:
            changed = False
            for j, other in enumerate(other_nodes):
                if used[j]:
                    continue
                if any(math.dist(other, c) < threshold for c in cluster):
                    cluster.append(other)
                    used[j] = True
                    changed = True
        
        clusters.append(cluster)
    
    # Replace each cluster with a single representative
    merged = list(keep)
    for cluster in clusters:
        if len(cluster) == 1:
            merged.append(cluster[0])
            continue
        
        # Try centroid first
        cx = sum(n[0] for n in cluster) / len(cluster)
        cy = sum(n[1] for n in cluster) / len(cluster)
        centroid = (cx, cy)

        if inside.covers(Point(centroid)):
            merged.append(centroid)
        else:
            # Centroid drifted onto land (e.g. across a narrow inlet) — fall
            # back to the first cluster member that is still navigable.
            for node in cluster:
                if inside.covers(Point(node)):
                    merged.append(node)
                    break
    
    log.debug("merged %d nodes -> %d nodes (threshold = %s)",
              len(nodes), len(merged), threshold)
    return merged


def extract_grid_nodes(navigable: BaseGeometry, grid_spacing: float = 15.0) -> list[Position]:
    """The map's own nodes: shoreline and island corners, plus an open-water grid.

    `extract_nodes` without the start and goal, so the result depends only on the map and the
    spacing, which is what makes it worth caching.

    Args:
        navigable: The area to cover.
        grid_spacing: Spacing of the open-water grid, in metres.

    Returns:
        Nodes as ``(east, north)`` tuples.
    """
    nodes: list[Position] = []

    for poly in polygons_of(navigable):
        nodes.extend(tuple(c) for c in list(poly.exterior.coords)[:-1])
        for hole in poly.interiors:
            nodes.extend(tuple(c) for c in list(hole.coords)[:-1])

    if navigable.is_empty:
        return nodes

    inside = prep(navigable)
    x0, y0, x1, y1 = navigable.bounds
    x = x0
    while x <= x1:
        y = y0
        while y <= y1:
            if inside.covers(Point(x, y)):
                nodes.append((x, y))
            y += grid_spacing
        x += grid_spacing

    return nodes


# ── 3. Visibility ──────────────────────────────────────────────────────────────

_PAIR_BLOCK: int = 2_000_000
"""Candidate pairs tested per block.

Bounds peak memory: the whole upper triangle of a 6000-node graph is 18M pairs, which is worth
chunking.
"""


def visible_pairs(nodes: list[Position], navigable: BaseGeometry, max_leg_distance: float,
                  min_leg_distance: float = 0.0) -> list[tuple[int, int]]:
    """Which node pairs are within the leg bounds and clear of land.

    This is the expensive half of building a graph — O(n^2) `covers` calls — and
    it depends only on the map and the leg bounds. Not on the wind, and not on
    where the boat happens to be. Everything else is cheap arithmetic over the
    pairs this returns, which is why this is the half worth keeping.

    Args:
        nodes: Candidate waypoints.
        navigable: The area legs must stay inside.
        max_leg_distance: Longest leg to consider, in metres.
        min_leg_distance: Shortest leg to consider, in metres. 0 disables.

    Returns:
        Index pairs ``(i, j)`` with ``i < j``. Indices rather than coordinates,
        because on a fine grid there are hundreds of thousands of them.
    """
    arr = np.asarray(nodes, dtype=float)
    count = len(arr)
    if count < 2:
        return []

    shapely.prepare(navigable)
    kept_i, kept_j = [], []
    rows = max(1, _PAIR_BLOCK // count)

    for lo in range(0, count, rows):
        hi = min(lo + rows, count)
        i, j = np.meshgrid(np.arange(lo, hi), np.arange(count), indexing="ij")
        upper = j > i                       # each pair once, and never a self-pair
        i, j = i[upper], j[upper]
        if i.size == 0:
            continue

        span = np.hypot(arr[j, 0] - arr[i, 0], arr[j, 1] - arr[i, 1])
        within = (span <= max_leg_distance) & (span >= min_leg_distance)
        i, j = i[within], j[within]
        if i.size == 0:
            continue

        clear = shapely.covers(navigable, _segments(arr[i], arr[j]))
        kept_i.append(i[clear])
        kept_j.append(j[clear])

    if not kept_i:
        return []
    i = np.concatenate(kept_i)
    j = np.concatenate(kept_j)
    log.debug("visibility: %d pairs over %d nodes", i.size, count)
    return list(zip(i.tolist(), j.tolist()))


def _segments(starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Build one LineString per row of `starts`/`ends`, in one call.

    Args:
        starts: Array of shape (n, 2).
        ends: Array of shape (n, 2).

    Returns:
        An array of n LineStrings.
    """
    coords = np.empty((len(starts) * 2, 2), dtype=float)
    coords[0::2] = starts
    coords[1::2] = ends
    return shapely.linestrings(coords, indices=np.repeat(np.arange(len(starts)), 2))


def visible_from(point: Position, nodes: list[Position], navigable: BaseGeometry,
                 max_leg_distance: float, min_leg_distance: float = 0.0) -> list[int]:
    """Which nodes one extra point can see. O(n), not O(n^2).

    Attaching the boat and its goal to a cached graph costs one pass each,
    against the n^2 pass that produced the cache.

    Args:
        point: The point to attach.
        nodes: The cached node set.
        navigable: The area legs must stay inside.
        max_leg_distance: Longest leg to consider, in metres.
        min_leg_distance: Shortest leg to consider, in metres.

    Returns:
        Indices into `nodes` that `point` can reach directly.
    """
    arr = np.asarray(nodes, dtype=float)
    if len(arr) == 0:
        return []

    origin = np.asarray(point, dtype=float)
    span = np.hypot(arr[:, 0] - origin[0], arr[:, 1] - origin[1])
    index = np.flatnonzero((span >= min_leg_distance) & (span <= max_leg_distance))
    if index.size == 0:
        return []

    shapely.prepare(navigable)
    clear = shapely.covers(
        navigable, _segments(np.broadcast_to(origin, (index.size, 2)), arr[index])
    )
    return index[clear].tolist()


# ── 4. Costs ───────────────────────────────────────────────────────────────────

def escape_edges(point: Position, nodes: list[Position], body: Polygon,
                 navigable: BaseGeometry, model: SailingModel,
                 max_leg_distance: float, min_leg_distance: float = 0.0,
                 segment_cost: float = 0.0, shore_penalty: float = 0.0,
                 heading: float | None = None,
                 max_turn: float = 180.0) -> dict[Position, float]:
    """Costed edges out of the shore strip, for a point the margin excludes.

    A boat that has drifted inside the margin cannot see any graph node through
    the eroded area, so it is attached through the real water instead: any leg
    that stays on water and is sailable is offered. Being allowed out is not the
    same as wanting out quickly, though — on time alone the search would happily
    run along the shore inside the strip if that heads towards the goal. So the
    time spent in the strip is charged again, ``shore_penalty`` times over::

        cost = time * (1 + shore_penalty * fraction_of_leg_in_strip) + segment_cost

    With a large penalty the search first minimises time near the shore and
    only then total time, which is what a skipper does: get off the shore first,
    then sail for the mark. It is time, not distance, because on a lee shore
    the quickest way off is often a close reach, not straight away from land.

    Only outgoing edges are produced: the point is where the route starts, and
    nothing should route back into the strip through it.

    Given the boat's ``heading``, only legs it can take *without a maneuver*
    are offered: on the tack it is already on, and at most ``max_turn``
    degrees from where it points. A boat this close to shore may have no speed
    — it may be pinned against the land — and a tack needs speed to carry the
    bow through the wind, while bearing away swings the bow towards a lee
    shore. Straight ahead, or nearly, is what it can actually do.

    Args:
        point: The position inside the strip, ``(east, north)`` in metres.
        nodes: Candidate targets, all inside `navigable`.
        body: The un-eroded water body; escape legs must stay inside it.
        navigable: The eroded area; whatever of a leg lies outside it is strip.
        model: The boat's sailing model.
        max_leg_distance: Longest leg to consider, in metres.
        min_leg_distance: Shortest leg to consider, in metres.
        segment_cost: The per-leg charge, as on every other edge.
        shore_penalty: Extra weight on the time spent in the strip. 0 makes
            the strip free, i.e. merely legal.
        heading: The boat's heading, compass degrees, or None to allow any
            sailable leg.
        max_turn: With a heading, the largest turn onto a leg, degrees.

    Returns:
        ``{node: cost}`` for every sailable escape leg.
    """
    arr = np.asarray(nodes, dtype=float)
    if len(arr) == 0:
        return {}

    origin = np.asarray(point, dtype=float)
    span = np.hypot(arr[:, 0] - origin[0], arr[:, 1] - origin[1])
    index = np.flatnonzero((span >= min_leg_distance) & (span <= max_leg_distance))
    if index.size == 0:
        return {}

    starts = np.broadcast_to(origin, (index.size, 2))
    segments = _segments(starts, arr[index])
    shapely.prepare(body)
    clear = shapely.covers(body, segments)
    index, segments, starts = index[clear], segments[clear], starts[clear]
    if index.size == 0:
        return {}

    ends = arr[index]
    ok = model.headings_are_sailable(starts, ends)
    if heading is not None:
        ok &= _no_maneuver_needed(starts, ends, heading, model.wind_bearing_deg, max_turn)
    index, segments, starts, ends = index[ok], segments[ok], starts[ok], ends[ok]
    if index.size == 0:
        return {}

    # The boat sails a straight leg at one speed, so the share of the time spent
    # in the strip is the share of the length that lies outside the eroded area.
    length = span[index]
    safe = shapely.length(shapely.intersection(segments, navigable))
    exposed = np.clip(1.0 - safe / np.maximum(length, 1e-12), 0.0, 1.0)
    times = model.sailing_times(starts, ends)
    costs = times * (1.0 + shore_penalty * exposed) + segment_cost

    return {nodes[i]: float(c) for i, c in zip(index.tolist(), costs)}


def _no_maneuver_needed(starts: np.ndarray, ends: np.ndarray, heading: float,
                        wind_bearing: float, max_turn: float) -> np.ndarray:
    """Which legs the boat can turn onto from `heading` without tacking or jibing.

    The headings with the wind on one side form an open half-circle, so the
    short turn between two of them never passes through the wind or dead
    downwind: staying on the same tack is exactly "no maneuver".

    Args:
        starts: Leg starts, shape (n, 2).
        ends: Leg ends, shape (n, 2).
        heading: The boat's heading, compass degrees.
        wind_bearing: Where the wind blows from, compass degrees.
        max_turn: The largest turn allowed, degrees.

    Returns:
        A boolean array of shape (n,).
    """
    dx, dy = ends[:, 0] - starts[:, 0], ends[:, 1] - starts[:, 1]
    legs = np.degrees(np.arctan2(dx, dy)) % 360.0
    wind_on_port = (wind_bearing - legs) % 360.0 < 180.0
    same_tack = wind_on_port == ((wind_bearing - heading) % 360.0 < 180.0)
    turn = np.abs((legs - heading + 180.0) % 360.0 - 180.0)
    return same_tack & (turn <= max_turn)


def cost_pairs(nodes: list[Position], pairs: list[tuple[int, int]], model: SailingModel,
               segment_cost: float = 0.0) -> Graph:
    """Turn visible pairs into a directed adjacency costed for one wind.

    A pair is undirected but an edge is not: a leg may be sailable one way and
    inside the no-go zone the other, so each direction is tested separately.

    Args:
        nodes: The node set the pair indices refer to.
        pairs: Index pairs from `visible_pairs`.
        model: The boat's sailing model for the wind in question.
        segment_cost: A fixed charge added to every edge, so a route pays it
            once per leg. See `PlannerConfig.segment_cost`.

    Returns:
        ``{node: {neighbour: cost}}`` in time units plus the per-segment charge.
        The charge shapes the search only — `Route.duration` reports the boat's
        true sailing time, with no penalty in it.
    """
    graph: Graph = {n: {} for n in nodes}
    if not pairs:
        return graph

    arr = np.asarray(nodes, dtype=float)
    index = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    starts, ends = arr[index[:, 0]], arr[index[:, 1]]

    # Every edge's angle, sailability and cost in four array passes rather than
    # four Python calls per pair. The two directions are separate edges: a leg
    # can be sailable one way and inside the no-go zone the other.
    out_ok = model.headings_are_sailable(starts, ends)
    out_cost = model.sailing_times(starts, ends) + segment_cost
    back_ok = model.headings_are_sailable(ends, starts)
    back_cost = model.sailing_times(ends, starts) + segment_cost

    # Only the dict assembly stays in Python; the adjacency has to be built.
    for k, (i, j) in enumerate(pairs):
        u, v = nodes[i], nodes[j]
        if out_ok[k]:
            graph[u][v] = out_cost[k]
        if back_ok[k]:
            graph[v][u] = back_cost[k]
    return graph


def build_graph(nodes: list[Position], navigable: BaseGeometry, model: SailingModel,
                max_leg_distance: float = 60.0,
                min_leg_distance: float = 0.0,
                segment_cost: float = 0.0) -> Graph:
    """Build the directed visibility graph over the navigable area.

    An edge u->v exists only if its length is within the leg bounds, the leg
    stays inside the navigable area, and its heading is outside the no-go
    zone. The area is prepared once, since covers() dominates this loop.

    Args:
        nodes: Candidate waypoints as ``(east, north)`` tuples.
        navigable: The area legs must stay inside.
        model: The boat's sailing model, supplying no-go zone and leg costs.
        max_leg_distance: Longest leg to consider, in metres. Skipping long
            pairs cuts the O(n^2) checks sharply, but a leg the boat could
            sail directly is then never offered — see PlannerConfig.
        min_leg_distance: Shortest leg to consider, in metres. 0 disables.
        segment_cost: A fixed charge added to every edge; see `cost_pairs`.

    Returns:
        ``{node: {neighbour: cost}}`` with cost in time units.
    """
    pairs = visible_pairs(nodes, navigable, max_leg_distance, min_leg_distance)
    log.debug("visibility: %d pairs kept (leg bounds %s..%s)",
              len(pairs), min_leg_distance, max_leg_distance)
    return cost_pairs(nodes, pairs, model, segment_cost)


# ── 5. Search ──────────────────────────────────────────────────────────────────

def prune_graph(graph: Graph, start: Position, goal: Position) -> Graph:
    """Drop edges that are unlikely to be on the fastest path (`PlannerConfig.enable_pruning`).

    An edge u → v is kept if it brings the boat closer to the goal, or if it makes forward
    progress along the start → goal line (a backtrack of up to 10 % of the distance is allowed)
    without ending more than 15 % of the distance behind the start. Nodes more than 1.2 times as
    far from the goal as the start lose all their edges.

    This is a heuristic, not an exact reduction: it shrinks large searches a lot and usually
    keeps the fastest path, but a route that must first sail away from the goal (round a long
    island, out of a bay) can lose it, giving a slower route or none.

    Returns:
        A new, pruned graph; `graph` is unchanged.
    """
    gx, gy = goal[0] - start[0], goal[1] - start[1]
    goal_dist = math.hypot(gx, gy)
    if goal_dist < 1e-9:
        return graph
    
    # Goal direction unit vector
    gdx, gdy = gx / goal_dist, gy / goal_dist
    
    # Distance from start along the goal direction (signed)
    def progress(node):
        nx, ny = node[0] - start[0], node[1] - start[1]
        return nx * gdx + ny * gdy
    
    dist_to_goal = {n: math.dist(n, goal) for n in graph}
    
    pruned = {n: {} for n in graph}
    edges_removed = 0
    
    for u, neighbors in graph.items():
        u_dist = dist_to_goal[u]
        u_prog = progress(u)
        
        # Skip nodes that are farther from goal than start is
        # (unless they're the start itself)
        if u != start and u_dist > goal_dist * 1.2:
            edges_removed += len(neighbors)
            continue
        
        for v, cost in neighbors.items():
            v_dist = dist_to_goal[v]
            v_prog = progress(v)
            
            # Rule 1: Edge moves toward goal (reduces distance)
            moves_toward_goal = v_dist < u_dist
            
            # Rule 2: Edge makes forward progress along start→goal axis
            edge_progress = v_prog - u_prog
            makes_progress = edge_progress > -goal_dist * 0.1  # allow small backtrack
            
            # Rule 3: Destination is not behind the start line
            behind_start = v_prog < -goal_dist * 0.15
            
            if moves_toward_goal or (makes_progress and not behind_start):
                pruned[u][v] = cost
            else:
                edges_removed += 1
    
    log.debug("pruned %d edges", edges_removed)
    return pruned


def dijkstra(
    graph: Graph, start: Position, goal: Position
) -> tuple[list[Position] | None, float | None]:
    """The cheapest path from start to goal (Dijkstra's algorithm, stopping at the goal).

    Args:
        graph: The costed graph; start and goal must be nodes of it.
        start: Where the path starts.
        goal: Where it ends.

    Returns:
        ``(path, cost)``: the nodes from start to goal and the sum of their edge costs, or
        ``(None, None)`` if the goal cannot be reached.
    """
    inf  = float("inf")
    dist = {n: inf for n in graph}
    prev: dict[Position, Position | None] = {n: None for n in graph}
    dist[start] = 0.0
    pq = [(0.0, start)]

    while pq:
        d, u = heapq.heappop(pq)
        if u == goal:
            break
        if d > dist[u]:
            continue
        for v, w in graph[u].items():
            alt = d + w
            if alt < dist[v]:
                dist[v] = alt
                prev[v] = u
                heapq.heappush(pq, (alt, v))

    if dist[goal] == inf:
        return None, None

    path, node = [], goal
    while node is not None:
        path.append(node)
        node = prev[node]
    return list(reversed(path)), dist[goal]