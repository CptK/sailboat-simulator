"""The land grid of `loaded.land` as lookups and polygons.

```python
sim.load("sprint")
grid = sim.loaded.land
is_land(grid, 120.0, -80.0)                 # True / False / None (outside the grid)
water = water_polygon(grid)                 # shapely: the sailable water in the grid
json.dump(to_geojson(grid, "sprint"), f)    # a map file the ROS planner loads
```

A simulator sends the land as a grid of cells round the course (messages.LandGrid): a cell is
marked where the water is shallower than the grid's depth, land included. With to_geojson,
scripts/scenarios/export_unity_maps.py turns Unity's into this repository's maps.

Lookups need nothing extra; the polygons need shapely (pip install 'sim-protocol[maps]').
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sim_protocol.messages import LandGrid

if TYPE_CHECKING:
    from shapely.geometry import MultiPolygon, Polygon
    from shapely.geometry.base import BaseGeometry

__all__ = ["is_land", "land_polygons", "water_polygon", "to_geojson"]


def is_land(grid: LandGrid, east: float, north: float) -> bool | None:
    """Whether the cell holding (east, north) is land or too shallow; None outside the grid."""
    j = int((east - grid.east) // grid.cell)
    i = int((north - grid.north) // grid.cell)
    if not (0 <= i < grid.rows and 0 <= j < grid.cols):
        return None
    return grid.mask[i][j] == "1"


def _bounds(grid: LandGrid) -> Polygon:
    """The grid's area as a shapely box."""
    from shapely.geometry import box
    return box(grid.east, grid.north, grid.east + grid.cols * grid.cell,
               grid.north + grid.rows * grid.cell)


def land_polygons(grid: LandGrid, simplify: float | None = None) -> MultiPolygon:
    """The marked cells merged into polygons, one per island or shoal.

    Args:
        grid: The land grid.
        simplify: Smooth the cell staircase, in metres; default half a cell,
            which moves no edge by more than that.

    Returns:
        A shapely MultiPolygon, clipped to the grid; empty if nothing is marked.
    """
    from shapely.geometry import MultiPolygon, Polygon, box
    from shapely.ops import unary_union

    cell = grid.cell
    boxes = []
    for i, row in enumerate(grid.mask):
        n0 = grid.north + i * cell
        j = 0
        while j < len(row):
            if row[j] != "1":
                j += 1
                continue
            start = j
            while j < len(row) and row[j] == "1":
                j += 1
            boxes.append(box(grid.east + start * cell, n0, grid.east + j * cell, n0 + cell))
    if not boxes:
        return MultiPolygon()
    land = unary_union(boxes)
    tolerance = cell / 2 if simplify is None else simplify
    if tolerance > 0:
        land = land.simplify(tolerance, preserve_topology=True)
    land = land.intersection(_bounds(grid))
    parts = ([land] if isinstance(land, Polygon)
             else [g for g in getattr(land, "geoms", []) if isinstance(g, Polygon)])
    return MultiPolygon([p for p in parts if not p.is_empty])


def water_polygon(grid: LandGrid, simplify: float | None = None) -> BaseGeometry:
    """The grid's area minus its land: where a boat can sail (shapely).

    simplify is as for land_polygons.
    """
    return _bounds(grid).difference(land_polygons(grid, simplify))


def to_geojson(grid: LandGrid, name: str, simplify: float | None = None) -> dict:
    """A GeoJSON FeatureCollection, as graph_route_planner's map_loader reads it.

    One "water" feature (the grid's area) and a "land" feature per island or shoal, largest
    first. Coordinates are metres east and north in the simulator's frame, not lon/lat.

    Args:
        grid: The land grid.
        name: The map's name, in the collection's and the water feature's properties.
        simplify: As for land_polygons.
    """
    from shapely.geometry import mapping

    land = land_polygons(grid, simplify)
    features = [{
        "type": "Feature",
        "properties": {"name": name, "kind": "water"},
        "geometry": mapping(_bounds(grid)),
    }]
    for k, poly in enumerate(sorted(land.geoms, key=lambda p: -p.area), 1):
        features.append({
            "type": "Feature",
            "properties": {"name": f"land {k}", "kind": "land"},
            "geometry": mapping(poly),
        })
    return {
        "type": "FeatureCollection",
        "properties": {"name": name, "units": "m", "frame": "local east/north",
                       "source": "loaded.land", "depth": grid.depth, "cell": grid.cell},
        "features": features,
    }
