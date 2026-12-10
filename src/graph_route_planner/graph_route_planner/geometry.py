"""Small shapely helpers shared across the package.

Every geometry here is in the planner's local frame: (east, north) metres, as map_loader projects
the maps. Water is usually a MultiPolygon of disjoint bodies, and these helpers smooth over the
difference between one polygon, several and none.
"""

import math

from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry


def bbox_diagonal(geom: BaseGeometry) -> float:
    """The diagonal of a geometry's bounding box, in metres.

    No two points inside the geometry can be further apart than this, which
    makes it the shortest leg limit that never truncates a legal leg.

    Args:
        geom: Any shapely geometry.

    Returns:
        The diagonal length, or 0.0 for empty geometry.
    """
    if geom.is_empty:
        return 0.0
    x0, y0, x1, y1 = geom.bounds
    return math.hypot(x1 - x0, y1 - y0)


def polygons_of(geom: BaseGeometry) -> list[Polygon]:
    """The polygons in a geometry, as a list: its areas, without lines and points.

    Shapely operations on polygons do not always return polygons: two squares that share only an
    edge intersect in a LineString, and a polygon that overlaps a box and touches it elsewhere
    gives a GeometryCollection of both. Only the areas matter here, so the rest is dropped.

    Args:
        geom: Any shapely geometry, possibly empty.

    Returns:
        The polygons in it (those of a MultiPolygon or GeometryCollection, nested ones too), or an
        empty list.
    """
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if hasattr(geom, "geoms"):                      # Multi* and GeometryCollection
        return [p for part in geom.geoms for p in polygons_of(part)]
    return []                                       # a point or a line: no area


def component_containing(
    water: Polygon | MultiPolygon, point: tuple[float, float]
) -> Polygon | None:
    """Find the single connected water body containing ``point``.

    Accepts a Polygon or MultiPolygon, so it works both on a whole map and on
    an eroded navigable area, which may have split into several pieces.

    Args:
        water: The navigable geometry to search.
        point: An ``(east, north)`` position in metres.

    Returns:
        The polygon containing ``point`` (its boundary counts as inside), or None if it is on
        land.
    """
    p = Point(point)
    for comp in polygons_of(water):
        if comp.covers(p):
            return comp
    return None
