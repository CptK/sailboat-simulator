"""Tests for the shapely helpers."""

from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Point, Polygon, box

from graph_route_planner.geometry import polygons_of


def test_polygon_and_multipolygon():
    a, b = box(0, 0, 1, 1), box(2, 0, 3, 1)
    assert polygons_of(a) == [a]
    assert polygons_of(MultiPolygon([a, b])) == [a, b]


def test_empty_gives_no_polygons():
    assert polygons_of(Polygon()) == []
    assert polygons_of(GeometryCollection()) == []


def test_lines_and_points_are_dropped():
    # Two squares sharing only an edge, or only a corner, intersect in no area.
    assert isinstance(box(0, 0, 1, 1).intersection(box(1, 0, 2, 1)), LineString)
    assert polygons_of(box(0, 0, 1, 1).intersection(box(1, 0, 2, 1))) == []
    assert polygons_of(box(0, 0, 1, 1).intersection(box(1, 1, 2, 2))) == []


def test_collection_keeps_only_its_areas():
    area = box(0, 0, 1, 1)
    mixed = GeometryCollection([area, LineString([(2, 0), (3, 0)]), Point(5, 5),
                                MultiPolygon([box(4, 0, 5, 1)])])
    assert polygons_of(mixed) == [area, box(4, 0, 5, 1)]
