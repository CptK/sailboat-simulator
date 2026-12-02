"""loaded.land (sim_protocol.land), its map files (graph_route_planner map_loader) and course_waypoints."""

import json
import math
import sys
from pathlib import Path

import pytest

from sim_protocol.course import course_waypoints
from sim_protocol.land import is_land, land_polygons, to_geojson, water_polygon
from sim_protocol.messages import LandGrid, parse_sim
from sim_protocol.scenario import parse_course

REPO = Path(__file__).resolve().parents[3]

# 6 x 4 cells of 10 m from (-30, -20): an island of 2 x 2 cells at the centre, a rock in a corner
GRID = LandGrid(east=-30, north=-20, cell=10, cols=6, rows=4, depth=3, mask=[
    "000000",
    "001100",
    "001100",
    "000001",
])


def test_loaded_land_parses_and_is_optional():
    base = {"type": "loaded", "re": 1, "scenario": "s", "map": "m", "boats": [], "course": None,
            "start_time": None, "buoys": []}
    assert parse_sim(base).land is None
    loaded = parse_sim({**base, "land": GRID.model_dump()})
    assert loaded.land == GRID


def test_is_land_by_cell():
    assert is_land(GRID, -5, -5) is True          # row 1, column 2
    assert is_land(GRID, 5, 5) is True            # row 2, column 3
    assert is_land(GRID, -25, -15) is False
    assert is_land(GRID, 25, 15) is True          # the rock, north-east corner
    assert is_land(GRID, 31, 0) is None           # east of the grid
    assert is_land(GRID, 0, -21) is None          # south of it


def test_polygons():
    pytest.importorskip("shapely")
    land = land_polygons(GRID, simplify=0)
    assert len(land.geoms) == 2
    assert sorted(round(p.area) for p in land.geoms) == [100, 400]
    water = water_polygon(GRID, simplify=0)
    assert water.area == pytest.approx(60 * 40 - 500)
    assert not water.contains(__import__("shapely.geometry", fromlist=["Point"]).Point(0, 0))


def test_geojson_loads_as_a_map(tmp_path):
    pytest.importorskip("shapely")
    sys.path.insert(0, str(REPO / "src" / "graph_route_planner"))
    try:
        from graph_route_planner.map_loader import load_map
    except ImportError as err:      # yaml / shapely missing in this environment
        pytest.skip(str(err))
    path = tmp_path / "grid.geojson"
    path.write_text(json.dumps(to_geojson(GRID, "grid", simplify=0)))
    sail_map = load_map(path)
    assert sail_map.name == "grid"
    assert sail_map.water.area == pytest.approx(60 * 40 - 500)
    assert sail_map.component_for((-25, -15)) is not None
    assert sail_map.component_for((0, 0)) is None          # on the island


def test_exported_unity_maps_hold_their_courses():
    """maps/unity_*.geojson: every course mark of the Unity scenarios is on water."""
    pytest.importorskip("shapely")
    sys.path.insert(0, str(REPO / "src" / "graph_route_planner"))
    try:
        from graph_route_planner.map_loader import load_map
    except ImportError as err:
        pytest.skip(str(err))
    from sim_protocol.scenario import load_scenario
    for name in ("sprint", "archipelago"):
        sail_map = load_map(REPO / "maps" / f"unity_{name}.geojson")
        scenario = load_scenario(str(REPO / "scenarios" / f"unity_{name}.yaml"))
        assert scenario.map == name
        for mark, (e, n) in scenario.course.marks.items():
            assert sail_map.component_for((e, n)) is not None, f"{name}: {mark} on land"


SPRINT = {
    "marks": {"committee": [0, -25], "pin": [0, 25], "m1": [145, 32], "m2": [48, -120],
              "m3": [185, -208], "finish-boat": [62, -337], "finish-pin": [34, -303]},
    "sequence": [{"start": ["committee", "pin"], "time": 10},
                 {"round": "m1", "side": "starboard", "via": [[78, 72]]},
                 {"round": "m2", "side": "port"},
                 {"round": "m3", "side": "starboard"},
                 {"finish": ["finish-boat", "finish-pin"], "via": [[132, -224], [108, -268]]}],
}


def test_course_waypoints_round_outside_each_mark():
    course = parse_course(SPRINT)
    points = course_waypoints(course, clearance=25, overshoot=15)
    # start: the line's middle, then on towards m1
    assert points[0] == (0, 0)
    assert math.hypot(*points[1]) == pytest.approx(15, abs=0.1)
    assert points[2] == (78, 72)                                   # m1's via point
    for k, i in ((3, 1), (4, 2), (5, 3)):                          # one point per rounding
        mark = course.point(i)
        ray = course.rounding_ray(i)
        expected = (mark[0] + 25 * ray[0], mark[1] + 25 * ray[1])
        assert points[k] == pytest.approx(expected, abs=0.1)
    # finish: the vias, the middle, then on along the leg in
    assert points[6:8] == [(132, -224), (108, -268)]
    assert points[8] == (48, -320)
    assert len(points) == 10


def test_course_waypoints_without_via():
    points = course_waypoints(parse_course(SPRINT), via=False)
    assert (78, 72) not in points and (132, -224) not in points
    assert len(points) == 7


def test_rounding_point_is_on_the_rounding_side():
    """m1 to starboard: the boat passes north and east of it (outside the right turn), m2 to port: west."""
    course = parse_course(SPRINT)
    m1, m2 = course.point(1), course.point(2)
    p1, p2 = course_waypoints(course, via=False)[2:4]
    assert p1[0] > m1[0] and p1[1] > m1[1]
    assert p2[0] < m2[0]
