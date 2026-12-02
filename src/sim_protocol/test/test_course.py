"""Course geometry helpers (sim_protocol.course) on the spec's Island Sprint `loaded`."""

import math

import pytest

from fake_sim import SPRINT_COURSE
from sim_protocol import RaceCourse, bearing, bearing_to, distance_to, parse_sim, wrap180
from sim_protocol.scenario import parse_course

LOADED = parse_sim({"type": "loaded", "re": 2, "scenario": "sprint", "map": "sprint", "start_time": 10,
                    "boats": [], "course": SPRINT_COURSE,
                    "buoys": [{"east": 70, "north": 16, "color": "yellow", "radius": 0.8}]})


def boat(east, north, nxt=0, finished=False):
    return parse_sim({"type": "observe", "time": 0, "race_clock": 0, "wind": {"direction": 0, "speed": 8}, "boats": {
        "b": {"east": east, "north": north, "heading": 0, "speed": 0, "velocity": {"east": 0, "north": 0},
              "yaw_rate": 0, "heel": None, "rudder": 0, "sail": 45, "boom": None,
              "wind": {"direction": 0, "speed": 8}, "apparent_wind": {"angle": 0, "speed": 8}, "depth": None,
              "aground": False, "collision": False, "capsized": False,
              "race": {"next": nxt, "ocs": False, "finished": finished, "passed": [None] * 5,
                       "mark_touches": 0}}}}).boats["b"]


def test_from_loaded():
    c = RaceCourse.from_loaded(LOADED)
    assert len(c) == 5 and c.start_time == 10
    assert [c.kind(i) for i in range(5)] == ["start", "round", "round", "round", "finish"]
    assert c.side(1) == "starboard" and c.side(2) == "port" and c.side(0) is None
    assert c.point(0) == (0, 0) and c.mark("m1") == (145, 32)
    assert c.line_ends(4) == ((62, -337), (34, -303))
    assert c.via(1) == [(78, 72)] and c.via(4) == [(132, -224), (108, -268)]
    assert c.buoy_points() == [(70, 16, 0.8)]
    with pytest.raises(ValueError):
        c.line_ends(1)
    assert RaceCourse.from_loaded(LOADED.model_copy(update={"course": None})) is None


def test_next_point():
    c = RaceCourse.from_loaded(LOADED)
    assert c.next_point(boat(-45, 0)) == (0, 0)
    assert c.next_point(boat(10, 0, nxt=2)) == (48, -120)
    assert c.next_point(boat(40, -320, nxt=5, finished=True)) is None


def test_rounding_ray_points_outside_the_turn():
    c = RaceCourse.from_loaded(LOADED)
    into, out = c.leg_directions(1)
    ray = c.rounding_ray(1)
    assert math.hypot(*ray) == pytest.approx(1)
    assert ray[0] * (into[0] - out[0]) + ray[1] * (into[1] - out[1]) > 0
    with pytest.raises(ValueError):
        c.rounding_ray(0)
    # straight past a mark: to the side the boat passes on (port: right of the leg in)
    straight = parse_course({"marks": {"a": [-5, 0], "b": [5, 0], "m": [0, 50], "c": [-5, 100], "d": [5, 100]},
                             "sequence": [{"start": ["a", "b"]}, {"round": "m", "side": "port"},
                                          {"finish": ["c", "d"]}]})
    assert straight.rounding_ray(1) == pytest.approx((1, 0))


def test_bearings():
    assert bearing((0, 0), (10, 0)) == pytest.approx(90)
    assert bearing((0, 0), (0, -10)) == pytest.approx(180)
    assert bearing((0, 0), (-1, 1)) == pytest.approx(315)
    assert wrap180(350) == -10 and wrap180(-190) == 170 and wrap180(180) == -180
    b = boat(3, 4)
    assert distance_to(b, (0, 0)) == 5 and bearing_to(b, (3, 10)) == 0
