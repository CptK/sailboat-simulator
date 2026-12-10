"""Course geometry for bots: where the next element is, its line ends, the marks, the buoys.

```python
sim.load("sprint")                      # sim.course is a RaceCourse
boat = sim.reset().boats["boat"]
target = sim.course.next_point(boat)    # (east, north) of the element to pass next
print(bearing_to(boat, target), distance_to(boat, target))
```

A course is a sequence of elements, indexed from 0 (the start): a start line, marks to round,
gates, and a finish line. What counts as passing each is defined in scenarios/README.md
("Course"); the simulator judges it, and a boat's `race.next` is the element it must pass next.
course_waypoints turns a course into points that a waypoint follower can sail.

Bearings are compass degrees (0 = north, 90 = east); positions are (east, north) metres.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from sim_protocol.messages import BoatState, Buoy, Loaded
from sim_protocol.scenario import Course, parse_course

__all__ = ["RaceCourse", "bearing", "bearing_to", "distance_to", "wrap180", "Point",
           "course_waypoints"]

Point = tuple[float, float]
"""(east, north) in metres."""


def wrap180(angle: float) -> float:
    """An angle in degrees wrapped to [-180, 180)."""
    return (angle + 180.0) % 360.0 - 180.0


def bearing(frm: Point, to: Point) -> float:
    """Compass bearing from one point to another, degrees in [0, 360)."""
    return math.degrees(math.atan2(to[0] - frm[0], to[1] - frm[1])) % 360.0


def _xy(p: BoatState | Point) -> Point:
    """A boat state's or a point's (east, north)."""
    return (p.east, p.north) if hasattr(p, "east") else (float(p[0]), float(p[1]))


def bearing_to(boat: BoatState | Point, point: Point) -> float:
    """Compass bearing from a boat (or point) to a point."""
    return bearing(_xy(boat), point)


def distance_to(boat: BoatState | Point, point: Point) -> float:
    """Metres from a boat (or point) to a point."""
    b = _xy(boat)
    return math.hypot(point[0] - b[0], point[1] - b[1])


@dataclass
class RaceCourse(Course):
    """A course as `loaded` reports it, with the buoys and helpers that take a boat's state.

    Elements are indexed as in the course sequence (0 = the start); a boat's
    ``race.next`` is the index of the element it must pass next.
    """

    buoys: list[Buoy] = field(default_factory=list)
    """The buoys that are not course marks: obstacles."""

    @classmethod
    def from_loaded(cls, loaded: Loaded) -> RaceCourse | None:
        """The course of a `loaded` reply; None when the scenario has none."""
        if loaded.course is None:
            return None
        c = parse_course(loaded.course)
        return cls(c.marks, c.sequence, c.start_time, c.rounding_radius, list(loaded.buoys))

    def __len__(self) -> int:
        """The number of elements."""
        return len(self.sequence)

    def kind(self, i: int) -> str:
        """"start", "round", "gate" or "finish"."""
        return self.sequence[i].kind

    def side(self, i: int) -> str | None:
        """For a round: "port" (leave the mark to the left, turn counter-clockwise) or
        "starboard"; None for a line."""
        return self.sequence[i].side

    def via(self, i: int) -> list[Point]:
        """Soft points to sail through on the way to element i: planner hints, which the rules
        ignore."""
        return list(self.sequence[i].via)

    def next_index(self, boat: BoatState) -> int | None:
        """The element the boat must pass next; None once it has finished, or without race
        state."""
        if boat.race is None or boat.race.finished or boat.race.next >= len(self.sequence):
            return None
        return boat.race.next

    def next_point(self, boat: BoatState) -> Point | None:
        """Position of the element to pass next (a mark, or the middle of a line); None when
        finished."""
        i = self.next_index(boat)
        return None if i is None else self.point(i)

    def line_ends(self, i: int) -> tuple[Point, Point]:
        """The two ends of a start, gate or finish line.

        Raises:
            ValueError: Element i is a round.
        """
        if self.sequence[i].kind == "round":
            raise ValueError(f"course element {i} is a round, not a line")
        a, b = self.ends(i)
        return a, b

    def buoy_points(self) -> list[tuple[float, float, float]]:
        """The obstacles that are not course marks: (east, north, radius)."""
        return [(b.east, b.north, b.radius) for b in self.buoys]


def course_waypoints(course: Course, clearance: float = 25.0, overshoot: float = 15.0,
                     via: bool = True) -> list[Point]:
    """Waypoints that sail a course: what a waypoint follower must visit to pass every element.

    For a navigation stack without race logic (the ROS stack): sail through them in order and
    every element is passed the way the rules count it, the start once the gun has gone.

    - start: the line's middle, then ``overshoot`` metres on towards the next element;
    - round: the element's via points, then one point ``clearance`` metres out
      on the rounding ray. The legs in and out lie on either side of the ray,
      so a boat that sails through that point crosses the ray outside the
      mark, which is what counts as rounding it;
    - gate, finish: the via points, the middle, then ``overshoot`` metres on
      along the leg in (the direction the line is crossed).

    Args:
        course: A course, e.g. ``RaceCourse.from_loaded(loaded)`` or a scenario's.
        clearance: Metres from a mark to the point the boat rounds it through;
            at least a turning radius plus the waypoint radius of the follower.
        overshoot: Metres beyond a line, so the boat is clearly across it.
        via: Include the course's via points. They steer a bot that knows no
            land round the islands; a planner with the map (the ROS stack's)
            finds its own way, and on tight via points a boat that turns wide
            overshoots into the land they were meant to avoid.

    Returns:
        The points in order, rounded to 0.1 m.
    """
    points: list[Point] = []
    for i, element in enumerate(course.sequence):
        if via:
            points.extend(tuple(p) for p in element.via)
        into, out = course.leg_directions(i)
        here = course.point(i)
        if element.kind == "round":
            ray = course.rounding_ray(i)
            points.append((here[0] + clearance * ray[0], here[1] + clearance * ray[1]))
        else:
            ahead = out if element.kind == "start" else into
            points.append(here)
            points.append((here[0] + overshoot * ahead[0], here[1] + overshoot * ahead[1]))
    return [(round(e, 1), round(n, 1)) for e, n in points]
