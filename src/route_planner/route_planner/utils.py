"""Bearings, angles and distances between waypoints.

All angles are compass degrees: 0 = north, clockwise. Positions are WayPoints, in metres east and
north of the map's origin.
"""

from typing import cast
import numpy as np

from route_planner.waypoint import WayPoint


def is_sailable_direction(
    start: WayPoint,
    end: WayPoint,
    wind_direction: float,
    minimum_tack_angle: float = 45,
) -> bool:
    """Whether the leg from start to end can be sailed directly, without tacking.

    Args:
        start: The start of the leg.
        end: The end of the leg.
        wind_direction: Where the wind blows from, degrees in [0, 360].
        minimum_tack_angle: The closest the boat can sail to the wind, degrees.

    Returns:
        True if the leg is at least minimum_tack_angle off the wind.
    """
    direction = bearing(start, end)  # in [0, 360] degrees
    return angular_distance(direction, wind_direction) >= minimum_tack_angle


def bearing(start: WayPoint, end: WayPoint) -> float:
    """The compass bearing from one waypoint to another.

    Args:
        start: Where the bearing is taken from.
        end: Where it points to.

    Returns:
        Degrees in [0, 360): 0 = north, 90 = east.
    """
    delta_east = end.east - start.east
    delta_north = end.north - start.north

    angle_rad = np.arctan2(delta_east, delta_north)
    angle_deg = np.degrees(angle_rad)
    bearing_deg = angle_deg % 360

    return cast(float, bearing_deg)


def angular_distance(angle1: float, angle2: float) -> float:
    """The unsigned angle between two bearings, the short way round.

    Args:
        angle1: First bearing, degrees.
        angle2: Second bearing, degrees.

    Returns:
        Degrees in [0, 180].
    """
    diff = (angle2 - angle1) % 360
    return min(diff, 360 - diff)


def point_to_line_distance(
    line_start: WayPoint,
    line_end: WayPoint,
    point: WayPoint,
) -> float:
    """The perpendicular distance from a point to a line segment, in metres.

    Args:
        line_start: Start of the segment.
        line_end: End of the segment.
        point: The point to measure from.

    Returns:
        The distance if the point's projection falls within the segment, otherwise infinity
        (also for a segment of zero length).
    """
    x1, y1 = line_start.east, line_start.north  # pylint: disable=invalid-name
    x2, y2 = line_end.east, line_end.north  # pylint: disable=invalid-name
    x0, y0 = point.east, point.north  # pylint: disable=invalid-name

    # Calculate the line vector
    dx = x2 - x1  # pylint: disable=invalid-name
    dy = y2 - y1  # pylint: disable=invalid-name

    # If start and end points are the same, return infinity
    if dx == 0 and dy == 0:
        return float("inf")

    # Calculate the squared length of the line segment
    line_length_squared = dx * dx + dy * dy

    # Calculate the parameter t that minimizes the distance
    t = ((x0 - x1) * dx + (y0 - y1) * dy) / line_length_squared  # pylint: disable=invalid-name

    # If t is outside [0,1], the orthogonal projection falls outside the segment
    if t < 0 or t > 1:
        return float("inf")

    # Calculate the projection point
    proj_x = x1 + t * dx
    proj_y = y1 + t * dy

    # Calculate the distance between the point and its projection
    distance = ((x0 - proj_x) ** 2 + (y0 - proj_y) ** 2) ** 0.5

    return cast(float, distance)
