"""Bearings and angles between waypoints.

All angles are compass degrees: 0 = north, clockwise. Positions are WayPoints, in metres east and
north of the map's origin.
"""

from typing import cast
import numpy as np

from route_follower.waypoint import WayPoint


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
