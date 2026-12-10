"""A position on a route: metres east and north of the map's origin, soft or hard.

A hard waypoint is a mark the boat must reach. A soft one (a tacking corner the planner added) only
helps it get there, so the follower may cut it; see the is_soft field of boat_msgs/Location.
"""

from __future__ import annotations

import numpy as np
from typing import cast


class WayPoint:
    """A position on a route.

    Args:
        east: Metres east of the origin.
        north: Metres north of the origin.
        name: An optional label.
        identifier: An optional number.
        is_soft: Whether the follower may cut this waypoint.
    """

    def __init__(
        self,
        east: float,
        north: float,
        name: str | None = None,
        identifier: int | None = None,
        is_soft: bool = False
    ) -> None:
        self.east: float = east
        """Metres east of the origin."""
        self.north: float = north
        """Metres north of the origin."""
        self.is_soft: bool = is_soft
        """Whether this is a tacking corner the follower may cut, rather than a mark."""
        self.name: str | None = name
        """An optional label."""
        self.identifier: int | None = identifier
        """An optional number."""

    @classmethod
    def from_coordinates(
        cls,
        east: float,
        north: float,
        is_soft: bool = False,
        name: str | None = None,
        identifier: int | None = None,
    ) -> WayPoint:
        """The same as the constructor, with is_soft before name."""
        return cls(east, north, is_soft=is_soft, name=name, identifier=identifier)

    def distance(self, other: WayPoint) -> float:
        """The straight-line distance to another waypoint, in metres."""
        return cast(float, np.linalg.norm(self.to_numpy() - other.to_numpy()))

    def __eq__(self, value: object) -> bool:
        """Equal if every field is equal: coordinates, is_soft, name and identifier."""
        return (
            isinstance(value, WayPoint) and \
                self.east == value.east and \
                self.north == value.north and \
                self.is_soft == value.is_soft and \
                self.name == value.name and \
                self.identifier == value.identifier
        )

    def to_numpy(self) -> np.ndarray:
        """The coordinates as an array ``[east, north]``."""
        return np.array([self.east, self.north])

    def __str__(self) -> str:
        return f"WayPoint(({self.east}, {self.north}), {self.is_soft})"
