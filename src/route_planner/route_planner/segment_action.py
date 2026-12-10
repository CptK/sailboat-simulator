"""Legs: how to get from one hard waypoint to the next, as waypoints.

A leg the boat can sail directly is a StraightWayAction: start and target. A leg too close to
the wind is a TackingWayAction: a zigzag of soft waypoints, each tack at the tack angle off the
wind, the first on the side that makes more progress. Tacks are a third of the leg's length,
and the last ones are merged when they would be short.

```python
from route_planner.segment_action import TackingWayAction
from route_planner.waypoint import WayPoint

leg = TackingWayAction(WayPoint(0.0, 0.0), WayPoint(40.0, 100.0), min_tack_angle=55.0)
route = leg.plan(wind_direction=0.0)    # the start, five soft waypoints, the target
```
"""

from abc import ABC
from abc import abstractmethod
import numpy as np
from typing import cast

from route_planner.waypoint import WayPoint


MAX_RECURSION_DEPTH_FOR_OPTIMIZATION = 10
"""How many times the last tacks may be merged."""


class WayAction(ABC):
    """A leg from start to target.

    Args:
        start: Where the leg starts: the boat's position or a hard waypoint.
        target: The hard waypoint it ends at.
        logger: Logs with .info(), .warning() and .error(); None prints.

    Raises:
        ValueError: The target is soft, or start or target is not a WayPoint.
    """

    def __init__(self, start: WayPoint, target: WayPoint, logger=None) -> None:
        if not isinstance(start, WayPoint):
            raise ValueError("Start must be a WayPoint.")

        if not isinstance(target, WayPoint):
            raise ValueError("Target must be a WayPoint.")

        self.start: WayPoint = start
        """Where the leg starts."""
        self.target: WayPoint = target
        """The hard waypoint it ends at."""
        self.__logger = logger

        if target.is_soft:
            raise ValueError("Target waypoint cannot be soft.")
        # start waypoint can be soft, as it can be the current location of the robot

    @abstractmethod
    def plan(self, wind_direction: float) -> list[WayPoint]:  # pragma: no cover
        """The leg's waypoints.

        Args:
            wind_direction: Where the wind blows from, compass degrees.

        Returns:
            The start, any soft waypoints, and the target.
        """
        pass

    def update_start(self, start: WayPoint) -> None:  # pragma: no cover
        """Set a new start."""
        self.start = start

    def _log(self, message: str, level: str = "info") -> None:
        """Log a message, or print it without a logger.

        Args:
            message: The message.
            level: "info", "warning" or "error".

        Raises:
            ValueError: Another level.
        """
        if self.__logger:
            if level == "info":
                self.__logger.info(message)
            elif level == "warning":
                self.__logger.warning(message)
            elif level == "error":
                self.__logger.error(message)
            else:
                raise ValueError(f"Unknown logging level: {level}")
        else:
            print(f"[{level.upper()}] {message}")


class StraightWayAction(WayAction):
    """A leg sailed directly: start and target."""

    def plan(self, wind_direction: float) -> list[WayPoint]:
        """[start, target]; the wind does not matter."""
        return [self.start, self.target]


class TackingWayAction(WayAction):
    """A leg too close to the wind, sailed as a zigzag of soft waypoints.

    Args:
        start: Where the leg starts.
        target: The hard waypoint it ends at.
        min_tack_angle: Degrees off the wind each tack is sailed at.
        logger: As for WayAction.
    """

    def __init__(self, start: WayPoint, target: WayPoint, min_tack_angle: float,
                 logger=None) -> None:
        super().__init__(start, target, logger)
        self.tack_angle: float = min_tack_angle
        """Degrees off the wind each tack is sailed at."""

    def plan(self, wind_direction: float) -> list[WayPoint]:
        """The zigzag: tacks of a third of the leg's length, alternating, until the target.

        If neither tack makes progress towards the target, the leg is sailed straight (and a
        warning logged): it should not have been a tacking leg.
        """
        start_x, start_y = self.start.east, self.start.north
        target_x, target_y = self.target.east, self.target.north

        # Calculate angle of line between start and target
        direction = np.array([target_x - start_x, target_y - start_y])

        # Continue with normal tacking logic - this code stays exactly the same
        wind_angle = np.radians(wind_direction)
        tack_angle = np.radians(self.tack_angle)

        # Calculate tack vectors ensuring minimum angle to wind
        # We need to use sin, cos and not cos, sin because of 0° = North and 90° = East
        right_tack = np.array([np.sin(wind_angle + tack_angle), np.cos(wind_angle + tack_angle)])
        left_tack = np.array([np.sin(wind_angle - tack_angle), np.cos(wind_angle - tack_angle)])

        # Choose tack direction based on progress while ensuring minimum angle
        right_progress = np.dot(right_tack, direction)
        left_progress = np.dot(left_tack, direction)

        if max(right_progress, left_progress) <= 0:
            # Both tacks are unsuitable - this shouldn't be a tacking problem
            # Fall back to direct path (caller should have used StraightWayAction)
            self._log("Both tacks unsuitable, falling back to direct path.", level="warning")
            return [self.start, self.target]

        tack_1, tack_2 = (
            (right_tack, left_tack) if right_progress > left_progress else (left_tack, right_tack)
        )

        # Calculate line to target for intersection checks
        line_to_target = direction / np.linalg.norm(direction)

        route = [self.start]
        max_tack_distance = np.linalg.norm(direction) / 3  # TODO: Make this a parameter

        while not self._overshoot(route[-1], line_to_target):
            current = np.array([route[-1].east, route[-1].north])

            if len(route) % 2 == 1:
                # Tack out at the chosen angle
                next_point = current + max_tack_distance * tack_1
                route.append(WayPoint.from_coordinates(east=next_point[0], north=next_point[1],
                                                       is_soft=True))
            else:
                next_point = self._line_intersection(route[0], line_to_target, route[-1], tack_2)
                route.append(next_point)

        # Remove overshooting point and add clean final approach
        route = route[:-1]
        final_point = self._line_intersection(route[-1], tack_1, self.target, tack_2)
        route.append(final_point)
        route.append(self.target)

        route = self._optimize_last_part(route, tack_1, tack_2)
        route = self._clean_points(route, threshold=0.001)

        return route

    def _overshoot(self, point: WayPoint, line_direction: np.ndarray) -> bool:
        """Whether point is past the target, along the line from start to target."""
        target_vec = np.array([self.target.east - self.start.east,
                               self.target.north - self.start.north])
        point_vec = np.array([point.east - self.start.east, point.north - self.start.north])
        # Project both vectors onto line direction
        target_proj = np.dot(target_vec, line_direction)
        point_proj = np.dot(point_vec, line_direction)
        return cast(bool, point_proj > target_proj)

    def _line_intersection(
        self, point1: WayPoint, direction1: np.ndarray, point2: WayPoint, direction2: np.ndarray
    ) -> WayPoint:
        """Where the line through point1 along direction1 meets the one through point2 along
        direction2, as a soft waypoint."""
        A = np.vstack([direction1, direction2]).T  # pylint: disable=invalid-name
        d = np.array([point1.east - point2.east,  # pylint: disable=invalid-name
                      point1.north - point2.north])
        x, _, _, _ = np.linalg.lstsq(A, d, rcond=None)
        intersection = np.array([point1.east, point1.north]) - x[0] * direction1
        return WayPoint.from_coordinates(east=intersection[0], north=intersection[1], is_soft=True)

    def _optimize_last_part(
        self, route: list[WayPoint], tack1: np.ndarray, tack2: np.ndarray, recursion_depth: int = 0
    ) -> list[WayPoint]:
        """Merge the last two tacks while the last one is under 2/3 of the mean tack length."""
        if recursion_depth > MAX_RECURSION_DEPTH_FOR_OPTIMIZATION or len(route) < 4:
            return route

        # get the distance between two consecutive points
        route_np = np.array([[point.east, point.north] for point in route])
        distances = np.linalg.norm(np.diff(route_np, axis=0), axis=1)
        mean_distance = np.mean(distances)

        if distances[-1] > mean_distance * 2 / 3:
            return route

        # keep a reference to the target and remove it from the route
        target = route[-1]
        route = route[:-1]

        # get the vector of the last tack to the target of the current route
        m1_to_target = target - route[-1]

        # we want to merge the last two points before the target, so we add the vector from the
        # last tack to the second to last point which becomes the merged point
        intermediate = route[-2] + m1_to_target
        route = route[:-2]
        route.append(intermediate)

        # re-add the target to the route
        route.append(target)

        # check if the new route is already optimal or if we need to optimize it further
        return self._optimize_last_part(route, tack1, tack2, recursion_depth + 1)

    def _clean_points(self, route: list[WayPoint], threshold: float) -> list[WayPoint]:
        """Drop points closer than threshold (metres) to the one before."""
        done = False
        i = 1
        while not done:
            p1 = np.array([route[i - 1].east, route[i - 1].north])  # pylint: disable=invalid-name
            p2 = np.array([route[i].east, route[i].north])  # pylint: disable=invalid-name
            distance = np.linalg.norm(p1 - p2)
            if distance < threshold:
                route.pop(i)
            else:
                i += 1

            if i >= len(route):
                done = True

        return route


if __name__ == "__main__":  # pragma: no cover
    start = WayPoint.from_coordinates(east=0, north=0)
    target = WayPoint.from_coordinates(east=1, north=1)
    wind_direction = -90  # pylint: disable=C0103

    way_action = TackingWayAction(start, target, 45)

    route = way_action.plan(wind_direction)

    import matplotlib.pyplot as plt

    points = np.array([point.to_numpy() for point in route])
    print(points)

    # Plot wind direction grid
    x_min, x_max = -2, 2  # Plotting bounds
    y_min, y_max = -1, 2

    # Convert from compass/nautical angles (0° = North) to mathematical angles (0° = East)
    math_angle = np.radians(90 - wind_direction)  # Convert to mathematical angle
    wind_vector = np.array([np.cos(math_angle), np.sin(math_angle)])

    # Create grid of starting points perpendicular to wind direction
    perp_vector = np.array([-wind_vector[1], wind_vector[0]])

    # Create lines parallel to wind direction
    for t in np.arange(-2, 2, 0.1):
        start_point = t * perp_vector
        line_x = [start_point[0] + s * wind_vector[0] for s in [-2, 2]]
        line_y = [start_point[1] + s * wind_vector[1] for s in [-2, 2]]
        plt.plot(line_x, line_y, color="lightgray", linestyle="-", alpha=0.3, zorder=1)

    plt.plot(points[:, 0], points[:, 1], label="Tacking path")
    plt.scatter(points[:, 0], points[:, 1])
    plt.plot([start.east, target.east], [start.north, target.north], "r--", label="Straight path")
    plt.legend()
    plt.title(f"Wind direction: {wind_direction}")

    min_x, max_x = min(points[:, 0]), max(points[:, 0])
    min_y, max_y = min(points[:, 1]), max(points[:, 1])

    plt.xlim(min_x - 0.05, max_x + 0.05)
    plt.ylim(min_y - 0.05, max_y + 0.05)

    plt.savefig("path.png")
