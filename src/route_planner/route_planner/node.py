"""The node that plans a route through the mission's waypoints and steers along it, on open water.

It takes the waypoints of /planning/target_route, adds tacking waypoints where a leg points into
the wind, and publishes a desired heading every step_interval seconds for the controller. It has
no map: it plans and steers as if there were no land.

    /planning/target_route ─┐                       ┌─> /planning/desired_heading ──> controller
    /sense/boat_info       ─┼─> route_planner_node ─┼─> /planning/current_route
    /sense/wind            ─┘                       └─> /planning/route_completed

launch/launch.py runs it with the simulation and the controller (scripts/sim/run_simulation.py). On
maps, graph_route_planner and route_follower do this job instead (launch/launch_graph.py).

## Running it

    ros2 launch route_planner route_planner.launch.py
    ros2 topic pub --once /planning/target_route boat_msgs/msg/Route \
      "{waypoints: [{east: 40.0, north: 100.0}]}"

The launch file loads resource/parameters.yaml, whose keys are under route_planner_node: run
without it, the node fails at startup on a missing parameter. If the parameters are invalid, it
logs the error and does nothing.

## Each step

Every step_interval seconds, once it has a route, the boat's position and heading, and the wind:

1. On the first step after a new route, the route is planned from the boat's position
   (route_planner.planner.Mission.plan).
2. Mission.step returns the heading to steer: towards the next waypoint, or the next heading of a
   tack or jibe in progress (see the planner module).
3. The node publishes it, and the planned route on /planning/current_route, which the simulation
   draws.
4. Once the last waypoint is reached, it publishes True on /planning/route_completed, every step
   from then on. The desired heading is then 0 (north).

Until all inputs have arrived it publishes nothing and warns, at most every
time_between_missing_values_logs seconds.

## New routes

A route on /planning/target_route replaces the mission, and a maneuver in progress with it.
Every waypoint in it is a hard one, to be reached in turn.

Headings are compass degrees, positions metres east and north, wind speed m/s (see the
Conventions page).
"""
from datetime import datetime
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import field_validator
from pydantic import model_validator
import signal
import warnings

# ROS2 interfaces
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

# Boat messages and services
from boat_msgs.msg import BoatInfo
from boat_msgs.msg import Wind
from boat_msgs.msg import Heading
from boat_msgs.msg import Route as RouteMsg
from boat_msgs.msg import Location as LocationMsg
from std_msgs.msg import Bool

# Planning backend
from .planner import Mission
from .waypoint import WayPoint


class Config(BaseModel):
    """The node's parameters, validated; see resource/parameters.yaml for the values used.

    Values out of range are refused; a few that are allowed but unusual only warn.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    step_interval: float = Field(..., gt=0)
    """Seconds between steps: how often a desired heading is published."""

    dist_threshold: float = Field(..., ge=0)
    """Metres from a waypoint at which it counts as reached."""
    off_course_threshold: float = Field(..., ge=0)
    """Metres off the line between the previous and the next waypoint that trigger a replan."""
    min_tack_angle: float = Field(..., ge=0)
    """Degrees off the wind a leg must be to be sailed directly.

    Planning adds 5° to it, so a leg planned as straight is not replanned at once when the wind
    shifts a little.
    """
    safe_jibe_threshold: float = Field(..., ge=0)
    """Wind speed in m/s above which a turn downwind is made as a tack instead of a jibe."""
    maneuver_heading_step_size: float = Field(..., ge=0)
    """Degrees a tack or jibe turns the commanded heading per step."""
    command_step_size_multiplier: float = Field(..., ge=0)
    """Each maneuver command overshoots its step by (multiplier - 1) steps, so the boat keeps
    turning."""
    heading_tolerance: float = Field(..., ge=0)
    """Degrees within which a maneuver's step, or its target heading, counts as reached."""
    max_steps_to_cross_wind_when_tacking: int = Field(..., ge=0)
    """Steps a tack may take to bring the bow through the wind; after that it becomes a jibe."""

    time_between_missing_values_logs: float = Field(5.0, ge=0)
    """Seconds between warnings about inputs that have not arrived yet."""

    @field_validator("dist_threshold")
    @classmethod
    def validate_dist_threshold(cls, dist_threshold: float) -> float:
        """Warn about a reach under 1 m, which needs very precise steering."""
        if dist_threshold < 1:
            warnings.warn(
                f"Distance threshold is set to a very low value ({dist_threshold}m), "
                "requiring high precision for reaching waypoints."
            )
        return dist_threshold

    @field_validator("off_course_threshold")
    @classmethod
    def validate_off_course_threshold(cls, off_course_threshold: float) -> float:
        """Warn about an off-course threshold under 1 m, which replans very often."""
        if off_course_threshold < 1:
            warnings.warn(
                f"Off course threshold is set to a very low value ({off_course_threshold}m), "
                "requiring high precision for staying on course and causing potentially "
                "frequent route replanning."
            )
        return off_course_threshold

    @model_validator(mode="after")
    def validate_time_to_cross_wind_when_tacking(self) -> "Config":
        """Warn if a tack gets less than 10 s (max steps x step_interval) to cross the wind."""
        max_steps = self.max_steps_to_cross_wind_when_tacking
        step_interval = self.step_interval
        total_allowed_seconds = max_steps * step_interval
        if total_allowed_seconds < 10:
            warnings.warn(
                "The maximum time to cross the wind when tacking is set to a very low value "
                f"({total_allowed_seconds}s)."
            )
        return self

    def __str__(self) -> str:
        """The values as indented JSON, for the log."""
        return self.model_dump_json(indent=4)


class RoutePlanner(Node):
    """Plans the route, tacking where it must, and publishes the heading to steer along it.

    It starts once it has a route, the boat's position and heading, and the wind.

    Subscribes to:
        **/planning/target_route** (Route): The waypoints to sail to; a new one replaces the old
        **/sense/boat_info** (BoatInfo): Position (metres) and heading (degrees)
        **/sense/wind** (Wind): Direction the wind blows from (degrees) and its speed (m/s)

    Publishes:
        **/planning/desired_heading** (Heading): The heading to steer, every step_interval
        **/planning/current_route** (Route): The planned route ahead, tacking waypoints included
        **/planning/route_completed** (Bool): True, every step once the last waypoint is reached

    Args:
        **kwargs: Passed on to rclpy's Node, e.g. parameter_overrides in tests.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__("route_planner", automatically_declare_parameters_from_overrides=True,
                         **kwargs)

        # STATE - INIT
        try:
            self.config: Config = self._load_config()
            """The validated parameters."""
            self.get_logger().info(f"Config loaded successfully:\n{self.config}")
        except ValueError as err:
            self.get_logger().error(f"Config validation failed: {err}")
            return

        self.mission: Mission | None = None
        """The route being sailed; None until the first /planning/target_route."""
        self.last_boat_location: WayPoint | None = None
        """The boat's latest position."""
        self.last_boat_heading: float | None = None
        """The boat's latest heading, compass degrees."""
        self.wind_direction: float | None = None
        """Where the wind blows from, compass degrees."""
        self.wind_speed: float | None = None
        """m/s."""

        # LOGGING - TIMER
        # If values are missing, the node logs warnings which should not be spammed and therefore
        # are throttled
        self._last_missing_route_log_time: datetime = datetime.now()
        self._last_missing_wind_log_time: datetime = datetime.now()
        self._last_missing_location_log_time: datetime = datetime.now()
        self._last_missing_heading_log_time: datetime = datetime.now()

        # SUBSCRIBER - INIT
        self.create_subscription(BoatInfo, "/sense/boat_info", self._on_boat_info, 1)
        self.create_subscription(Wind, "/sense/wind", self._on_wind_change, 1)
        self.create_subscription(RouteMsg, "/planning/target_route", self._on_subgoal_change, 1)

        # PUBLISHER - INIT
        self._publisher_current_heading_as_angle = self.create_publisher(
            Heading, "/planning/desired_heading", 1
        )
        self._publisher_current_route = self.create_publisher(
            RouteMsg, "/planning/current_route", 1)
        self._publisher_route_completed = self.create_publisher(
            Bool, "/planning/route_completed", 1)

        # TIMER for desired heading
        self._timer = self.create_timer(self.config.step_interval,
                                        self._desired_heading_timer_callback)

    def _load_config(self) -> Config:
        """Read the parameters into a Config.

        Raises:
            ValueError: A value is out of range (pydantic's ValidationError).
        """
        return Config(
            step_interval=self.get_parameter("step_interval").value,
            dist_threshold=self.get_parameter("dist_threshold").value,
            off_course_threshold=self.get_parameter("off_course_threshold").value,
            min_tack_angle=self.get_parameter("min_tack_angle").value,
            safe_jibe_threshold=self.get_parameter("safe_jibe_threshold").value,
            maneuver_heading_step_size=self.get_parameter("maneuver_heading_step_size").value,
            command_step_size_multiplier=self.get_parameter("command_step_size_multiplier").value,
            heading_tolerance=self.get_parameter("heading_tolerance").value,
            max_steps_to_cross_wind_when_tacking=self.get_parameter(
                "max_steps_to_cross_wind_when_tacking"
            ).value,
            time_between_missing_values_logs=self.get_parameter(
                "time_between_missing_values_logs").value,
        )

    def _on_wind_change(self, msg: Wind) -> None:
        """Keep the wind; an angle outside [0, 360] is logged and ignored."""
        if not (0 <= msg.angle <= 360):
            self.get_logger().error(
                f"Invalid wind angle: {msg.angle}. Must be between 0 and 360 degrees.")
            return

        self.wind_direction = msg.angle
        self.wind_speed = msg.speed

    def _on_boat_info(self, msg: BoatInfo) -> None:
        """Keep the boat's position and heading."""
        self.last_boat_location = WayPoint(msg.x, msg.y)
        self.last_boat_heading = msg.heading

    def _on_subgoal_change(self, msg: RouteMsg) -> None:
        """Start a new mission with the route's waypoints; plan it now if the inputs are there."""
        waypoints: list[WayPoint] = []
        for wp_msg in msg.waypoints:
            waypoints.append(WayPoint.from_coordinates(wp_msg.east, wp_msg.north))

        self.get_logger().info("New target route received")
        self.get_logger().info(f"Waypoints: {waypoints}")

        self.mission = Mission(
            waypoints=waypoints,
            dist_threshold=self.config.dist_threshold,
            off_course_threshold=self.config.off_course_threshold,
            min_tack_angle=self.config.min_tack_angle,
            safe_jibe_threshold=self.config.safe_jibe_threshold,
            maneuver_heading_step_size=self.config.maneuver_heading_step_size,
            command_step_size_multiplier=self.config.command_step_size_multiplier,
            heading_tolerance=self.config.heading_tolerance,
            max_steps_to_cross_wind_when_tacking=self.config.max_steps_to_cross_wind_when_tacking,
            logger=self.get_logger(),
        )

        # Plan the route if we have the required data, otherwise it will be planned on first step
        if self.last_boat_location is not None and self.wind_direction is not None:
            self.mission.plan(self.last_boat_location, self.wind_direction)
            self.get_logger().info("Initial route planned")

    def _desired_heading_timer_callback(self) -> None:
        """One step: plan if needed, then publish the heading, the route and completion."""
        if self.mission is None:
            if (
                datetime.now() - self._last_missing_route_log_time
            ).total_seconds() > self.config.time_between_missing_values_logs:
                self._last_missing_route_log_time = datetime.now()
                self.get_logger().warn("No mission set yet")
            return

        if self.last_boat_location is None:
            if (
                datetime.now() - self._last_missing_location_log_time
            ).total_seconds() > self.config.time_between_missing_values_logs:
                self._last_missing_location_log_time = datetime.now()
                self.get_logger().warn("No location published yet")
            return

        if self.last_boat_heading is None:
            if (
                datetime.now() - self._last_missing_heading_log_time
            ).total_seconds() > self.config.time_between_missing_values_logs:
                self._last_missing_heading_log_time = datetime.now()
                self.get_logger().warn("Heading of the boat is unknown")
            return

        if self.wind_direction is None or self.wind_speed is None:
            self.get_logger().warn("Wind data is not valid yet")
            return

        # Plan the route if it hasn't been planned yet
        if not getattr(self.mission, 'route', None):
            self.mission.plan(self.last_boat_location, self.wind_direction)
            self.get_logger().info("Route planned")

        desired_heading = self.mission.step(self.last_boat_location, self.last_boat_heading,
                                            self.wind_direction, self.wind_speed)
        self._publisher_current_heading_as_angle.publish(Heading(heading=desired_heading))

        # Publish current route as RouteMsg
        route_msg = RouteMsg()
        for wp in self.mission.route:
            wp_msg = LocationMsg(east=wp.east, north=wp.north, is_soft=wp.is_soft)
            route_msg.waypoints.append(wp_msg)

        self._publisher_current_route.publish(route_msg)

        # Publish route completion status
        if self.mission.completed:
            self._publisher_route_completed.publish(Bool(data=True))


def main(args: list[str] | None = None) -> None:
    """Run the node until it is interrupted."""
    rclpy.init(args=args)

    node = RoutePlanner()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass

    # A second SIGINT (ros2 launch forwards one after the run script's) must
    # not interrupt the cleanup below
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    rclpy.try_shutdown()  # the SIGINT handler may already have shut down


if __name__ == "__main__":
    main()
