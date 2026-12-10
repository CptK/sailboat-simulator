"""The node that expands a coarse mission into a sailable route, and keeps it valid.

A mission is the via points you want to round, in order — the corners of a
course, say. This node plans the water between them: each consecutive pair is
routed around land and islands over a visibility graph, and the segments are
concatenated into one detailed route, starting from where the boat actually is.

It also owns *replanning*. If the boat drifts off the planned route, or the wind
shifts enough to make a leg unsailable, it plans again from the boat's current
position through the via points still ahead, and publishes the new route. The
steering node simply receives it — deciding the path is this node's job alone.

    /planning/mission ─┐
    /sense/wind        ─┤
    /sense/boat_info   ─┼─> graph_route_planner ──> /planning/target_route
    /sense/collision   ─┘                                    │
                                                             v
                                                     route_follower ──> /planning/desired_heading

## Running it

It is part of the full stack in launch/launch_graph.py, which passes it the simulation's map
(`map:=kornaten`) and a grid suited to it. On its own:

```sh
ros2 launch graph_route_planner graph_route_planner.launch.py
```

The parameters are in resource/parameters.yaml, each explained there; set map_path to plan on
another map. The node is named graph_route_planner_node there and in the launch files, so a plain
`ros2 run` with that file needs `--ros-args -r __node:=graph_route_planner_node`; otherwise none
of its parameters apply and the node fails at startup.

## Planning

- Nothing is planned until a mission, the boat's position and the wind have all arrived; until
  then the node warns every time_between_missing_values_logs seconds.
- A mission with a via point on land is ignored. A via point closer to shore than the margin is
  moved just clear of it, with a warning.
- The route starts at the boat (moved onto the water if it is just over the shoreline) and runs
  through the via points not yet rounded. Each leg between two of them is planned with a
  CachedPlanner, so the visibility graph is built only once, on the first plan; on a large map
  that first plan takes seconds, and the node does nothing else meanwhile.
- In the published route, tacking corners the search added have is_soft set (the follower may cut
  them), and via points do not (they must be rounded). The route is latched, so a follower that
  starts late still receives it.
- A via point within dist_threshold counts as rounded. Once all are, the node stops planning until
  the next mission.

## Replanning

Every plan_interval seconds, but at most once per min_time_between_replanning, the node checks
whether the route still holds, and replans if:

- the wind has shifted by wind_shift_replan degrees since the route was planned;
- the boat ran aground (/sense/collision);
- the boat is more than margin_replan_depth metres inside the shore margin;
- the waypoint it steers at has moved into the no-go zone (by no_go_replan_margin degrees);
- the boat is more than off_course_threshold metres off the remaining route;
- a leg still ahead can no longer be sailed in the current wind;
- a fresh plan from the boat reaches the next via point clearly sooner (shortcut_min_saving and
  shortcut_min_fraction).

A wind shift or an unsailable leg replans the whole route. Everything else replans only the
boat's own leg to the next via point and keeps the legs between later via points, which depend
only on the map and the wind. See `GraphRoutePlanner._replan_reason` for why each trigger is
there.

## Frames

The map is projected to metres about its own bounding-box centre, and
those metres are published directly as Location.east / Location.north. This
assumes the map's centre is the world origin the simulation reports positions
in. Nothing in the stack carries a geodetic reference to check that against, so
if the two ever diverge the routes will be silently offset.
"""

import math
import signal
from datetime import datetime, timedelta

import rclpy
from rclpy.executors import ExternalShutdownException
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry
from shapely.prepared import prep
from std_msgs.msg import Bool

# Boat messages
from boat_msgs.msg import BoatInfo
from boat_msgs.msg import Location as LocationMsg
from boat_msgs.msg import Route as RouteMsg
from boat_msgs.msg import Wind

# Planning backend — plain Python, no ROS.
from graph_route_planner import DEFAULT_MAP
from graph_route_planner.graph import navigable_area
from graph_route_planner.map_loader import SailMap, load_map
from graph_route_planner.planner import (
    CachedPlanner,
    NoWaterError,
    PlannerConfig,
    Position,
    snap_to_navigable,
    snap_to_water,
)
from graph_route_planner.sailing import SailingModel

WIND_MADE_LEG_UNSAILABLE = "wind shift made a leg unsailable"
"""The replan reason for a wind that makes a leg ahead unsailable.

That leg may be any of them, so it is a reason to replan the whole route.
"""

ROUTE_QOS = QoSProfile(
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)
"""Quality of service for /planning/target_route: latched (transient local), reliable.

The route is state, not a stream. It is published once per plan, so a follower that starts
late, or restarts, would otherwise wait indefinitely for a route that has already been sent.
Latching hands the current route to every late subscriber. A TRANSIENT_LOCAL publisher still
satisfies a VOLATILE subscriber, so this stays compatible with default-QoS subscriptions.
"""


class Config(BaseModel):
    """The node's parameters, validated; see resource/parameters.yaml for what each one does.

    Raises:
        ValueError: If a value is out of range, or no_go_replan_margin is not below
            min_tack_angle, or margin_replan_depth is not below margin.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Map
    map_path: str = Field("")
    """Map to plan on: a name from maps/catalog.yaml, a KML file in maps/, or a path.

    Empty uses the default map (DEFAULT_MAP).
    """

    # Boat
    min_tack_angle: float = Field(..., gt=0, lt=90)
    """Closest the boat can sail to the wind, in degrees; legs inside this must tack."""

    # Cadence and replanning
    plan_interval: float = Field(..., gt=0)
    """How often the node checks whether to plan or replan, in seconds."""
    dist_threshold: float = Field(..., ge=0)
    """Radius in metres within which a via point or waypoint counts as reached."""
    off_course_threshold: float = Field(..., ge=0)
    """Distance from the planned route, in metres, that triggers a replan."""
    min_time_between_replanning: float = Field(..., ge=0)
    """Minimum time between two replans, in seconds."""
    no_go_replan_margin: float = Field(5.0, ge=0)
    """Degrees inside the no-go zone the bearing to the target must fall before a replan."""
    margin_replan_depth: float = Field(0.5, ge=0)
    """Metres inside the shore margin before the boat is replanned out of it."""
    wind_shift_replan: float = Field(10.0, gt=0, le=180)
    """Degrees the wind may shift from the one the route was planned for before a replan."""
    shortcut_min_fraction: float = Field(0.15, ge=0)
    """Share of the rest of the leg a fresh plan must save to replace the route."""
    shortcut_min_saving: float = Field(3.0, ge=0)
    """Least time, in the planner's time units, a fresh plan must save to replace the route."""

    # Search tuning: passed to the planner, see PlannerConfig for what each one does.
    margin: float = Field(..., gt=0)
    """Clearance kept from shore and islands, in metres."""
    grid_spacing: float = Field(..., gt=0)
    """Spacing of the open-water tacking grid, in metres."""
    merge_threshold: float = Field(..., ge=0)
    """Nodes closer than this (metres) are merged; 0 disables."""
    min_leg_distance: float = Field(..., ge=0)
    """Shortest leg considered, in metres; 0 disables."""
    max_leg_distance: float = Field(0.0, ge=0)
    """Longest leg considered, in metres; 0 derives it from the map, which never truncates."""
    segment_cost: float = Field(1.0, ge=0)
    """Fixed charge per leg, in the planner's time units, biasing the search to fewer turns."""
    shore_penalty: float = Field(20.0, ge=0)
    """Extra weight on time spent inside the shore margin, for a boat that starts there."""
    escape_max_turn: float = Field(45.0, ge=0, le=180)
    """Largest turn onto the first leg out of the shore margin, in degrees."""

    # Logging
    time_between_missing_values_logs: float = Field(5.0, ge=0)
    """Seconds between repeated warnings about missing inputs."""

    @model_validator(mode="after")
    def validate_no_go_margin(self) -> "Config":
        """Check that drift can trigger a replan: the margin must be inside the tack limit."""
        if self.no_go_replan_margin >= self.min_tack_angle:
            raise ValueError(
                f"no_go_replan_margin ({self.no_go_replan_margin}) must be below "
                f"min_tack_angle ({self.min_tack_angle}), or drift can never "
                f"trigger a replan at all"
            )
        return self

    @model_validator(mode="after")
    def validate_margin_replan_depth(self) -> "Config":
        """Check that the boat is replanned out of the shore margin before reaching land."""
        if self.margin_replan_depth >= self.margin:
            raise ValueError(
                f"margin_replan_depth ({self.margin_replan_depth}) must be below "
                f"margin ({self.margin}), or the boat is on the shore before it replans"
            )
        return self

    @field_validator("plan_interval")
    @classmethod
    def validate_plan_interval(cls, plan_interval: float) -> float:
        """Warn about an interval under a second: planning blocks the node while it runs."""
        # Planning is synchronous and takes ~0.1-0.6 s per leg on a pond-sized
        # map, so a fast interval starves the executor rather than helping.
        if plan_interval < 1.0:
            import warnings

            warnings.warn(
                f"plan_interval is {plan_interval}s, but planning one mission can take "
                f"several hundred milliseconds per leg and blocks this node while it runs."
            )
        return plan_interval

    def to_planner_config(self) -> PlannerConfig:
        """Translate to the planning backend's own config.

        Returns:
            The equivalent PlannerConfig; max_leg_distance 0 becomes None, which
            makes the planner derive the limit from the map.
        """
        return PlannerConfig(
            margin=self.margin,
            grid_spacing=self.grid_spacing,
            merge_threshold=self.merge_threshold,
            min_leg_distance=self.min_leg_distance,
            max_leg_distance=self.max_leg_distance or None,
            segment_cost=self.segment_cost,
            shore_penalty=self.shore_penalty,
            escape_max_turn=self.escape_max_turn,
        )

    def __str__(self) -> str:
        """The config as indented JSON, for the startup log."""
        return self.model_dump_json(indent=4)


class GraphRoutePlanner(Node):
    """Plans a mission's route across the water, and replans it when it goes stale.

    Every published route starts at the boat's current position and runs through
    the via points still ahead of it. That matters because the follower restarts
    at the first waypoint of whatever route it receives: a replan that began at
    the original start would send the boat back to the beginning of the mission.

    If the parameters are invalid or the map cannot be loaded, the node logs an error and
    stays idle: it subscribes to nothing and publishes nothing.

    Subscribes to:
        **/planning/mission** (Route): Via points to round, in order; a new mission replaces the old
        **/sense/wind** (Wind): Direction the wind blows from (degrees, 0 = north)
        **/sense/boat_info** (BoatInfo): Boat position (metres east/north) and heading (degrees)
        **/sense/collision** (Bool): True while the boat touches land; triggers a replan

    Publishes:
        **/planning/target_route** (Route): Route from the boat; tacking corners are soft. Latched

    Args:
        **kwargs: Passed on to rclpy's Node, e.g. parameter_overrides in tests.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(
            "graph_route_planner", automatically_declare_parameters_from_overrides=True, **kwargs
        )

        # STATE - INIT
        try:
            self.config: Config = self._load_config()
            """The validated parameters."""
            self.get_logger().info(f"Config loaded successfully:\n{self.config}")
        except ValueError as err:
            self.get_logger().error(f"Config validation failed: {err}")
            return

        try:
            self.map: SailMap = self._load_map()
            """The map planned on."""
        except (OSError, ValueError) as err:
            self.get_logger().error(f"Could not load map: {err}")
            return

        # The planner keeps its visibility graph between calls. Building it is
        # ~96% of a plan and depends only on the map and the search settings,
        # both fixed for this node's lifetime — so it happens once, on the first
        # plan, and every later plan reuses it. A wind change re-costs it; a new
        # boat position is attached with a single O(n) pass.
        self.planner: CachedPlanner = CachedPlanner(self.map.water,
                                                    self.config.to_planner_config())
        """Plans each leg; keeps the visibility graph between plans."""

        self.safe_water: BaseGeometry = navigable_area(self.map.water, self.config.margin)
        """The water clear of the shore margin, map-wide.

        The replan check asks how far the boat is outside it, every plan interval.
        """
        self.safe_water_prepared = prep(self.safe_water)
        """safe_water prepared for fast containment tests."""

        self.last_grounding_time: datetime = datetime.min
        """When the simulation last reported the boat touching land.

        A grounding since the last plan means that plan is not working.
        """

        self.boat: Position | None = None
        """The boat's position, ``(east, north)`` in metres, or None before the first message."""
        self.boat_heading: float | None = None
        """The boat's heading in compass degrees, or None before the first message."""
        self.wind_direction: float | None = None
        """The direction the wind blows from, compass degrees, or None before the first message."""

        self.mission: list[Position] = []
        """The via points to round, in order, after moving any out of the shore margin."""
        self.via_index: int = 0
        """Index of the next via point to round; everything before it is done."""
        self.mission_complete: bool = False
        """Whether every via point has been rounded."""

        self.planned_route: list[Position] | None = None
        """The route last published, or None if there is none yet (forces a plan)."""
        self.planned_soft: list[bool] | None = None
        """Which waypoints of planned_route are soft (tacking corners); the rest are via points."""

        self.leg_cache: dict[tuple[Position, Position], list[Position]] = {}
        """Legs between consecutive via points, as last planned: ``(start, goal) -> waypoints``.

        A leg between two fixed via points depends only on the map and the wind, so a local
        replan (the boat strayed) plans just the boat's own leg and reuses these. They are
        replaced whenever the whole route is planned: first plan, new mission, wind shift.
        """
        self.planned_wind: float | None = None
        """The wind the cached legs were planned for, compass degrees."""
        self.last_plan_time: datetime = datetime.min
        """When the node last planned; replans are rate-limited against it."""

        self.route_index: int = 0
        """Index of the route waypoint the boat is steering at.

        Mirrors route_follower's own target_index. Replanning needs it to tell the leg being
        sailed from the ones already behind the boat.
        """

        # LOGGING - TIMER
        self._last_missing_wind_log_time: datetime = datetime.now()
        self._last_missing_boat_log_time: datetime = datetime.now()

        # SUBSCRIBER - INIT
        self.create_subscription(RouteMsg, "/planning/mission", self._on_mission_change, 1)
        self.create_subscription(Wind, "/sense/wind", self._on_wind_change, 1)
        self.create_subscription(BoatInfo, "/sense/boat_info", self._on_boat_info, 1)
        self.create_subscription(Bool, "/sense/collision", self._on_collision, 1)

        # PUBLISHER - INIT
        self._publisher_target_route = self.create_publisher(
            RouteMsg, "/planning/target_route", ROUTE_QOS
        )

        # TIMER for planning
        self._timer = self.create_timer(self.config.plan_interval, self._plan_timer_callback)

    def _load_config(self) -> Config:
        """Read the parameters into a Config; raises ValueError if they are invalid."""
        return Config(
            map_path=self.get_parameter("map_path").value,
            min_tack_angle=self.get_parameter("min_tack_angle").value,
            plan_interval=self.get_parameter("plan_interval").value,
            dist_threshold=self.get_parameter("dist_threshold").value,
            off_course_threshold=self.get_parameter("off_course_threshold").value,
            min_time_between_replanning=self.get_parameter("min_time_between_replanning").value,
            no_go_replan_margin=self.get_parameter("no_go_replan_margin").value,
            margin_replan_depth=self.get_parameter("margin_replan_depth").value,
            **{name: self.get_parameter(name).value
               for name in ("shortcut_min_fraction", "shortcut_min_saving", "wind_shift_replan")
               if self.has_parameter(name)},
            margin=self.get_parameter("margin").value,
            grid_spacing=self.get_parameter("grid_spacing").value,
            merge_threshold=self.get_parameter("merge_threshold").value,
            min_leg_distance=self.get_parameter("min_leg_distance").value,
            max_leg_distance=self.get_parameter("max_leg_distance").value,
            segment_cost=self.get_parameter("segment_cost").value,
            shore_penalty=self.get_parameter("shore_penalty").value,
            escape_max_turn=self.get_parameter("escape_max_turn").value,
            time_between_missing_values_logs=self.get_parameter(
                "time_between_missing_values_logs"
            ).value,
        )

    def _load_map(self) -> SailMap:
        """Load map_path (or DEFAULT_MAP), exactly as the simulation does, and log its size."""
        sail_map = load_map(self.config.map_path or str(DEFAULT_MAP))
        bodies = len(sail_map.components)
        self.get_logger().info(
            f"Loaded map '{sail_map.name}': {len(sail_map.features)} features, "
            f"{bodies} navigable body(ies), {sail_map.water.area:.0f} m² of water"
        )
        if bodies > 1:
            self.get_logger().info(
                f"Map has {bodies} separate bodies of water — the boat and every via "
                f"point must lie in the same one."
            )
        return sail_map

    def _sailing_model(self) -> SailingModel:
        """The boat's sailing model for the wind now blowing."""
        return SailingModel.from_bearing(
            self.wind_direction or 0.0, no_go_deg=self.config.min_tack_angle
        )

    def _throttled_warn(self, message: str, last_logged: datetime) -> datetime:
        """Log a warning at most every `time_between_missing_values_logs` seconds."""
        interval = self.config.time_between_missing_values_logs
        if (datetime.now() - last_logged).total_seconds() > interval:
            self.get_logger().warn(message)
            return datetime.now()
        return last_logged

    # ── subscriptions ─────────────────────────────────────────────────────────

    def _on_wind_change(self, msg: Wind) -> None:
        """Store the wind direction; angles outside [0, 360] are logged and ignored."""
        if not (0 <= msg.angle <= 360):
            self.get_logger().error(
                f"Invalid wind angle: {msg.angle}. Must be between 0 and 360 degrees.")
            return
        self.wind_direction = msg.angle

    def _on_boat_info(self, msg: BoatInfo) -> None:
        """Store the boat's position and heading, and track progress along mission and route."""
        self.boat = (float(msg.x), float(msg.y))
        self.boat_heading = float(msg.heading)
        self._update_progress()
        self._advance_route_index()

    def _on_collision(self, msg: Bool) -> None:
        """Note the time of a grounding; the replan check compares it with the last plan."""
        # Contact flickers on and off while the boat grinds along the shore, so
        # only the latest contact time is kept; the replan check compares it
        # with the last plan.
        if msg.data:
            self.last_grounding_time = datetime.now()

    def _on_mission_change(self, msg: RouteMsg) -> None:
        """Accept a new mission: the via points to round, in order."""
        via = [(float(wp.east), float(wp.north)) for wp in msg.waypoints]

        if not via:
            self.get_logger().error("Mission has no via points — ignoring it.")
            return

        off_water = [p for p in via if self.map.component_for(p) is None]
        if off_water:
            self.get_logger().error(
                f"Mission via points not on water: {off_water} — ignoring mission.")
            return

        # A via point closer to shore than the margin can never be reached by a
        # route that keeps the margin, so it is moved to the nearest point that
        # can. The move is at most the margin, which stays inside dist_threshold
        # for any sensible setting, so the mark still counts as rounded where it
        # was placed. Done once here, not per plan, so it is logged once.
        snapped: list[Position] = []
        for index, point in enumerate(via):
            try:
                moved = snap_to_navigable(self.map.water, point, self.config.margin)
            except NoWaterError as err:
                self.get_logger().error(
                    f"Mission via point {index} {point}: {err} — ignoring mission.")
                return
            if moved != point:
                self.get_logger().warn(
                    f"Mission via point {index} {point} is within the {self.config.margin} m "
                    f"shore margin; moved {math.dist(point, moved):.2f} m to "
                    f"({moved[0]:.2f}, {moved[1]:.2f})"
                )
            snapped.append(moved)
        via = snapped

        self.get_logger().info(f"New mission received: {len(via)} via points {via}")
        self.mission = via
        self.via_index = 0
        self.mission_complete = False
        self.planned_route = None          # forces an immediate plan
        self.leg_cache = {}
        self.route_index = 0
        self.last_plan_time = datetime.min

    # ── mission progress ──────────────────────────────────────────────────────

    def _update_progress(self) -> None:
        """Advance past via points the boat has rounded.

        Uses the same distance threshold as the follower, so the two agree on
        when a via point counts as reached.
        """
        if not self.mission or self.mission_complete or self.boat is None:
            return

        while self.via_index < len(self.mission):
            target = self.mission[self.via_index]
            if Point(self.boat).distance(Point(target)) >= self.config.dist_threshold:
                break
            self.via_index += 1
            self.get_logger().info(
                f"Rounded via point {self.via_index}/{len(self.mission)} {target}"
            )

        if self.via_index >= len(self.mission):
            self.mission_complete = True
            self.get_logger().info("All via points rounded; mission complete.")

    def _advance_route_index(self) -> None:
        """Advance past route waypoints the boat has reached.

        Uses route_follower's threshold so both agree on which leg is being
        sailed. The index only moves forward: a boat blown back past a waypoint
        is off course, which is a reason to replan rather than to rewind.
        """
        route, boat = self.planned_route, self.boat
        if route is None or boat is None:
            return

        while (self.route_index < len(route) - 1
               and Point(boat).distance(Point(route[self.route_index]))
               < self.config.dist_threshold):
            self.route_index += 1

    # ── planning ──────────────────────────────────────────────────────────────

    def _plan_timer_callback(self) -> None:
        """Every plan_interval: plan if there is no route yet, else replan if a trigger fires."""
        if not self.mission or self.mission_complete:
            return

        if self.boat is None:
            self._last_missing_boat_log_time = self._throttled_warn(
                "Mission waiting: no boat position published yet", self._last_missing_boat_log_time
            )
            return

        if self.wind_direction is None:
            self._last_missing_wind_log_time = self._throttled_warn(
                "Mission waiting: no wind published yet", self._last_missing_wind_log_time
            )
            return

        if self.planned_route is None:
            self._plan_and_publish("initial plan")
            return

        # Replanning is rate-limited so a persistent trigger cannot thrash.
        if (datetime.now() - self.last_plan_time) < timedelta(
            seconds=self.config.min_time_between_replanning
        ):
            return

        # A wind shift changes every leg ahead; anything else is local to the
        # boat's own leg, and the legs between later via points stay valid.
        reason = self._wind_shift_reason()
        whole_route = reason is not None
        if reason is None:
            reason = self._replan_reason()
            # A later leg made unsailable cannot be fixed by replanning the
            # boat's own leg.
            whole_route = reason == WIND_MADE_LEG_UNSAILABLE
        if reason is not None:
            self._plan_and_publish(reason, whole_route=whole_route)

    def _wind_shift_reason(self) -> str | None:
        """Replan everything if the wind has moved far from the one the route was planned for.

        The drift triggers notice a wind shift only once a leg becomes
        unsailable. Short of that, every tack ahead is still laid for the old
        wind — sailable, but no longer the quickest way.
        """
        if self.planned_wind is None or self.wind_direction is None:
            return None
        shift = abs((self.wind_direction - self.planned_wind + 180.0) % 360.0 - 180.0)
        if shift < self.config.wind_shift_replan:
            return None
        return (f"wind shifted {shift:.0f}° since the route was planned "
                f"({self.planned_wind:.0f}° -> {self.wind_direction:.0f}°)")

    def _replan_reason(self) -> str | None:
        """Why the current route should be replanned, or None to keep it.

        Five triggers. The first two are about safety and come first:

        a. The boat has run aground since the last plan. Whatever that plan was,
           it is not working. Rate-limited like every trigger, so a boat stuck
           on the shore retries every `min_time_between_replanning` seconds.
        b. The boat is more than `margin_replan_depth` inside the shore margin.
           Legs hug the margin's edge, so leeway on a close-hauled leg carries
           the boat into it long before it is off course by
           `off_course_threshold` — and the hull can reach land before then.
           The depth is hysteresis: without it every brush with the edge would
           replan. It does not fire while the boat is still sailing the first
           leg of a route that itself started in the margin — that leg *is* the
           way out, and replanning it would only restart the maneuver.

        Then the three drift triggers, the cheapest and most specific first:

        1. The boat can no longer sail at the waypoint it is steering at. This
           is the one that catches leeway. The route's own waypoints never move,
           so checking only those can never notice the boat sliding downwind;
           the bearing that goes bad is the live one, from the boat to its
           target. It degrades fastest just as the waypoint is nearly reached,
           because a fixed sideways offset subtends a larger angle the closer
           the boat gets.

           It fires only once the bearing is `no_go_replan_margin` degrees past
           the tack limit. Upwind legs are laid at exactly that limit, so the
           live bearing rides the threshold for the whole beat; without the
           margin every wobble replans, and each replan restarts the follower's
           maneuver, so the boat thrashes instead of sailing.
        2. The boat has strayed too far from the leg it should be on. Measured
           against the *remaining* route only. Measuring against the whole
           polyline silently forgives drift on a course that doubles back near
           itself — this mission ends where it starts, so the last leg would be
           masked by the first.
        3. The wind has shifted enough that a leg still ahead cannot be sailed.
           Legs already behind the boat are irrelevant.
        """
        route, boat = self.planned_route, self.boat
        if route is None or boat is None or len(route) < 2:
            return None

        if self.last_grounding_time > self.last_plan_time:
            return "ran aground"

        depth = self.safe_water.distance(Point(boat))
        if depth > self.config.margin_replan_depth:
            escaping = (not self.safe_water_prepared.covers(Point(route[0]))
                        and self.route_index <= 1)
            if not escaping:
                return (f"{depth:.1f} m inside the {self.config.margin:.1f} m shore margin")

        model = self._sailing_model()
        index = min(self.route_index, len(route) - 1)

        target = route[index]
        replan_below = self.config.min_tack_angle - self.config.no_go_replan_margin
        if Point(boat).distance(Point(target)) >= self.config.dist_threshold:
            angle = math.degrees(model.angle_off_wind(boat, target))
            if angle < replan_below:
                # One decimal: at .0f a bearing of 44.6 prints as "45 deg, past
                # the 45 deg limit", which reads like a contradiction in the log.
                return (f"drifted into the no-go zone: waypoint {index} now bears "
                        f"{angle:.1f}° off the wind, past the {replan_below:.0f}° replan "
                        f"limit ({self.config.min_tack_angle:.0f}° tack limit less "
                        f"{self.config.no_go_replan_margin:.0f}° margin)")

        # The leg being sailed starts at the waypoint before the target.
        remaining = route[max(index - 1, 0):]
        if len(remaining) >= 2:
            drift = LineString(remaining).distance(Point(boat))
            if drift > self.config.off_course_threshold:
                return f"off course by {drift:.1f} m"

        for u, v in zip(remaining, remaining[1:]):
            if not model.heading_is_sailable(u, v):
                return WIND_MADE_LEG_UNSAILABLE

        # Through the class: test stand-ins carry only the attributes they need.
        return GraphRoutePlanner._shortcut_reason(self, model)

    def _shortcut_reason(self, model: SailingModel) -> str | None:
        """Trigger 4: a fresh plan from here reaches the next via point much sooner.

        On a beat the boat rarely stays on the planned zigzag: leeway, a wide
        tack, an early turn put it somewhere else — often already further up
        the course than the tacking corner it is still steering at, which it
        would then sail back to. None of the drift triggers sees that; the boat
        may be close to the route and on a sailable bearing.

        So this compares, in the planner's own cost (sailing time plus
        `segment_cost` per leg), what the current route still costs from where
        the boat is — to its target, then along the route to the next via
        point — with a fresh plan for the same stretch. It replans only if the
        fresh plan saves at least `shortcut_min_saving` and at least
        `shortcut_min_fraction` of the remaining cost. A boat on its line gains
        nothing, and grid-sized differences stay below the threshold, so this
        fires on real detours rather than on noise — and the replan rate limit
        still applies on top.

        Plans one leg, which takes milliseconds once the graph is cached.
        Skipped while the boat is inside the shore margin: getting out of it
        is the margin trigger's job, planned differently.
        """
        route, soft, boat = self.planned_route, getattr(self, "planned_soft", None), self.boat
        if route is None or soft is None or boat is None or len(soft) != len(route):
            return None
        if not self.safe_water_prepared.covers(Point(boat)):
            return None
        index = min(self.route_index, len(route) - 1)
        hard = next((i for i in range(index, len(route)) if not soft[i]), None)
        if hard is None:
            return None
        goal = route[hard]
        if Point(boat).distance(Point(goal)) < self.config.dist_threshold:
            return None

        per_leg = self.config.segment_cost
        remaining = (model.sailing_time(boat, route[index]) + per_leg
                     + sum(model.sailing_time(u, v) + per_leg
                           for u, v in zip(route[index:hard], route[index + 1:hard + 1])))
        try:
            fresh = self.planner.plan(boat, goal, model, heading=self.boat_heading)
        except (NoWaterError, ValueError):
            return None
        if not fresh.found:
            return None
        fresh_cost = fresh.duration + per_leg * (len(fresh.waypoints) - 1)

        saving = remaining - fresh_cost
        if saving < max(self.config.shortcut_min_saving,
                        self.config.shortcut_min_fraction * remaining):
            return None
        return (f"shorter route from here: {fresh_cost:.1f} instead of {remaining:.1f} "
                f"to the next via point")

    def _plan_and_publish(self, reason: str, whole_route: bool = True) -> None:
        """Plan from the boat through the remaining via points, and publish it.

        Args:
            reason: Why, for the log.
            whole_route: Plan every leg afresh. If False, only the boat's own
                leg (to the next via point) is planned, and the legs between
                later via points are reused from the last plan — the right
                thing when the boat strayed but nothing else changed.
        """
        boat = self.boat
        if boat is None:
            return

        # A grounded boat's reference point can sit just over the shoreline,
        # where nothing can be planned. Start from the nearest water instead —
        # centimetres away, so the follower still starts where the boat is.
        try:
            start = snap_to_water(self.map.water, boat)
        except NoWaterError as err:
            self.get_logger().error(f"Cannot plan from {boat}: {err}")
            return
        if start != boat:
            self.get_logger().warn(
                f"Boat is on land at ({boat[0]:.2f}, {boat[1]:.2f}); planning from the "
                f"nearest water, {math.dist(boat, start):.2f} m away"
            )

        # Always start at the boat: the follower restarts at waypoint 0 of any
        # route it receives, so a route starting anywhere else would send it back.
        points: list[Position] = [start] + self.mission[self.via_index:]
        if len(points) < 2:
            return

        model = self._sailing_model()
        if whole_route or not self.leg_cache:
            self.leg_cache = {}
            self.planned_wind = self.wind_direction
            whole_route = True
        planned = self._plan_through(points, model, self.boat_heading)
        self.last_plan_time = datetime.now()

        if planned is None:
            return

        route, is_soft, reused = planned
        self.planned_route = route
        self.planned_soft = is_soft
        self.route_index = 0
        self._publish_route(route, is_soft)
        scope = ("whole route" if whole_route
                 else f"own leg only, {reused} later leg(s) kept")
        self.get_logger().info(
            f"Published route ({reason}): {len(points) - 1} via point(s) ahead expanded to "
            f"{len(route)} waypoints, {scope}, wind from {self.wind_direction:.0f}°, "
            f"tack limit {self.config.min_tack_angle:.0f}°"
        )

    def _plan_through(self, points: list[Position], model: SailingModel,
                      heading: float | None = None
                      ) -> tuple[list[Position], list[bool], int] | None:
        """Plan the water between each consecutive pair of points.

        Args:
            points: Positions to visit in order, starting at the boat.
            model: The boat's sailing model for the current wind.
            heading: The boat's heading, compass degrees. Only the first leg
                starts where the boat is, so only that leg uses it — it limits
                the way out of the shore margin to turns the boat can make.

        Legs between two via points are taken from `leg_cache` when it has
        them, and stored there when planned; the first leg starts at the boat
        and is always planned.

        Returns:
            ``(route, is_soft, reused)``: the route and its softness flags, of
            equal length, and how many legs came from the cache. None if any
            leg could not be planned. A waypoint is soft when the search invented it to
            get somewhere — a tacking corner — and hard when it is a mission via
            point that must actually be rounded. The follower needs the
            difference: it may cut the corners, but not the course.
        """
        route: list[Position] = []
        is_soft: list[bool] = []
        reused = 0

        for index, (start, goal) in enumerate(zip(points, points[1:])):
            cached = self.leg_cache.get((start, goal)) if index > 0 else None
            if cached is not None:
                # Soft everywhere but the via point at its end, as below.
                added = cached[1:]
                route.extend(added)
                is_soft.extend([True] * len(added))
                if added:
                    is_soft[-1] = False
                reused += 1
                continue
            try:
                leg = self.planner.plan(start, goal, model,
                                        heading=heading if index == 0 else None)
            except NoWaterError as err:
                self.get_logger().error(
                    f"Leg {index} ({start} -> {goal}) cannot be planned: {err}")
                return None
            except ValueError as err:
                self.get_logger().error(f"Invalid planner configuration: {err}")
                return None

            if not leg.found:
                self.get_logger().error(
                    f"Leg {index} ({start} -> {goal}): no route found — try a smaller margin."
                )
                return None

            self.get_logger().info(
                f"  leg {index}: {start} -> {goal} = {len(leg.waypoints)} waypoints, "
                f"{leg.duration:.1f} time units"
            )
            # Drop the leg's first point: it is the previous leg's last.
            added = leg.waypoints if not route else leg.waypoints[1:]
            route.extend(added)
            # Everything the search produced is soft, except this leg's goal,
            # which is the via point the leg was planned to reach. The boat's own
            # starting position stays soft: it is where the route begins, not
            # somewhere it has to go.
            is_soft.extend([True] * len(added))
            if added:
                is_soft[-1] = False
            if index > 0:
                self.leg_cache[(start, goal)] = list(leg.waypoints)

        return route, is_soft, reused

    def _publish_route(self, waypoints: list[Position], is_soft: list[bool]) -> None:
        """Publish the route on /planning/target_route, each waypoint with its is_soft flag."""
        route_msg = RouteMsg()
        for (east, north), soft in zip(waypoints, is_soft):
            route_msg.waypoints.append(LocationMsg(east=east, north=north, is_soft=soft))
        self._publisher_target_route.publish(route_msg)


def main(args: list[str] | None = None) -> None:
    """Entry point: run the node until Ctrl+C or a shutdown, then clean up."""
    rclpy.init(args=args)

    node = GraphRoutePlanner()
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
