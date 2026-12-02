"""sim_bridge_node: a protocol simulator (the Unity game, or any other) in place of simulation_node.

    ros2 launch launch/launch_graph.py sim:=unity scenario:=scenarios/unity_sprint.yaml
    ros2 run sim_bridge sim_bridge_node --ros-args -p scenario:=scenarios/unity_sprint.yaml

It speaks docs/sim_protocol.md to the simulator at `url` and the
simulation node's topics to the stack, so the planner, follower and controller
run unchanged:

    publishes   /sense/boat_info, /sense/heading, /sense/wind, /sense/collision, /clock
    subscribes  /control/rudder, /control/sail, /env/reset_simulation

It loads `scenario` (a scenario file, sent inline, or a name the simulator
knows) and steps it in lockstep: every `step` simulated seconds it sends the
latest rudder and sail and publishes what the simulator observed. It owns the
ROS clock as the MuJoCo node does with publish_clock, pacing the steps at
`realtime_factor` times the wall clock; the other nodes run with use_sim_time.

With `publish_mission` it also sends the scenario's wind on /env/wind and its
waypoints on /planning/mission, every few seconds until the planner answers on
/planning/target_route, and keeps the simulator still until then: building
the planner's graph takes tens of wall seconds, which the boat would otherwise
spend waiting on the water. The ROS clock runs on meanwhile (the planner's
timers need it), so /clock is the simulator's time plus that wait. Until the start gun the boat is held (rudder
centred, sail eased) whatever the stack commands: it has no start logic yet
(roadmap step 6).

Not available here: /env/create (the scenario is a parameter) and /env/wind
changes (the simulator's wind comes from the scenario).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from boat_msgs.msg import BoatInfo, Heading, Location, Route, RudderAngle, SailAngle, Wind
from builtin_interfaces.msg import Time
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Bool

from sim_bridge.physics import ProtocolPhysics, opponent_start

#: Seconds between repeats of the mission until the planner publishes a route.
MISSION_REPEAT = 2.0

#: The planner's route topic is latched (graph_route_planner ROUTE_QOS).
ROUTE_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL)


def _resolve_scenario(spec: str):
    """A scenario parameter: a YAML path (sent inline) or a simulator's own scenario name."""
    path = Path(spec)
    if path.suffix in (".yaml", ".yml") or path.is_file():
        return path
    try:
        from sim_protocol.scenario import resolve_scenario
        return resolve_scenario(spec)            # a name in scenarios/
    except Exception:
        return spec                              # a name the simulator knows ("sprint")


class SimBridge(Node):

    def __init__(self):
        super().__init__("sim_bridge_node")
        p = self.declare_parameter
        p("url", "ws://127.0.0.1:8765")
        p("scenario", "")
        p("boat", "boat")
        p("step", 0.04)
        p("realtime_factor", 1.0)
        p("seed", 0)
        p("wave_height", -1.0)            # < 0: the scenario's own
        p("hazards", False)
        p("opponent", False)              # the simulator's bot as a second boat
        p("wind_source", "boat")          # "boat" (wind at the boat) or "mean"
        p("publish_clock", True)
        p("publish_mission", True)
        get = lambda name: self.get_parameter(name).value  # noqa: E731

        scenario = get("scenario")
        if not scenario:
            raise ValueError("sim_bridge_node needs the scenario parameter")
        self.scenario_spec = _resolve_scenario(scenario)
        others = None
        if get("opponent"):
            if isinstance(self.scenario_spec, Path):
                from sim_protocol.scenario import load_scenario
                others = [opponent_start(load_scenario(str(self.scenario_spec)))]
            else:
                others = [{"id": "bot", "controller": "builtin"}]   # the simulator's own scenario has slots
        options = {"hazards": bool(get("hazards"))}
        if get("wave_height") >= 0:
            options["wave_height"] = float(get("wave_height"))
        self.physics = ProtocolPhysics(
            self.scenario_spec, url=get("url"), boat=get("boat"), step=float(get("step")),
            seed=int(get("seed")), options=options,
            others=others,
            wind_source=get("wind_source"))
        hello = self.physics.client.hello
        loaded = self.physics.loaded
        self.get_logger().info(
            f"{hello.simulator} {hello.simulator_version} at {get('url')}: scenario {loaded.scenario} "
            f"on map {loaded.map}, boat {self.physics.boat}, step {self.physics.timestep:g} s"
            + (f", gun at {loaded.start_time:g} s" if loaded.start_time is not None else ""))

        self.create_subscription(RudderAngle, "/control/rudder", lambda m: self.physics.set_rudder(m.angle), 1)
        self.create_subscription(SailAngle, "/control/sail", lambda m: self.physics.set_sail_angle(m.sail_angle), 1)
        self.create_subscription(Bool, "/env/reset_simulation", self._on_reset, 1)
        self.create_subscription(Wind, "/env/wind", self._on_wind, 1)
        self.heading_pub = self.create_publisher(Heading, "/sense/heading", 1)
        self.wind_pub = self.create_publisher(Wind, "/sense/wind", 1)
        self.boat_info_pub = self.create_publisher(BoatInfo, "/sense/boat_info", 1)
        self.collision_pub = self.create_publisher(Bool, "/sense/collision", 1)
        self.clock_pub = self.create_publisher(Clock, "/clock", 10) if get("publish_clock") else None

        self.mission = None
        if get("publish_mission"):
            self.mission = self._mission()
            self.mission_pub = self.create_publisher(Route, "/planning/mission", 1)
            self.env_wind_pub = self.create_publisher(Wind, "/env/wind", 1)
            self.route_seen = False
            self.create_subscription(Route, "/planning/target_route", self._on_route, ROUTE_QOS)
            self.next_mission = 0.0

        self.seed = int(get("seed"))
        self.realtime_factor = float(get("realtime_factor"))
        self.wall_start = time.monotonic()
        self.sim_start = self.physics.time
        self.clock_offset = 0.0           # s the ROS clock is ahead of the simulator (waiting for a route)
        self.last_wait = self.wall_start
        self._publish()
        # The node itself keeps the wall clock: it is what paces simulated time.
        self.timer = self.create_timer(self.physics.timestep / self.realtime_factor / 2, self._tick)

    def _mission(self) -> Route | None:
        if not isinstance(self.scenario_spec, Path):
            self.get_logger().warn("publish_mission: the scenario is the simulator's own, "
                                   "so its waypoints are unknown here; send /planning/mission yourself")
            return None
        from sim_protocol.scenario import load_scenario
        scenario = load_scenario(str(self.scenario_spec))
        self.mission_wind = Wind(angle=float(scenario.wind_direction), speed=float(scenario.wind_speed))
        return Route(waypoints=[Location(east=float(e), north=float(n)) for e, n in scenario.waypoints])

    # ── stepping ────────────────────────────────────────────────────────────

    def _tick(self) -> None:
        if self.mission is not None and not self.route_seen:
            # wait for the first route with the world frozen; keep the planner fed
            now = time.monotonic()
            if now - self.last_wait > 0.5:      # a pause between waits (reset): do not count it
                self.last_wait = now
            if now >= self.next_mission:
                self.next_mission = now + MISSION_REPEAT
                self._publish()
                self.env_wind_pub.publish(self.mission_wind)
                self.mission_pub.publish(self.mission)
                self.get_logger().info(f"t={self.physics.time:.1f} s: sent the mission "
                                       f"({len(self.mission.waypoints)} waypoints); waiting for a route")
            # the ROS clock runs on while the simulator waits
            self.clock_offset += (now - self.last_wait) * self.realtime_factor
            self.last_wait = now
            self._publish_clock()
            self.wall_start, self.sim_start = now, self.physics.time
            return
        # step while simulated time is behind realtime_factor x the wall clock
        target = self.sim_start + (time.monotonic() - self.wall_start) * self.realtime_factor
        if self.physics.time + self.physics.timestep > target:
            return
        self.physics.step()
        for event in self.physics.observation.events:
            if event.boat in (None, self.physics.boat) and event.kind not in ("collision",):
                self.get_logger().info(f"t={event.time:.1f} s: {event.kind}"
                                       + (f" element {event.element}" if event.element is not None else ""))
        self._publish()

    def _publish_clock(self) -> None:
        if self.clock_pub is not None:
            t = self.physics.time + self.clock_offset
            self.clock_pub.publish(Clock(clock=Time(sec=int(t), nanosec=int((t - int(t)) * 1e9))))

    def _publish(self) -> None:
        s = self.physics.get_status()
        self._publish_clock()
        self.heading_pub.publish(Heading(heading=float(s["heading"])))
        self.wind_pub.publish(Wind(angle=float(s["wind_dir"]), speed=float(s["wind_speed"])))
        self.boat_info_pub.publish(BoatInfo(
            x=float(s["x"]), y=float(s["y"]),
            velocity_x=float(s["vel_x"]), velocity_y=float(s["vel_y"]),
            velocity_magnitude=float(s["speed"]), yaw_rate=float(s["yaw_rate"]),
            heading=float(s["heading"]), rudder_angle=float(s["rudder"]),
            sail_angle=float(s["sail_angle"])))
        self.collision_pub.publish(Bool(data=bool(s["collision"])))

    def _on_route(self, msg: Route) -> None:
        if msg.waypoints and not self.route_seen:
            self.route_seen = True
            self.get_logger().info(f"t={self.physics.time:.1f} s: the planner has a route; sailing")

    def _on_reset(self, msg: Bool) -> None:
        if not msg.data:
            return
        self.physics.observation = self.physics.client.reset(self.seed)
        self.wall_start, self.sim_start = time.monotonic(), self.physics.time
        if self.mission is not None:
            self.route_seen, self.next_mission = False, 0.0
            self.last_wait = time.monotonic()
        self.get_logger().info("reset")

    def _on_wind(self, msg: Wind) -> None:
        pass   # the protocol has no wind change mid-run; the scenario sets it (and our own echo lands here)

    def destroy_node(self):
        self.physics.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = SimBridge()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as err:   # e.g. no simulator listening: say so plainly
        print(f"sim_bridge_node: {err}", file=sys.stderr)
        raise
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
