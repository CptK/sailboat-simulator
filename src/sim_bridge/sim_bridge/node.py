"""sim_bridge_node: a protocol simulator (the Unity game, or any other) in place of simulation_node.

    ros2 launch launch/launch_graph.py sim:=unity scenario:=scenarios/unity_sprint.yaml
    ros2 run sim_bridge sim_bridge_node --ros-args -p scenario:=scenarios/unity_sprint.yaml

It speaks docs/sim_protocol.md to the simulator at `url` and the
simulation node's topics to the stack, so the planner, follower and controller
run unchanged:

    publishes   /sense/boat_info, /sense/heading, /sense/wind, /sense/collision, /sense/depth,
                /sense/race, /sense/camera/<camera>, /chart/<item>, /mission/instruction, /clock
    subscribes  /control/rudder, /control/sail, /env/reset_simulation

Which /sense, /chart and /mission topics exist follows the scenario's sensor
profile (its `sensors`, `chart`, `instruction`; sim_protocol.sensors), or the
`sensors` parameter: a policy node sees only what the profile allows. Without
either, the profile is full: every topic but the camera. The bridge itself
holds the full state; the judging (race rules) stays in the simulator.

| topic | type | published with |
|---|---|---|
| /sense/boat_info | BoatInfo | gps, compass and speed (rudder and sail: rig, else NaN) |
| /sense/heading | Heading | compass |
| /sense/wind | Wind | wind (the true wind at the boat) |
| /sense/collision | Bool | contact (aground) |
| /sense/depth | Float32 | depth (NaN where the simulator has none) |
| /sense/race | String, JSON | race: race_clock and the boat's race state, every step |
| /sense/camera/<camera> | sensor_msgs/Image rgb8 | camera.<camera>, at camera_rate (simulated Hz) |
| /chart/land, /chart/marks, /chart/buoys, /chart/hazards | String, JSON, latched | the chart item |
| /mission/instruction | String, latched | an instruction |
| /planning/mission, /env/wind | Route, Wind | chart marks (the waypoints sail the course) |

With `autopilot` (the default) /sense/boat_info and /sense/wind are published
whatever the profile says: they are controller_node's inputs, so a policy
without instruments (vla) can still steer by /planning/desired_heading. A
policy node under such a profile must not read them; the profile says what a
policy may use (sim_bridge.topics), and scripts/check_policy_topics.py checks
a running node against it. Set autopilot false when the policy steers
/control/* itself.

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

import json
import math
import sys
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from boat_msgs.msg import BoatInfo, Heading, Location, Route, RudderAngle, SailAngle, Wind
from builtin_interfaces.msg import Time
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float32, String

from sim_protocol.sensors import CHART, SensorProfile, chart

from sim_bridge.physics import ProtocolPhysics, opponent_start
from sim_bridge.topics import AUTOPILOT_INPUTS, published_topics, sense_topics

#: Seconds between repeats of the mission until the planner publishes a route.
MISSION_REPEAT = 2.0

#: The planner's route topic is latched (graph_route_planner ROUTE_QOS).
ROUTE_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL)
#: Chart and instruction: latched, so a node that starts later still gets them.
LATCHED = ROUTE_QOS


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
        p("sensors", "")                  # "": the scenario's profile; else a preset or "gps,compass,..."
        p("instruction", "")              # "": the scenario's
        p("camera_rate", 2.0)             # Hz of simulated time: images cost a render each
        p("camera_width", 224)
        p("camera_height", 224)
        p("autopilot", True)              # controller_node runs: publish its inputs whatever the profile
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
        profile = self.physics.client.sensor_profile
        if get("sensors"):
            profile = SensorProfile.from_spec(get("sensors"), profile.instruction)
        if get("instruction"):
            profile = profile.with_instruction(get("instruction"))
        self.profile = profile
        self.get_logger().info(f"sensor profile {profile.describe()}"
                               + (f'; instruction "{profile.instruction}"' if profile.instruction else ""))

        self.create_subscription(RudderAngle, "/control/rudder", lambda m: self.physics.set_rudder(m.angle), 1)
        self.create_subscription(SailAngle, "/control/sail", lambda m: self.physics.set_sail_angle(m.sail_angle), 1)
        self.create_subscription(Bool, "/env/reset_simulation", self._on_reset, 1)
        self.create_subscription(Wind, "/env/wind", self._on_wind, 1)
        has = profile.has
        topics = published_topics(profile, autopilot=bool(get("autopilot")))   # sim_bridge.topics: one table
        hidden = sorted(set(AUTOPILOT_INPUTS) & topics - sense_topics(profile))
        if hidden:
            self.get_logger().info(f"autopilot: publishing {', '.join(hidden)} for controller_node; "
                                   "not part of the profile, a policy must not read them")

        def pub(msg_type, topic):
            return self.create_publisher(msg_type, topic, 1) if topic in topics else None
        self.heading_pub = pub(Heading, "/sense/heading")
        self.wind_pub = pub(Wind, "/sense/wind")
        self.boat_info_pub = pub(BoatInfo, "/sense/boat_info")
        self.collision_pub = pub(Bool, "/sense/collision")
        self.depth_pub = pub(Float32, "/sense/depth")
        self.race_pub = pub(String, "/sense/race")
        self.clock_pub = self.create_publisher(Clock, "/clock", 10) if get("publish_clock") else None

        # cameras: rendered every 1 / camera_rate simulated seconds (a render costs wall time)
        self.camera_pubs = {}
        self.camera_size = (int(get("camera_width")), int(get("camera_height")))
        self.camera_period = 1.0 / float(get("camera_rate")) if get("camera_rate") > 0 else math.inf
        self.next_image = 0.0
        for cam in profile.cameras:
            if cam in hello.cameras:
                self.camera_pubs[cam] = self.create_publisher(Image, f"/sense/camera/{cam}", 1)
            else:
                self.get_logger().warn(f"the profile has camera.{cam}, but the simulator renders "
                                       f"{hello.cameras or 'no images (headless)'}: no /sense/camera/{cam}")

        # what is known beforehand: latched, once
        known = chart(loaded, profile, self.physics.boat)
        for item in profile.chart:
            msg = String(data=json.dumps({k: known.get(k) for k in CHART[item]}))
            self._latched(f"/chart/{item}", msg)
        if profile.instruction:
            self._latched("/mission/instruction", String(data=profile.instruction))

        self.mission = None
        if get("publish_mission") and not has("chart.marks"):
            self.get_logger().info("publish_mission: the chart has no marks, so no mission is sent "
                                   "(a policy of the profile decides where to go)")
        elif get("publish_mission"):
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

    def _latched(self, topic: str, msg: String) -> None:
        publisher = self.create_publisher(String, topic, LATCHED)
        publisher.publish(msg)
        setattr(self, "_pub_" + topic.strip("/").replace("/", "_"), publisher)   # keep it alive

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
        if self.camera_pubs and self.physics.time + 1e-9 >= self.next_image:
            self.next_image = max(self.next_image + self.camera_period, self.physics.time)
            self._publish_images()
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
        wind = Wind(angle=float(s["wind_dir"]), speed=float(s["wind_speed"]))
        rig = self.profile.has("rig")
        info = BoatInfo(
            x=float(s["x"]), y=float(s["y"]),
            velocity_x=float(s["vel_x"]), velocity_y=float(s["vel_y"]),
            velocity_magnitude=float(s["speed"]), yaw_rate=float(s["yaw_rate"]),
            heading=float(s["heading"]), rudder_angle=float(s["rudder"]),
            sail_angle=float(s["sail_angle"]))
        if self.heading_pub is not None:
            self.heading_pub.publish(Heading(heading=float(s["heading"])))
        if self.wind_pub is not None:
            self.wind_pub.publish(wind)
        if self.boat_info_pub is not None:
            if not rig:
                info.rudder_angle = info.sail_angle = math.nan
            self.boat_info_pub.publish(info)
        if self.collision_pub is not None:
            self.collision_pub.publish(Bool(data=bool(s["collision"])))
        state = self.physics.state
        if self.depth_pub is not None:
            self.depth_pub.publish(Float32(data=float(state.depth) if state.depth is not None else math.nan))
        if self.race_pub is not None:
            race = state.race.model_dump(mode="json") if state.race is not None else None
            self.race_pub.publish(String(data=json.dumps({"time": self.physics.time,
                                                          "race_clock": self.physics.observation.race_clock,
                                                          "race": race})))

    def _publish_images(self) -> None:
        from sim_protocol import image_array

        t = self.physics.time + self.clock_offset
        w, h = self.camera_size
        for cam, publisher in self.camera_pubs.items():
            pixels = image_array(self.physics.client.render(self.physics.boat, cam, w, h, "jpeg"))
            msg = Image(height=pixels.shape[0], width=pixels.shape[1], encoding="rgb8", is_bigendian=0,
                        step=pixels.shape[1] * 3, data=pixels.tobytes())
            msg.header.stamp = Time(sec=int(t), nanosec=int((t - int(t)) * 1e9))
            msg.header.frame_id = f"camera_{cam}"
            publisher.publish(msg)

    def _on_route(self, msg: Route) -> None:
        if msg.waypoints and not self.route_seen:
            self.route_seen = True
            self.get_logger().info(f"t={self.physics.time:.1f} s: the planner has a route; sailing")

    def _on_reset(self, msg: Bool) -> None:
        if not msg.data:
            return
        self.physics.observation = self.physics.client.reset(self.seed)
        self.wall_start, self.sim_start = time.monotonic(), self.physics.time
        self.next_image = 0.0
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
