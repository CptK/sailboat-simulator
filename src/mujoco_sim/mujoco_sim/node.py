"""The ROS node that runs the MuJoCo simulation: it applies the commands and reports the boat.

This is the bottom of the stack, the stand-in for a real boat. It takes the controller's rudder
and sail commands, moves the simulated boat (mujoco_sim.sailboat_simulation), and publishes
what sensors would report: position, velocity, heading, the wind and whether the boat touches
land. It also draws the course, live in a window or into a video.

    /control/rudder           ─┐                     ┌─> /sense/boat_info, /sense/heading
    /control/sail             ─┤                     ├─> /sense/wind
    /env/create, /env/wind    ─┼─> mujoco_sim_node ──┼─> /sense/collision
    /planning/current_route   ─┤                     └─> /clock (with publish_clock)
    /planning/desired_heading ─┘

The same topics are served by protocol_bridge_node for a simulator outside ROS (such as Unity); a
stack runs with one of the two.

## Running it

scripts/sim/run_simulation.py and scripts/sim/run_simulation_graph.py start it with the rest of the
stack (launch/launch.py, launch/launch_graph.py) and publish the scenario on /env/create; the
graph one also keeps each run's recording and video in runs/. On its own:

    ros2 launch mujoco_sim mujoco_sim.launch.py render_mode:=viewer
    ros2 launch mujoco_sim mujoco_sim.launch.py map_path:=landgraben render_mode:=none

Until the first /env/create the boat is at the origin of open water, with the wind at 6 m/s
from 45°. The map's land, buoys, the boat's start and the wind arrive with /env/create, which
builds a new simulation each time. /env/reset_simulation puts the boat back at that start.

## Each tick

A 60 Hz timer:

1. advances the physics by the wall-clock time since the last tick, times realtime_factor (or by
   one video frame; see Simulated time below), in steps of 5 ms;
2. publishes /clock, the boat's state, the wind and the collision state;
3. renders, as render_mode says.

Commands are applied as they arrive, from the next physics step on. The rudder and the sheet move
towards them at a limited rate (30°/s and 9°/s).

## Rendering

render_mode chooses what is drawn:

- `"video"` (the default): a chase camera, with the onboard camera and a minimap as insets, is
  rendered into video_output while the boat sails. Slow without a GPU (about 80 ms a frame).
- `"record"`: nothing is drawn while sailing. Every 1/record_rate simulated seconds the node
  records what a frame would show (mujoco_sim.recording) and saves it to recording_output on
  shutdown; render_video renders the video afterwards, in parallel and at any speedup.
  scripts/sim/run_simulation_graph.py uses this.
- `"viewer"`: MuJoCo's interactive window, following the boat.
- `"none"`: nothing; the fastest.

The route (/planning/current_route) and the desired heading are drawn on the water, and
"Collision detected" while the boat touches land.

## Simulated time

With publish_clock false, physics follows the wall clock (real time,
or realtime_factor times it).

With publish_clock true, this node is the ROS clock: it publishes the
simulated time on /clock, and the other nodes are expected to run with
use_sim_time. While recording video it then steps physics in lockstep
with the frames: every frame advances video_speedup / video_fps
seconds of simulated time, however long that frame takes to render.
The video therefore plays at a constant speed (real speed at
video_speedup 1), and the run simply takes as long as rendering needs.
Without video it follows the wall clock, as with publish_clock false.

## Shutting down

On Ctrl+C the node finishes the video file or saves the recording. Further interrupts are
ignored meanwhile, so a second Ctrl+C does not leave a broken file.

Messages carry compass degrees, metres and m/s (see the Conventions page).
"""

import signal
import time
from dataclasses import replace

import mujoco
import mujoco.viewer
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.publisher import Publisher
from rclpy.timer import Timer
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from boat_msgs.msg import (
    BoatInfo, EnvironmentCreation, Heading, Route, RudderAngle, SailAngle, Wind,
)
from builtin_interfaces.msg import Time
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Bool

from mujoco_sim.minimap import Minimap
from mujoco_sim.recording import Recording, Scene
from mujoco_sim.sailboat_simulation import SailboatSimulation
from mujoco_sim.video_overlay import COLLISION_TEXT, draw_label, inset_size, picture_in_picture


class SimulationNode(Node):
    """Runs the simulation, publishes the boat's state and draws the course.

    Parameters are set at launch (mujoco_sim.launch.py passes the ones it declares as arguments);
    the node has no parameters file. A video_speedup, realtime_factor or record_rate of 0 or less
    is refused at startup.

    Subscribes to:
        **/control/rudder** (RudderAngle): Rudder command, degrees [-45, 45]; + turns to starboard
        **/control/sail** (SailAngle): How far the boom may swing out, degrees [0, 90]
        **/env/wind** (Wind): Changes the wind: compass degrees it blows from, m/s
        **/env/reset_simulation** (Bool): True puts the boat back at its start, at rest
        **/env/create** (EnvironmentCreation): A new environment: buoys, boat start, wind
        **/planning/desired_heading** (Heading): Drawn as a green line from the boat
        **/planning/current_route** (Route): Drawn on the water and in the minimap
        **/planning/route_completed** (Bool): True clears the route drawn

    Publishes:
        **/sense/boat_info** (BoatInfo): Position, velocity, heading, yaw rate, rudder and sail
        **/sense/heading** (Heading): The boat's compass heading, degrees [0, 360)
        **/sense/wind** (Wind): The true wind: compass degrees it blows from, m/s
        **/sense/collision** (Bool): True while the boat touches land
        **/clock** (Clock): Simulated time, only with publish_clock
    """

    def __init__(self) -> None:
        super().__init__('mujoco_sim_node')

        # "video" (render while sailing), "record" (render afterwards with render_video),
        # "viewer" (MuJoCo's window) or "none"
        self.declare_parameter('render_mode', 'video')
        # Where render_mode "record" saves the recording on shutdown
        self.declare_parameter('recording_output', 'simulation_recording.npz')
        # Frames recorded per simulated second, with render_mode "record"
        self.declare_parameter('record_rate', 30.0)
        # Simulated seconds per wall-clock second, while physics follows the wall clock
        self.declare_parameter('realtime_factor', 1.0)
        # Where render_mode "video" writes the video
        self.declare_parameter('video_output', 'simulation.mp4')
        # Video frames per second (also the default for rendering a recording)
        self.declare_parameter('video_fps', 30)
        # Video width in pixels
        self.declare_parameter('video_width', 1280)
        # Video height in pixels
        self.declare_parameter('video_height', 720)
        # Width of the onboard camera's inset (bottom right), a fraction of the video's; 0 hides it
        self.declare_parameter('onboard_inset_scale', 0.22)
        # Width of the minimap inset (bottom left) as a fraction of the video's; 0 hides it
        self.declare_parameter('minimap_inset_scale', 0.22)
        # Metres the minimap shows around the boat, following it; a map no wider is shown whole,
        # and 0 always shows the whole map
        self.declare_parameter('minimap_view_size', 300.0)
        # Map whose land is drawn on the water and collided with: a name from
        # maps/catalog.yaml, a KML file in maps/, or a path. Empty means open
        # water, which is what launch.py wants; only the graph planner has a map.
        self.declare_parameter('map_path', '')
        # Publish simulated time on /clock and, with render_mode "video", step physics one frame at
        # a time (see Simulated time in the module docstring)
        self.declare_parameter('publish_clock', False)
        # Simulated seconds per second of video with publish_clock: 2.0 is a 2x timelapse that
        # also renders half as many frames
        self.declare_parameter('video_speedup', 1.0)

        self.render_mode: str = self.get_parameter('render_mode').value
        """The render_mode parameter."""
        self.video_output: str = self.get_parameter('video_output').value
        """The video_output parameter."""
        self.video_fps: int = self.get_parameter('video_fps').value
        """The video_fps parameter."""
        self.video_width: int = self.get_parameter('video_width').value
        """The video_width parameter."""
        self.video_height: int = self.get_parameter('video_height').value
        """The video_height parameter."""
        self.onboard_inset_scale: float = float(self.get_parameter('onboard_inset_scale').value)
        """The onboard_inset_scale parameter."""
        self.minimap_inset_scale: float = float(self.get_parameter('minimap_inset_scale').value)
        """The minimap_inset_scale parameter."""
        self.minimap_view_size: float = float(self.get_parameter('minimap_view_size').value)
        """The minimap_view_size parameter."""
        self.map_water: BaseGeometry | None = None
        """The map's navigable water, for the minimap; None for open water."""
        self.minimap: Minimap | None = None
        """The minimap, with render_mode "video" and a minimap inset, from the first /env/create."""
        self.map_path: str = self.get_parameter('map_path').value
        """The map_path parameter."""
        self.publish_clock: bool = bool(self.get_parameter('publish_clock').value)
        """The publish_clock parameter."""
        self.video_speedup: float = float(self.get_parameter('video_speedup').value)
        """The video_speedup parameter."""
        if self.video_speedup <= 0:
            raise ValueError(f'video_speedup must be positive, got {self.video_speedup}')
        self.realtime_factor: float = float(self.get_parameter('realtime_factor').value)
        """The realtime_factor parameter."""
        if self.realtime_factor <= 0:
            raise ValueError(f'realtime_factor must be positive, got {self.realtime_factor}')
        self.recording_output: str = self.get_parameter('recording_output').value
        """The recording_output parameter."""
        self.record_rate: float = float(self.get_parameter('record_rate').value)
        """The record_rate parameter."""
        if self.record_rate <= 0:
            raise ValueError(f'record_rate must be positive, got {self.record_rate}')
        self.obstacles: list[Polygon] = self._load_obstacles()
        """The map's land, built into every new environment; empty for open water."""

        self.sim: SailboatSimulation = SailboatSimulation(wind_speed=6.0)
        """The simulation; replaced by a new one on every /env/create."""
        self.scene: Scene = Scene(buoys=[], boat_east=0.0, boat_north=0.0,
                                  wind_direction=45.0, wind_speed=6.0)
        """The last /env/create (open water at the origin before the first): where
        /env/reset_simulation puts the boat back."""
        self.environment_created: bool = False
        """Whether an /env/create has arrived."""

        self.video_writer = None
        """The imageio writer of render_mode "video"; None if there is none or it failed."""

        # Subscribe to control topics with only one buffered message
        self.create_subscription(RudderAngle, '/control/rudder', self._on_rudder_control, 1)
        self.create_subscription(SailAngle, '/control/sail', self._on_sail_control, 1)
        self.create_subscription(Wind, '/env/wind', self._on_wind_update, 1)
        self.create_subscription(Bool, '/env/reset_simulation', self._on_reset_simulation, 1)
        self.create_subscription(EnvironmentCreation, '/env/create', self._on_create_environment, 1)
        self.create_subscription(Heading, '/planning/desired_heading', self._on_desired_heading, 1)
        self.create_subscription(Route, '/planning/current_route', self._on_current_route, 1)
        self.create_subscription(Bool, '/planning/route_completed', self._on_route_completed, 1)

        # Publish boat information
        self.heading_publisher: Publisher = self.create_publisher(Heading, '/sense/heading', 1)
        """Publishes the boat's compass heading."""
        self.wind_publisher: Publisher = self.create_publisher(Wind, '/sense/wind', 1)
        """Publishes the true wind."""
        self.boat_info_publisher: Publisher = self.create_publisher(
            BoatInfo, '/sense/boat_info', 1)
        """Publishes the boat's state."""
        self.collision_publisher: Publisher = self.create_publisher(Bool, '/sense/collision', 1)
        """Publishes True while the boat is touching land (it cannot sail through it)."""
        self.was_colliding: bool = False
        """The collision state of the last tick, to log only changes."""

        # Track time for physics stepping. The wall clock is read with
        # time.monotonic(), not this node's ROS clock: with publish_clock this
        # node *is* the ROS clock, and must not wait on itself.
        self.last_wall_time: float = time.monotonic()
        """time.monotonic() at the last tick."""
        self.physics_dt: float = self.sim.model.opt.timestep
        """The physics timestep in seconds (5 ms)."""
        self.pending_time: float = 0.0
        """Time owed to physics that is less than one timestep, carried over to the next tick so
        that no simulated time is lost to rounding."""
        self.sim_time: float = 0.0
        """Simulated seconds since start, published on /clock.

        Kept here rather than read from the MuJoCo model, which is rebuilt (and its time reset to
        0) by /env/create; the ROS clock must never run backwards.
        """
        self.clock_publisher: Publisher | None = (
            self.create_publisher(Clock, '/clock', 10) if self.publish_clock else None)
        """Publishes sim_time on /clock; None without publish_clock."""
        self._publish_clock()

        self.recording: Recording | None = None
        """What render_mode "record" records; segments start with /env/create. None otherwise."""
        self.next_record_time: float = 0.0
        """The simulated time at which the next frame is recorded."""
        if self.render_mode == 'record':
            self.recording = Recording(
                map_path=self.map_path,
                rate=self.record_rate,
                render={
                    'fps': self.video_fps,
                    'width': self.video_width,
                    'height': self.video_height,
                    'onboard_inset_scale': self.onboard_inset_scale,
                    'minimap_inset_scale': self.minimap_inset_scale,
                    'minimap_view_size': self.minimap_view_size,
                },
            )
            self.get_logger().info(
                f'Recording at {self.record_rate:g} frames per simulated second '
                f'to {self.recording_output}; render it with render_video'
            )

        # Rendering state
        self._init_rendering()

        self.timer: Timer = self.create_timer(1.0 / 60.0, self.timer_callback)
        """Runs a tick at 60 Hz: physics, publishing, rendering."""

    def _load_obstacles(self) -> list[Polygon]:
        """Land polygons from the configured map, for drawing on the water.

        Loads the map exactly as the graph planner does (by catalog name, file
        name in maps/, or path — with the catalog's crop and scale), so what is
        rendered is exactly what the planner refuses to cross. Land is
        everything in the simulated world that is not navigable water, and the
        world is sized to hold the map (self.world_half_size).

        Returns:
            Shapely Polygons in local (east, north) metres. Empty if no map is
            configured, or if the map could not be read — a missing map costs
            the picture, not the simulation, so it warns rather than raising.
        """
        self.world_half_size = None
        if not self.map_path:
            return []

        try:
            from mujoco_sim.build_env import load_map_world

            map_name, self.map_water, self.world_half_size, land = load_map_world(
                self.map_path)
        except Exception as err:
            self.get_logger().warn(
                f"Could not load map '{self.map_path}': {err}. "
                f"The simulation runs without it."
            )
            self.world_half_size = None
            self.map_water = None
            return []

        self.get_logger().info(
            f"Loaded map '{map_name}': {len(land)} land polygon(s), "
            f"world {2 * self.world_half_size:.0f} m across"
        )
        return land

    def _init_rendering(self, clear_frames: bool = True) -> None:
        """Set up rendering for the current simulation, as render_mode says.

        Called at startup and for every new environment, whose model needs a new viewer or
        renderer.

        Args:
            clear_frames: If True, closes existing video writer. Set to False when
                          reinitializing after environment change to keep recording.
        """
        # Close existing viewer if any
        if hasattr(self, 'viewer') and self.viewer is not None:
            self.viewer.close()
        self.viewer: mujoco.viewer.Handle | None = None
        """MuJoCo's window, with render_mode "viewer"."""
        self.renderer: mujoco.Renderer | None = None
        """Renders the chase camera, with render_mode "video"."""
        self.camera: int | None = None
        """The chase camera's id, with render_mode "video"."""

        # Close video writer if clearing frames
        if clear_frames and hasattr(self, 'video_writer') and self.video_writer is not None:
            self.video_writer.close()
            self.video_writer = None

        self.last_render_time: float | None = None
        """time.monotonic() of the last video frame, to keep to video_fps on the wall clock."""
        self.render_interval: float = 1.0 / self.video_fps if self.video_fps > 0 else 0.033
        """Wall-clock seconds between video frames."""

        if self.render_mode == 'viewer':
            self.get_logger().info('Initializing MuJoCo viewer (live rendering)')
            self.viewer = mujoco.viewer.launch_passive(
                self.sim.model,
                self.sim.data
            )
            self.viewer.cam.azimuth = 135
            self.viewer.cam.elevation = -20
            self.viewer.cam.distance = 15
            self.viewer.cam.lookat[:] = [0, 0, 0]

        elif self.render_mode == 'video':
            self.get_logger().info(
                f'Initializing video recording: '
                f'{self.video_width}x{self.video_height} @ {self.video_fps}fps'
            )
            self.renderer = mujoco.Renderer(
                self.sim.model,
                width=self.video_width,
                height=self.video_height
            )
            # Use the chase_cam attached to the boat (follows automatically)
            self.camera = mujoco.mj_name2id(
                self.sim.model, mujoco.mjtObj.mjOBJ_CAMERA, "chase_cam")

            # Initialize video writer for streaming to disk
            if not hasattr(self, 'video_writer') or self.video_writer is None:
                try:
                    import imageio
                    self.video_writer = imageio.get_writer(
                        self.video_output,
                        fps=self.video_fps,
                        codec='libx264',
                        quality=8,
                        pixelformat='yuv420p',
                        macro_block_size=None
                    )
                    self.get_logger().info(f'Video writer initialized: {self.video_output}')
                except ImportError:
                    self.get_logger().error('imageio not installed. Cannot record video.')
                    self.video_writer = None
                except Exception as e:
                    self.get_logger().error(f'Failed to initialize video writer: {e}')
                    self.video_writer = None

    def _render(self) -> None:
        """Draw the current state, as render_mode says (nothing for "record" and "none")."""
        if self.render_mode == 'none':
            return

        # Get boat position for camera tracking
        boat_x = self.sim.data.qpos[self.sim.qadr_x]
        boat_y = self.sim.data.qpos[self.sim.qadr_y]

        if self.render_mode == 'viewer':
            if self.viewer is None or not self.viewer.is_running():
                return
            # Camera follows boat
            self.viewer.cam.lookat[0] = boat_x
            self.viewer.cam.lookat[1] = boat_y
            if self.sim.in_collision():
                self.viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150,
                                       mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                                       COLLISION_TEXT, ""))
            else:
                self.viewer.clear_texts()
            self.viewer.sync()

        elif self.render_mode == 'video':
            if self.video_writer is None:
                return

            # In lockstep every tick is exactly one frame. Otherwise physics
            # follows the wall clock, so rate limit frame capture to it.
            if not self._lockstep():
                now = time.monotonic()
                if self.last_render_time is not None:
                    if now - self.last_render_time < self.render_interval:
                        return
                self.last_render_time = now

            # Render using chase_cam (attached to boat, follows automatically)
            self.renderer.update_scene(self.sim.data, self.camera)
            frame = self.renderer.render()
            if self.onboard_inset_scale > 0:
                inset_w, inset_h = inset_size(self.video_width, self.onboard_inset_scale)
                inset = self.sim.render_onboard(inset_w, inset_h)
                frame = picture_in_picture(frame, inset)
            if self.minimap is not None:
                minimap = self.minimap.render(
                    boat_x, boat_y, self.sim.data.qpos[self.sim.qadr_yaw])
                frame = picture_in_picture(frame, minimap, corner="bottom-left")
            if self.sim.in_collision():
                frame = draw_label(frame, COLLISION_TEXT)
            # Write frame directly to disk instead of buffering in memory
            try:
                self.video_writer.append_data(frame)
            except Exception as e:
                self.get_logger().error(f'Failed to write video frame: {e}')

    def _close_video(self) -> None:
        """Close video writer and finalize video file."""
        if hasattr(self, 'video_writer') and self.video_writer is not None:
            try:
                self.get_logger().info(f'Closing video file: {self.video_output}')
                self.video_writer.close()
                self.video_writer = None
                self.get_logger().info(f'Video saved: {self.video_output}')
            except Exception as e:
                self.get_logger().error(f'Failed to close video writer: {e}')

    def _lockstep(self) -> bool:
        """True when physics advances one video frame per tick (see Simulated time)."""
        return (self.publish_clock and self.render_mode == 'video'
                and self.video_writer is not None)

    def _advance(self, duration: float) -> None:
        """Step physics by ``duration`` seconds, carrying any remainder over."""
        self.pending_time += duration
        steps = int(self.pending_time / self.physics_dt)
        self.pending_time -= steps * self.physics_dt
        for _ in range(steps):
            self.sim.step()
            self.sim_time += self.physics_dt
            self._record_frame_if_due()

    def _record_frame_if_due(self) -> None:
        """Record a frame each time simulated time passes 1/record_rate."""
        if self.recording is None or self.sim_time < self.next_record_time:
            return
        self.recording.add_frame(self.sim_time, self.sim.data, self.sim.in_collision())
        interval = 1.0 / self.record_rate
        # Schedule on a fixed grid, so frames stay evenly spaced
        while self.next_record_time <= self.sim_time:
            self.next_record_time += interval

    def _publish_clock(self) -> None:
        """Publish sim_time on /clock, with publish_clock."""
        if self.clock_publisher is None:
            return
        seconds = int(self.sim_time)
        nanoseconds = int(round((self.sim_time - seconds) * 1e9))
        if nanoseconds >= 1_000_000_000:
            seconds, nanoseconds = seconds + 1, nanoseconds - 1_000_000_000
        self.clock_publisher.publish(Clock(clock=Time(sec=seconds, nanosec=nanoseconds)))

    def timer_callback(self) -> None:
        """One tick: advance the physics, publish, render (see Each tick)."""
        now = time.monotonic()
        elapsed = now - self.last_wall_time
        self.last_wall_time = now

        if self._lockstep():
            # One frame's worth of simulated time, however long rendering takes
            self._advance(self.video_speedup / self.video_fps)
        else:
            # Keep up with the wall clock
            self._advance(elapsed * self.realtime_factor)

        # Publish the new time and state before rendering, so that the other
        # nodes compute their response while this frame renders and it is
        # applied from the next physics step on.
        self._publish_clock()
        self._publish_state()
        self._render()

    def _publish_state(self) -> None:
        """Publish wind, boat state, heading and collision for the current physics state."""
        status = self.sim.get_status()

        self.heading_publisher.publish(Heading(heading=float(status['heading'])))

        # Publish current wind information (degrees from get_status())
        self.wind_publisher.publish(Wind(angle=status['wind_dir'], speed=status['wind_speed']))

        # Publish current boat information (all angles in degrees from get_status())
        self.boat_info_publisher.publish(BoatInfo(
            x=status['x'],
            y=status['y'],
            velocity_x=status['vel_x'],
            velocity_y=status['vel_y'],
            velocity_magnitude=status['speed'],
            yaw_rate=status['yaw_rate'],
            heading=status['heading'],
            rudder_angle=status['rudder'],
            sail_angle=status['sail_angle'],
        ))
        self._report_collision(status)

    def _report_collision(self, status: dict) -> None:
        """Publish the collision state, and log when the boat runs aground or frees itself."""
        colliding = bool(status['collision'])
        self.collision_publisher.publish(Bool(data=colliding))
        if colliding != self.was_colliding:
            where = f"({status['x']:.1f}, {status['y']:.1f})"
            if colliding:
                self.get_logger().warn(f"Collision: boat ran aground at {where}")
            else:
                self.get_logger().info(f"Boat is clear of land again at {where}")
        self.was_colliding = colliding

    def _on_rudder_control(self, msg: RudderAngle) -> None:
        """Command the rudder (degrees, [-45, 45])."""
        self.sim.set_rudder(msg.angle)

    def _on_sail_control(self, msg: SailAngle) -> None:
        """Command the sheet (degrees, [0, 90])."""
        self.sim.set_sail_angle(msg.sail_angle)

    def _on_wind_update(self, msg: Wind) -> None:
        """Change the wind (compass degrees it blows from, m/s); it lasts until the next one."""
        self.sim.set_wind(direction_deg=msg.angle, speed=msg.speed)

    def _on_desired_heading(self, msg: Heading) -> None:
        """Point the course line along the desired heading (compass degrees)."""
        # Convert to mathematical convention (0=East, 90=North) for visualization
        math_heading_deg = 90 - msg.heading
        self.sim.update_course_line(np.deg2rad(math_heading_deg))

    def _on_current_route(self, msg: Route) -> None:
        """Draw the route, from the boat's position through every waypoint, and log changes."""
        # Convert waypoints to list of (east, north) tuples
        waypoints = [(wp.east, wp.north) for wp in msg.waypoints]

        # Prepend current boat position to show the complete path from boat to destination
        boat_east = self.sim.data.qpos[self.sim.qadr_x]
        boat_north = self.sim.data.qpos[self.sim.qadr_y]
        waypoints_with_current = [(boat_east, boat_north)] + waypoints

        self.sim.update_route(waypoints_with_current)
        if self.minimap is not None:
            self.minimap.set_route(waypoints_with_current)
        if self.recording is not None:
            self.recording.set_route(waypoints_with_current)

        if hasattr(self, 'current_route'):
            if waypoints != self.current_route:
                self.get_logger().info(f'Updated route with {len(waypoints)} waypoints.')
                for wp in waypoints:
                    self.get_logger().info(f'  Waypoint: east={wp[0]}, north={wp[1]}')
        else:
            self.get_logger().info(f'Set initial route with {len(waypoints)} waypoints.')
            for wp in waypoints:
                self.get_logger().info(f'  Waypoint: east={wp[0]}, north={wp[1]}')

        self.current_route: list[tuple[float, float]] = waypoints
        """The last route received, without the boat's position; only for logging changes."""

    def _on_route_completed(self, msg: Bool) -> None:
        """Clear the route drawn, on True."""
        if msg.data:
            self.get_logger().info('Route completed, clearing route visualization')
            self.sim.update_route([])
            if self.minimap is not None:
                self.minimap.set_route([])
            if self.recording is not None:
                self.recording.set_route([])

    def _on_reset_simulation(self, msg: Bool) -> None:
        """On True, put the boat back at its start, at rest, heading east.

        The start is the one the last /env/create set (the origin before the first). Wind,
        buoys, land and the route drawn stay. The minimap's track starts again, and with
        render_mode "record" so does a new segment, so the video does not draw the jump.
        """
        if not msg.data:
            return
        self.sim.reset()
        east, north = self.scene.boat_east, self.scene.boat_north
        self.sim.set_boat_position(east, north)
        if self.minimap is not None:
            self.minimap.track = [(east, north)]
        if self.recording is not None and self.recording.segments:
            status = self.sim.get_status()
            self.scene.wind_direction = float(status['wind_dir'])
            self.scene.wind_speed = float(status['wind_speed'])
            self.recording.start_segment(replace(self.scene))
        self.get_logger().info(f'Simulation reset: boat back at ({east}, {north})')

    def _on_create_environment(self, msg: EnvironmentCreation) -> None:
        """Build a new simulation: the message's buoys, boat start and wind, and the map's land.

        The boat starts at rest, heading east. Rendering is set up again for the new model; with
        render_mode "record" a new segment starts. The video continues in the same file, except
        at the first /env/create, which starts it again: the frames before it show no scenario.
        """
        # Convert buoys to tuples with optional color (east, north, r, g, b)
        buoys = [
            (buoy.east, buoy.north, buoy.color.r, buoy.color.g, buoy.color.b)
            for buoy in msg.buoys
        ]
        # Create a fresh simulation instance (releasing the old one's renderers)
        self.sim.close()
        self.sim = SailboatSimulation(
            buoys=buoys,
            include_course_line=True,
            wind_direction_deg=msg.wind_direction,
            wind_speed=msg.wind_speed,
            obstacles=self.obstacles,
            world_half_size=self.world_half_size,
        )
        self.sim.set_boat_position(msg.boat_east, msg.boat_north)
        if self.render_mode == 'video' and self.minimap_inset_scale > 0:
            width, height = inset_size(self.video_width, self.minimap_inset_scale)
            self.minimap = Minimap(width, height, water=self.map_water,
                                   boat=(msg.boat_east, msg.boat_north), buoys=buoys,
                                   view_size=self.minimap_view_size)
        first = not self.environment_created
        self.environment_created = True
        self.scene = Scene(
            buoys=[tuple(float(v) for v in b) for b in buoys],
            boat_east=float(msg.boat_east),
            boat_north=float(msg.boat_north),
            wind_direction=float(msg.wind_direction),
            wind_speed=float(msg.wind_speed),
        )
        if self.recording is not None:
            self.recording.start_segment(replace(self.scene))
        # Set up rendering for the new model; only the first environment restarts the video
        self._init_rendering(clear_frames=first)
        self.get_logger().info(
            f'Environment created with {len(buoys)} buoys '
            f'at boat position ({msg.boat_east}, {msg.boat_north})')

    def _save_recording(self) -> None:
        """Write the recording (render_mode "record") to recording_output."""
        if self.recording is None:
            return
        if not self.recording.segments:
            self.get_logger().warn('Nothing recorded: no environment was created (/env/create)')
            return
        try:
            self.recording.save(self.recording_output)
            self.get_logger().info(
                f'Recording saved: {self.recording_output} '
                f'({self.recording.frame_count} frames, {self.sim_time:.0f} s simulated)'
            )
        except Exception as e:
            self.get_logger().error(f'Failed to save recording: {e}')

    def destroy_node(self) -> None:
        """Destroy the node, then finish the video, save the recording and close the viewer."""
        # Tear down the ROS side first. On Ctrl+C the context is usually
        # already shut down, and while the node exists its logger still tries
        # to publish to /rosout ("publisher's context is invalid"); once it is
        # destroyed, the log lines below go to the console only.
        super().destroy_node()

        # Close video writer if recording
        self._close_video()
        self._save_recording()

        # Close viewer if open
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None


def main(args: list[str] | None = None) -> None:
    """Run the node until it is interrupted, then shut it down cleanly (see Shutting down)."""
    rclpy.init(args=args)
    node = SimulationNode()

    # Keep the node running
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass

    # Shutdown is triggered by SIGINT, and it often arrives twice: once from
    # whoever stopped the run (e.g. the run scripts signal the whole process
    # group) and once forwarded by ros2 launch. A second one landing while the
    # video is being finalized would abort the write and leave an unplayable
    # file, so ignore further interrupts while cleaning up.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    node.destroy_node()
    rclpy.try_shutdown()  # the interrupt may already have shut the context down


if __name__ == '__main__':
    main()