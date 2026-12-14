#!/usr/bin/env python3
"""The simulated boat: a MuJoCo model, the forces that drive it, and its state in compass degrees.

SailboatSimulation is the whole simulation without ROS. The simulation node wraps it, and so do
the scripts (scripts/sim/play.py with MuJoCo's viewer, scripts/sim/closed_loop.py),
vision_pilot's harness and render_video, which replays recordings in it.

```python
from mujoco_sim.sailboat_simulation import SailboatSimulation

sim = SailboatSimulation(wind_direction_deg=0.0, wind_speed=6.0)   # 6 m/s from the north
sim.reset()                         # at the origin, heading east: a beam reach
sim.set_sail_angle(45.0)
for step in range(int(60.0 / sim.model.opt.timestep)):     # 60 simulated seconds
    status = sim.get_status()
    error = (90.0 - status["heading"] + 180.0) % 360.0 - 180.0
    sim.set_rudder(2.0 * error)     # hold 90° (east); + turns to starboard
    sim.step()
s = sim.get_status()
print(f"{s['x']:.0f} m east, {s['y']:.0f} m north, {s['speed']:.1f} m/s")
# 185 m east, -13 m north, 3.3 m/s: the keel does not stop all leeway
```

## A step

Each step (5 ms, the model's timestep):

1. moves the rudder and the sheet towards their commands, at most 30°/s and 9°/s;
2. applies the forces of mujoco_sim.sailboat_physics to the boat's joints;
3. points the wind arrow and the masthead vane;
4. lets MuJoCo integrate, contacts with land included.

The model is resource/sailboat.xml, with buoys, land, the route and the course line added when it
is built (mujoco_sim.build_env). Buoys and land are part of the model, so a new environment means
a new SailboatSimulation; the simulation node builds one for every /env/create.

## Land

Obstacles are drawn as a low grassy bank and collided with: the boat stops against land and
`in_collision()` is True while it touches. The boat collides with nothing else, buoys included.

## Units

The public methods take and return compass degrees (0 = north, clockwise), metres and m/s, as the
messages do (see the Conventions page). Inside, MuJoCo and the physics use radians from
east, counterclockwise, and so do the joint positions in `data.qpos`.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from mujoco_sim.sailboat_physics import (
    PhysicsParams,
    BoatState,
    WindState,
    SailControl,
    compute_total_forces,
)
from mujoco_sim.build_env import build_env, MAX_ROUTE_SEGMENTS, OVERLAY_GEOM_GROUP

if TYPE_CHECKING:
    from shapely.geometry import Polygon

ONBOARD_CAMERA = "bow_cam"
"""Name of the camera mounted on the boat (see sailboat.xml)."""

CLIP_NEAR_M = 0.4
"""The cameras' near clip plane in metres, however large the map makes the model."""
CLIP_FAR_M = 2000.0
"""The cameras' far clip plane in metres."""


def get_resource_path(resource_name: str) -> str:
    """The path of a file in the package's resource/ directory.

    Looks in the installed package's share directory first, then next to the source.

    Args:
        resource_name: The file name, e.g. "sailboat.xml".

    Returns:
        The path, as a string.

    Raises:
        FileNotFoundError: Found in neither place.
    """
    # Try ROS 2 package share directory first (installed package)
    try:
        from ament_index_python.packages import get_package_share_directory
        package_share = get_package_share_directory('mujoco_sim')
        resource_path = Path(package_share) / 'resource' / resource_name
        if resource_path.exists():
            return str(resource_path)
    except (ImportError, Exception):
        pass

    # Fallback: relative to this file (development mode)
    package_dir = Path(__file__).parent.parent
    resource_path = package_dir / 'resource' / resource_name
    if resource_path.exists():
        return str(resource_path)

    raise FileNotFoundError(f"Could not find resource: {resource_name}")


class SailboatSimulation:
    """One boat in one environment: its MuJoCo model and data, wind, rudder and sheet.

    Call `reset()` before the first step to start from rest with a sensible sheet; a new
    simulation starts with all joints at zero, i.e. at the origin heading east.

    Args:
        model_path: Path to the MuJoCo XML model file (filename only, or absolute path).
        buoys: List of buoy definitions. Each can be (x, y) for an orange buoy, or
            (x, y, r, g, b) with colour channels in [0, 1].
        wind_direction_deg: Initial wind direction in degrees [0, 360), the direction the wind
            comes FROM: 0 = north, 90 = east.
        wind_speed: Initial wind speed in m/s [0, 25].
        include_course_line: If True, adds the course line and route overlays.
        obstacles: Shapely Polygons of land, in local (east, north) metres.
            Drawn as banks on the water; the boat collides with them.
        world_half_size: Half the side of the simulated world (the water
            plane) in metres; None keeps the default 200. Use
            build_env.world_half_size_for(map.water) for a map, and
            build_env.land_from_water for its obstacles.
    """

    def __init__(
        self,
        model_path: str = "sailboat.xml",
        buoys: list[tuple[float, float] | tuple[float, float, float, float, float]] = [],
        wind_direction_deg: float = 45.0,
        wind_speed: float = 6.0,
        include_course_line: bool = False,
        obstacles: list[Polygon] = [],
        world_half_size: float | None = None,
    ) -> None:
        # Resolve path - if just a filename, look in resource folder
        if not Path(model_path).is_absolute():
            model_path = get_resource_path(model_path)
        modified_xml = build_env(model_path, buoys, include_course_line, obstacles,
                                 world_half_size)
        self.model: mujoco.MjModel = mujoco.MjModel.from_xml_string(modified_xml)
        """The compiled model: boat, buoys, land and overlays."""
        self.data: mujoco.MjData = mujoco.MjData(self.model)
        """The model's state: joint positions and velocities, contacts, time."""

        self.physics: PhysicsParams = PhysicsParams()
        """The coefficients of the force model."""

        # Wind parameters (internal state uses radians in mathematical convention)
        # Convert from nautical (0=North) to mathematical (0=East)
        math_wind_direction_deg = 90 - wind_direction_deg
        self.wind: WindState = WindState(
            direction=np.radians(math_wind_direction_deg),
            speed=wind_speed
        )
        """The true wind, in radians from east (use set_wind and get_status for degrees)."""

        self.desired_rudder: float = 0.0
        """The commanded rudder angle, in degrees."""
        self.desired_sail_angle: float = 45.0
        """The commanded sail angle, in degrees."""

        self.rudder_angle: float = 0.0
        """The rudder's actual angle, in degrees, moving towards desired_rudder."""
        self.sail_angle: float = 45.0
        """The sheet's actual setting, in degrees: how far the boom may swing out."""

        # Note: High rudder rate needed for stable async ROS control
        # (rate limiting + async control causes instability with realistic rates)
        self.MAX_RUDDER_RATE: float = 30.0
        """How fast the rudder moves, in degrees per second."""
        self.MAX_SAIL_RATE: float = 9.0
        """How fast the sheet moves, in degrees per second."""

        # Joint ids in the model, from the joint names in sailboat.xml
        joint = mujoco.mjtObj.mjOBJ_JOINT
        self.jnt_x: int = mujoco.mj_name2id(self.model, joint, "boat_x")
        """The joint that slides the boat east."""
        self.jnt_y: int = mujoco.mj_name2id(self.model, joint, "boat_y")
        """The joint that slides the boat north."""
        self.jnt_yaw: int = mujoco.mj_name2id(self.model, joint, "boat_yaw")
        """The joint that turns the boat."""
        self.jnt_boom: int = mujoco.mj_name2id(self.model, joint, "boom_joint")
        """The boom's hinge."""
        self.jnt_rudder: int = mujoco.mj_name2id(self.model, joint, "rudder_joint")
        """The rudder's hinge."""
        self.jnt_roll: int = mujoco.mj_name2id(self.model, joint, "boat_roll")
        """The joint that heels the boat."""

        # Where each joint's position (qadr_*) and velocity (vadr_*) are in data.qpos and
        # data.qvel: e.g. data.qpos[sim.qadr_x] is the boat's east position in metres.
        self.qadr_x: int = self.model.jnt_qposadr[self.jnt_x]
        """Index of the boat's east position (m) in data.qpos."""
        self.qadr_y: int = self.model.jnt_qposadr[self.jnt_y]
        """Index of the boat's north position (m) in data.qpos."""
        self.qadr_yaw: int = self.model.jnt_qposadr[self.jnt_yaw]
        """Index of the boat's yaw (radians from east, counterclockwise) in data.qpos."""
        self.qadr_boom: int = self.model.jnt_qposadr[self.jnt_boom]
        """Index of the boom angle (radians, + = to starboard) in data.qpos."""

        self.vadr_x: int = self.model.jnt_dofadr[self.jnt_x]
        """Index of the east velocity (m/s) in data.qvel."""
        self.vadr_y: int = self.model.jnt_dofadr[self.jnt_y]
        """Index of the north velocity (m/s) in data.qvel."""
        self.vadr_yaw: int = self.model.jnt_dofadr[self.jnt_yaw]
        """Index of the yaw rate (rad/s, counterclockwise) in data.qvel."""
        self.vadr_roll: int = self.model.jnt_dofadr[self.jnt_roll]
        """Index of the roll rate in data.qvel."""
        self.vadr_boom: int = self.model.jnt_dofadr[self.jnt_boom]
        """Index of the boom's angular velocity in data.qvel."""

        self.body_boat: int = self.model.jnt_bodyid[self.jnt_x]
        """The body whose subtree is the whole boat (it carries the x, y and yaw joints)."""

        self.act_rudder: int = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "rudder_ctrl")
        """The rudder actuator; data.ctrl holds its angle in radians."""
        self.act_sheet: int = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "sheet_ctrl")
        """The sheet actuator; data.ctrl holds the sail angle in degrees (it exerts no force)."""

        self.geom_boat_collider: int = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "boat_collider")
        """The boat's collider, used for running aground; it only ever touches land."""

        # MuJoCo sets the camera clip planes relative to the model's extent, so a
        # large map (a land mesh hundreds of metres across) would push the near
        # plane metres out, clipping the water in front of the boat and the bow,
        # and the far plane tens of kilometres away, ruining depth precision.
        # Pin them in metres to what the bare model has always used.
        extent = self.model.stat.extent
        self.model.vis.map.znear = CLIP_NEAR_M / extent
        self.model.vis.map.zfar = CLIP_FAR_M / extent

        # Onboard camera rendering: created lazily, one renderer per resolution.
        # The scene option hides the debug overlays from the boat's own view.
        self._onboard_renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self._onboard_scene_option = mujoco.MjvOption()
        self._onboard_scene_option.geomgroup[OVERLAY_GEOM_GROUP] = 0

    def in_collision(self) -> bool:
        """Whether the boat is currently touching land.

        Based on the contacts of the last physics step, so it is True exactly
        while land is pushing the boat back.
        """
        contacts = self.data.contact[:self.data.ncon]
        return bool(np.any((contacts.geom1 == self.geom_boat_collider) |
                           (contacts.geom2 == self.geom_boat_collider)))

    def render_onboard(self, width: int = 320, height: int = 240) -> np.ndarray:
        """Render the view from the camera mounted on the boat.

        This is the observation a policy should see: debug overlays (route,
        course line, wind arrow) are hidden, everything physical is drawn.
        Renderers are cached per resolution, so calling this every step is cheap
        apart from the render itself.

        Args:
            width: Image width in pixels (at most the model's offwidth, 1920).
            height: Image height in pixels (at most the model's offheight, 1080).

        Returns:
            RGB image as a uint8 array of shape (height, width, 3).
        """
        key = (width, height)
        renderer = self._onboard_renderers.get(key)
        if renderer is None:
            renderer = mujoco.Renderer(self.model, width=width, height=height)
            self._onboard_renderers[key] = renderer
        renderer.update_scene(self.data, camera=ONBOARD_CAMERA,
                              scene_option=self._onboard_scene_option)
        return renderer.render()

    def close(self) -> None:
        """Release rendering resources (GL contexts) held by this simulation."""
        for renderer in self._onboard_renderers.values():
            renderer.close()
        self._onboard_renderers.clear()

    def get_boat_state(self) -> BoatState:
        """The boat's state as the force model needs it (radians, mathematical convention)."""
        return BoatState(
            heading=self.data.qpos[self.qadr_yaw],
            velocity=np.array([
                self.data.qvel[self.vadr_x],
                self.data.qvel[self.vadr_y],
                0.0
            ]),
            boom_angle=self.data.qpos[self.qadr_boom],
            rudder_angle=self.rudder_angle,
            yaw_rate=self.data.qvel[self.vadr_yaw],
        )

    def get_sail_control(self) -> SailControl:
        """The sheet's actual setting, for the force model."""
        return SailControl(sail_angle=self.sail_angle)

    def apply_forces(self) -> None:
        """Compute the forces of the current state and apply them to the boat's joints."""
        boat = self.get_boat_state()
        sail = self.get_sail_control()

        forces = compute_total_forces(boat, self.wind, sail, self.physics)

        # The physics model treats fx, fy as acting at the boat's centre and puts
        # every centre-of-effort / lateral-resistance offset into forces.yaw
        # explicitly. A generalized force on the boat_x / boat_y slide joints,
        # however, acts at the yaw hinge, and the boat's centre of mass sits
        # about 0.3 m aft of it. Left alone, the keel's lateral drag then acts
        # ahead of the centre of mass and adds a yaw moment that drives every
        # turn further (the hull skids, the drag pushes the bow round). Move the
        # force to the centre of mass by adding its moment about the hinge.
        com = self.data.subtree_com[self.body_boat]
        hinge = self.data.xpos[self.body_boat]
        r_x, r_y = com[0] - hinge[0], com[1] - hinge[1]
        com_moment = r_x * forces.fy - r_y * forces.fx

        self.data.qfrc_applied[self.vadr_x] = forces.fx
        self.data.qfrc_applied[self.vadr_y] = forces.fy
        self.data.qfrc_applied[self.vadr_yaw] = forces.yaw + com_moment
        self.data.qfrc_applied[self.vadr_roll] = forces.roll
        self.data.qfrc_applied[self.vadr_boom] = forces.boom

    def update_wind_indicator(self) -> None:
        """Point the floating wind arrow (true wind) and the masthead vane (apparent wind)."""
        boat_x = self.data.qpos[self.qadr_x]
        boat_y = self.data.qpos[self.qadr_y]
        boat_heading = self.data.qpos[self.qadr_yaw]

        # Large floating arrow - shows TRUE wind direction
        # Position it offset from the boat so it's always visible
        arrow_offset = 10
        arrow_pos = np.array([
            boat_x + arrow_offset * np.cos(boat_heading + np.pi/4),
            boat_y + arrow_offset * np.sin(boat_heading + np.pi/4),
            5
        ])
        # Arrow points where wind blows TO (opposite of where it comes FROM)
        wind_to_angle = self.wind.direction + np.pi

        self.data.mocap_pos[0] = arrow_pos
        self.data.mocap_quat[0] = [np.cos(wind_to_angle/2), 0, 0, np.sin(wind_to_angle/2)]

        # Masthead wind vane - shows APPARENT wind relative to boat
        # Position at top of mast (follows boat position)
        mast_top = np.array([
            boat_x - 0.1 * np.cos(boat_heading),  # Mast is slightly aft
            boat_y - 0.1 * np.sin(boat_heading),
            4.5  # Top of mast
        ])

        # Calculate apparent wind
        boat_vel = np.array([self.data.qvel[self.vadr_x], self.data.qvel[self.vadr_y]])
        true_wind = np.array([
            -self.wind.speed * np.cos(self.wind.direction),
            -self.wind.speed * np.sin(self.wind.direction)
        ])
        apparent_wind = true_wind - boat_vel
        apparent_angle = np.arctan2(apparent_wind[1], apparent_wind[0])

        self.data.mocap_pos[1] = mast_top
        self.data.mocap_quat[1] = [np.cos(apparent_angle/2), 0, 0, np.sin(apparent_angle/2)]

    def set_rudder(self, angle_deg: float) -> None:
        """Command the rudder.

        The actual rudder position moves toward this target at a limited rate
        (MAX_RUDDER_RATE degrees/second) during each simulation step.

        Args:
            angle_deg: Degrees, clipped to [-45, 45]; + turns the boat to starboard.
        """
        self.desired_rudder = np.clip(angle_deg, -45, 45)

    def set_sail_angle(self, angle: float) -> None:
        """Command the sheet: how far the boom may swing out.

        The actual sail position moves toward this target at a limited rate
        (MAX_SAIL_RATE degrees/second) during each simulation step. The wind decides the side.

        Args:
            angle: Degrees, clipped to [0, 90]: 0 = sheeted in, 90 = fully out.
        """
        self.desired_sail_angle = np.clip(angle, 0, 90)

    def _update_actuators(self) -> None:
        """Move actuators toward desired positions at limited rates."""
        dt = self.model.opt.timestep

        # Rudder: move toward desired at limited rate
        rudder_error = self.desired_rudder - self.rudder_angle
        max_rudder_delta = self.MAX_RUDDER_RATE * dt
        self.rudder_angle += np.clip(rudder_error, -max_rudder_delta, max_rudder_delta)

        # Sail: move toward desired at limited rate
        sail_error = self.desired_sail_angle - self.sail_angle
        max_sail_delta = self.MAX_SAIL_RATE * dt
        self.sail_angle += np.clip(sail_error, -max_sail_delta, max_sail_delta)

        # Update MuJoCo actuators with actual positions
        self.data.ctrl[self.act_rudder] = np.radians(self.rudder_angle)
        self.data.ctrl[self.act_sheet] = self.sail_angle

    def set_wind(self, direction_deg: float | None = None, speed: float | None = None) -> None:
        """Change the true wind; it takes effect from the next step.

        Args:
            direction_deg: Wind direction in degrees [0, 360), direction wind comes FROM.
                           0 = from North, 90 = from East (nautical convention).
            speed: Wind speed in m/s, clipped to [0, 25].

        A None keeps that part as it is.
        """
        if direction_deg is not None:
            # Convert from nautical (0=North) to mathematical (0=East) convention
            math_direction_deg = 90 - direction_deg
            self.wind.direction = np.radians(math_direction_deg)
        if speed is not None:
            self.wind.speed = np.clip(speed, 0, 25)

    def step(self) -> None:
        """Advance the simulation by one timestep (model.opt.timestep, 5 ms); see A step."""
        self.data.qfrc_applied[:] = 0
        self._update_actuators()
        self.apply_forces()
        self.update_wind_indicator()
        mujoco.mj_step(self.model, self.data)

    def reset(self) -> None:
        """Start again from rest at the origin, heading east, with the sheet at 25°.

        The boom starts on the leeward side, so the sail draws at once. Wind, buoys and land stay.
        """
        mujoco.mj_resetData(self.model, self.data)

        # Reset both desired and actual to same initial values
        self.desired_rudder = 0.0
        self.desired_sail_angle = 25.0  # Moderate - works for most points of sail
        self.rudder_angle = 0.0
        self.sail_angle = 25.0

        # Initialize MuJoCo controls to match Python state
        self.data.ctrl[self.act_rudder] = 0
        self.data.ctrl[self.act_sheet] = self.sail_angle

        # Initialize boom near expected position based on wind
        # This prevents delay while boom swings at startup
        max_boom = np.radians(self.sail_angle)
        wind_to_boat = self.wind.direction - self.data.qpos[self.qadr_yaw]
        # Wind from port -> boom to starboard, wind from starboard -> boom to port
        if np.sin(wind_to_boat) > 0:  # Wind has component from port
            self.data.qpos[self.qadr_boom] = max_boom
        else:
            self.data.qpos[self.qadr_boom] = -max_boom

    def update_course_line(self, course_rad: float) -> None:
        """Point the course line, a 20 m green line from the boat, along the desired course.

        Does nothing unless the simulation was built with include_course_line.

        Args:
            course_rad: Target course in radians (0 = East, pi/2 = North).
        """
        # Course line is mocap body index 2 (after wind arrow and masthead vane)
        if self.data.mocap_pos.shape[0] < 3:
            return  # No course line mocap body

        # Get boat position
        boat_x = self.data.qpos[self.qadr_x]
        boat_y = self.data.qpos[self.qadr_y]

        # Position line center ahead of boat along the course
        line_length = 20.0
        cx = boat_x + (line_length / 2) * np.cos(course_rad)
        cy = boat_y + (line_length / 2) * np.sin(course_rad)

        self.data.mocap_pos[2] = [cx, cy, 0.01]
        # Quaternion for rotation around Z axis
        self.data.mocap_quat[2] = [np.cos(course_rad / 2), 0, 0, np.sin(course_rad / 2)]

    def update_route(self, waypoints: list[tuple[float, float]]) -> None:
        """Draw the route on the water as orange segments between its waypoints.

        Only the first MAX_ROUTE_SEGMENTS (20) segments are drawn. Does nothing unless the
        simulation was built with include_course_line.

        Args:
            waypoints: (east, north) in metres; fewer than two hides the route.
        """
        # Route segments start at mocap index 3 (after wind arrow, masthead vane, course line)
        route_start_idx = 3
        if self.data.mocap_pos.shape[0] < route_start_idx + MAX_ROUTE_SEGMENTS:
            return  # No route segment mocap bodies

        # Position segments between consecutive waypoints
        num_segments = min(len(waypoints) - 1, MAX_ROUTE_SEGMENTS)

        for i in range(MAX_ROUTE_SEGMENTS):
            mocap_idx = route_start_idx + i

            if i < num_segments:
                # Get start and end points of this segment
                x1, y1 = waypoints[i]
                x2, y2 = waypoints[i + 1]

                # Calculate segment center, length, and angle
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2
                length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
                angle = np.arctan2(y2 - y1, x2 - x1)

                # Position at segment center
                self.data.mocap_pos[mocap_idx] = [cx, cy, 0.005]

                # Rotate to align with segment direction
                self.data.mocap_quat[mocap_idx] = [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]

                # Scale the segment length by adjusting geom size
                # The geom half-size in x is 1.0 by default, so we scale to half the segment length
                geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM,
                                            f"route_segment_geom_{i}")
                if geom_id >= 0:
                    self.model.geom_size[geom_id, 0] = length / 2
            else:
                # Hide unused segments underground
                self.data.mocap_pos[mocap_idx] = [0, 0, -100]

    def get_boat_speed(self) -> float:
        """The boat's speed over ground, in m/s."""
        vx = self.data.qvel[self.vadr_x]
        vy = self.data.qvel[self.vadr_y]
        return np.linalg.norm([vx, vy])

    def get_status(self) -> dict:
        """The boat and the wind, as the messages report them.

        Returns:
            A dict with:

            - x, y: position east and north, m
            - heading: compass degrees [0, 360)
            - vel_x, vel_y: velocity east and north, m/s
            - speed, speed_knots: speed over ground
            - yaw_rate: rad/s, + = clockwise (turning to starboard)
            - rudder, sail_angle: the actuators' actual angles, degrees
            - boom_angle: degrees, + = out to starboard
            - wind_dir: compass degrees the wind blows from; wind_speed (m/s), wind_knots
            - collision: whether the boat touches land
        """
        # Boat heading in mathematical convention (0=East)
        heading_math_deg = np.degrees(self.data.qpos[self.qadr_yaw]) % 360
        if heading_math_deg < 0:
            heading_math_deg += 360
        # Convert to nautical convention (0=North)
        heading_deg = (90 - heading_math_deg) % 360

        # Wind direction in mathematical convention (internal storage)
        wind_math_deg = np.degrees(self.wind.direction) % 360
        if wind_math_deg < 0:
            wind_math_deg += 360
        # Convert to nautical convention (0=North)
        wind_dir_deg = (90 - wind_math_deg) % 360

        speed = self.get_boat_speed()

        return {
            'x': self.data.qpos[self.qadr_x],
            'y': self.data.qpos[self.qadr_y],
            'heading': heading_deg,
            'vel_x': self.data.qvel[self.vadr_x],
            'vel_y': self.data.qvel[self.vadr_y],
            'speed': speed,
            'speed_knots': speed * 1.944,
            'yaw_rate': -self.data.qvel[self.vadr_yaw],  # Negated to match nautical convention
            'rudder': self.rudder_angle,
            'sail_angle': self.sail_angle,
            'boom_angle': np.degrees(self.data.qpos[self.qadr_boom]),
            'wind_dir': wind_dir_deg,
            'wind_speed': self.wind.speed,
            'wind_knots': self.wind.speed * 1.944,
            'collision': self.in_collision(),
        }
    
    def set_boat_position(self, east: float, north: float) -> None:
        """Move the boat, stopping it; heading and yaw rate stay as they are.

        Args:
            east: East coordinate in meters.
            north: North coordinate in meters.
        """
        self.data.qpos[self.qadr_x] = east
        self.data.qpos[self.qadr_y] = north
        self.data.qvel[self.vadr_x] = 0.0
        self.data.qvel[self.vadr_y] = 0.0

    def get_heading_dynamics(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Linearize the heading dynamics around the current state, by finite differences.

        The matrices describe the discrete-time system

            [yaw, yaw_rate]_{k+1} = A @ [yaw, yaw_rate]_k + B @ rudder_k

        in the mathematical convention, with the rudder in radians. Not the LQR controller's yaw
        model: the finite difference holds the hydrodynamic forces constant, so it misses most
        of the rudder's steering (src/controller/resource/lqr/mujoco.yaml has the details).

        Returns:
            A (2x2), B (2x1) and the timestep they are for, in seconds.
        """
        nv = self.model.nv  # number of velocity DOFs
        nu = self.model.nu  # number of controls

        # Initialize full system matrices
        A_full = np.zeros((2*nv, 2*nv))
        B_full = np.zeros((2*nv, nu))

        # Compute linearized dynamics around current state
        mujoco.mjd_transitionFD(
            self.model,
            self.data,
            eps=1e-6,
            flg_centered=1,
            A=A_full,
            B=B_full,
            C=None,
            D=None
        )

        # Extract 2x2 heading dynamics
        # qpos[2] = boat_yaw, qvel[2] = boat_yaw_rate (at index nv + 2 in full state)
        yaw_idx = self.qadr_yaw            # Position index for yaw
        yaw_rate_idx = nv + self.vadr_yaw  # Velocity index in full state vector

        indices = [yaw_idx, yaw_rate_idx]

        A_heading = A_full[np.ix_(indices, indices)]
        B_heading = B_full[indices, self.act_rudder:self.act_rudder+1]  # Rudder control only

        # Estimate timestep from the discrete dynamics
        # A[0,1] ≈ dt because: yaw_{k+1} ≈ yaw_k + dt * yaw_rate_k
        dt_estimated = A_heading[0, 1]

        return A_heading, B_heading, dt_estimated
