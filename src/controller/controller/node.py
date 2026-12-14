"""The node that turns the desired heading into rudder and sail commands, 100 times a second.

This is the lowest layer of the stack: whoever decides *where* to sail (the route_planner or
route_follower node, or a bot) publishes a heading, and this node holds the boat on it. It knows
nothing about routes, waypoints or maneuvers; a tack is just a heading on the other side of the 
wind.

    /sense/boat_info          ─┐
    /sense/wind               ─┼─> controller_node ──> /control/rudder
    /planning/desired_heading ─┘                   ──> /control/sail

Rudder and sail are controlled separately:

- The rudder follows the heading with one of two controllers, chosen by the rudder_controller_type
  parameter. "lqr" (the default) solves its gains from a per-boat config in resource/lqr/, named by
  lqr_config ("mujoco", "unity" or a path to a YAML file), and rescales them with boat speed; see
  controller.lqr. "pid" uses the gains pid_kp, pid_ki and pid_kd, and turns hard over when the boat
  is stuck in irons; see controller.pid. An unknown type logs an error and falls back to a PID
  controller.
- The sail is trimmed in steps from the wind angle relative to the bow, from tight close-hauled
  (20 degrees) to fully eased on a run (85 degrees), and opened to catch wind when the boat is
  stuck in irons; see controller.sail_controller.

Every control step uses the latest message of each subscription; nothing is filtered or predicted.
Until the first boat state and wind have arrived the node publishes nothing (and logs a warning
every step). The desired heading starts at 300 degrees, so the boat is steered there until a planner
publishes one.

Messages carry angles in degrees; the node converts them to radians for the controllers (the boat's
yaw rate already arrives in rad/s, clockwise positive) and publishes the controllers' output in
degrees: rudder in `[-45, 45]` (the LQR limit is max_rudder_angle_deg in its config), sail in `[0, 90]`.

On shutdown the node saves rudder command, heading and desired heading over the run to
controller_performance.png in the working directory.
"""

from __future__ import annotations

import signal

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.publisher import Publisher
from rclpy.timer import Timer
import numpy as np

from boat_msgs.msg import BoatInfo, RudderAngle, SailAngle, Wind, Heading
from controller.lqr import LQRController, load_lqr_config
from controller.pid import PIDController
from controller.utils import ControllerInfo
from controller.sail_controller import SailController


class ControllerNode(Node):
    """
    ROS2 node that controls the sailboat's rudder and sail.

    Subscribes to:
        **/sense/boat_info** (BoatInfo): Boat state from the simulator (degrees)
        **/sense/wind** (Wind): Wind conditions from the simulator (degrees)
        **/planning/desired_heading** (Heading): Target heading from planner (degrees)

    Publishes:
        **/control/rudder** (RudderAngle): Rudder command in degrees [-45, 45]
        **/control/sail** (SailAngle): Sail angle command in degrees [0, 90]

    Unit conversions:
        - All ROS messages use DEGREES
        - Internal ControllerInfo uses RADIANS
        - PID outputs DEGREES for direct publishing
    """

    def __init__(self, **kwargs) -> None:
        super().__init__('controller_node', automatically_declare_parameters_from_overrides=True, **kwargs)

        # Subscribe to boat and environment information
        self.create_subscription(BoatInfo, '/sense/boat_info', self._on_boat_info, 1)
        self.create_subscription(Wind, '/sense/wind', self._on_wind_info, 1)

        # Subscribe to desired heading
        self.create_subscription(Heading, '/planning/desired_heading', self._on_desired_heading, 1)

        # Publish control commands
        self.rudder_publisher: Publisher = self.create_publisher(RudderAngle, '/control/rudder', 1)
        """Publishes the rudder command on /control/rudder (degrees)."""
        self.sail_publisher: Publisher = self.create_publisher(SailAngle, '/control/sail', 1)
        """Publishes the sail command on /control/sail (degrees)."""

        self.timer: Timer = self.create_timer(0.01, self._timer_callback)
        """Runs the control loop at 100 Hz."""

        self.rudder_controller: LQRController | PIDController
        """Steers by heading; LQR or PID, chosen by the rudder_controller_type parameter."""

        rudder_controller_type: str = self.get_parameter('rudder_controller_type').value
        if rudder_controller_type.upper() == 'LQR':
            lqr_config: str = self.get_parameter('lqr_config').value
            self.rudder_controller = LQRController(load_lqr_config(lqr_config))
            self.get_logger().info(f"LQR controller, config {lqr_config!r}: {self.rudder_controller.describe()}")
        elif rudder_controller_type.upper() == 'PID':
            KP: float = self.get_parameter('pid_kp').value
            KI: float = self.get_parameter('pid_ki').value
            KD: float = self.get_parameter('pid_kd').value
            self.rudder_controller = PIDController(kp=KP, ki=KI, kd=KD)
            self.get_logger().info(f"PID Controller initialized with Kp={KP}, Ki={KI}, Kd={KD}")
        else:
            self.get_logger().error(f"Unknown rudder_controller_type: {rudder_controller_type}. Defaulting to PID.")
            self.rudder_controller = PIDController(kp=1.0, ki=0.0, kd=0.1)
        
        self.sail_controller: SailController = SailController()
        """Trims the sail from the wind angle relative to the bow."""
        self.info: ControllerInfo = ControllerInfo(desired_heading=np.deg2rad(300.0))
        """Latest boat state, wind and desired heading (radians), filled by the subscriptions."""

        self._rudder_actions: list[float] = []
        """Rudder command of every control step (degrees), plotted on shutdown."""
        self._headings: list[float] = []
        """Boat heading at every control step (radians), plotted on shutdown."""
        self._desired_headings: list[float] = []
        """Desired heading at every control step (radians), plotted on shutdown."""

    def _on_boat_info(self, msg: BoatInfo) -> None:
        """Stores the boat state, heading converted to radians."""
        # Convert from message (degrees) to internal state (radians for angles)
        self.info.boat_x = msg.x
        self.info.boat_y = msg.y
        self.info.boat_heading = np.deg2rad(msg.heading)
        self.info.boat_vel_x = msg.velocity_x
        self.info.boat_vel_y = msg.velocity_y
        self.info.boat_speed = msg.velocity_magnitude
        self.info.boat_yaw_rate = msg.yaw_rate

    def _on_wind_info(self, msg: Wind) -> None:
        """Stores the wind, angle converted to radians."""
        # Convert from message (degrees) to internal state (radians)
        self.info.wind_angle = np.deg2rad(msg.angle)
        self.info.wind_speed = msg.speed

    def _on_desired_heading(self, msg: Heading) -> None:
        """Stores the planner's desired heading, converted to radians."""
        self.info.desired_heading = np.deg2rad(msg.heading)

    def _timer_callback(self) -> None:
        """One control step: publishes rudder and sail once boat state and wind have arrived."""
        if not self.info.is_complete():
            self.get_logger().warning("ControllerInfo incomplete, skipping control step.")
            return
        
        rudder_angle = self.rudder_controller.compute_action(self.info, dt=0.01)
        sail_angle = self.sail_controller.compute_sail_angle(
            self.info.wind_angle, self.info.boat_heading, self.info.boat_speed
        )

        self.rudder_publisher.publish(RudderAngle(angle=rudder_angle))
        self.sail_publisher.publish(SailAngle(sail_angle=sail_angle))
        self._rudder_actions.append(rudder_angle)
        self._headings.append(self.info.boat_heading)
        self._desired_headings.append(self.info.desired_heading)

    def destroy_node(self) -> None:
        """Plots rudder and headings to controller_performance.png, then destroys the node."""
        import matplotlib.pyplot as plt

        plt.figure()
        plt.subplot(2, 1, 1)
        plt.plot(self._rudder_actions)
        plt.title('Rudder Actions Over Time')
        plt.xlabel('Time Step')
        plt.ylabel('Rudder Angle (degrees)')
        plt.subplot(2, 1, 2)
        plt.plot(np.rad2deg(self._headings), label='Actual Heading')
        plt.plot(np.rad2deg(self._desired_headings), label='Desired Heading')
        plt.legend()

        plt.title('Boat Heading Over Time')
        plt.xlabel('Time Step')
        plt.ylabel('Heading (degrees)')
        plt.tight_layout()
        plt.savefig('controller_performance.png')
        plt.close()
        super().destroy_node()

def main(args: list[str] | None = None) -> None:
    """Runs the controller node until shutdown."""
    rclpy.init(args=args)
    node = ControllerNode()
    
    # Keep the node running
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass

    # A second SIGINT (ros2 launch forwards one after the run script's) must
    # not interrupt the cleanup below
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    node.destroy_node()
    rclpy.try_shutdown()  # the SIGINT handler may already have shut down


if __name__ == '__main__':
    main()