r"""PID rudder controller on heading error, with stall recovery when stuck in irons.

A PID controller sets the rudder $\delta$ from the heading error $e = \psi_d - \psi$ (desired minus
actual heading) in three parts: the proportional term turns harder the further the boat is off
course, the integral term removes an error that persists (e.g. from weather helm), and the
derivative term damps the turn so the boat does not overshoot. The derivative is taken on the yaw
rate $r = \dot\psi$ rather than on the error, so a jump in the desired heading does not kick the
rudder:

$$
\delta = k_p\, e + k_i \int e\, dt - k_d\, s(e)\, r,
\qquad
s(e) = 1 - 0.7 \min(|e|, 1\,\text{rad})
$$

$s(e)$ weakens the damping while the boat is far off course (0.3 at 1 rad or more), so it turns
quickly, and restores it near the target (1.0), so it settles without overshoot. The integral is
clipped to $\pm 0.5$ rad·s against windup, and the rudder to $\pm 45°$.

Stall recovery: when the boat is nearly stopped (below 0.5 m/s) and heads within 50° of the wind,
it is stuck in irons and PID cannot help, since the rudder needs speed to act. The controller then
puts the rudder hard over (45°) toward the desired heading until the bow falls off.

All angles are nautical (clockwise positive), so a positive error, a heading to starboard, gives a
positive (starboard) rudder.
"""
import numpy as np
from controller.utils import ControllerInfo, normalize_angle


class PIDController:
    """
    PID controller for rudder/course following.

    Controls rudder via PID on heading error. Includes stall recovery
    (hard rudder turn when stuck in irons).

    Unit conventions:
        Input (ControllerInfo): All angles in RADIANS, yaw_rate in rad/s
        Output: rudder_angle in DEGREES [-45, 45]

    Args:
        kp: Proportional gain for heading error.
        ki: Integral gain (often 0 works best for boats).
        kd: Derivative gain (damping to prevent overshoot).
    """

    def __init__(self, kp: float = 1.0, ki: float = 0.0, kd: float = 5.0) -> None:
        self.kp: float = kp
        """Proportional gain: rad of rudder per rad of heading error."""
        self.ki: float = ki
        """Integral gain: rad of rudder per rad*s of heading error (often 0 works best)."""
        self.kd: float = kd
        """Derivative gain: rad of rudder per rad/s of yaw rate (damping to prevent overshoot)."""

        self.integral: float = 0.0
        """Integral state: heading error summed over time (rad*s), clipped to [-0.5, 0.5]."""

    def reset(self) -> None:
        """Reset integrator state."""
        self.integral = 0.0

    def compute_action(self, info: ControllerInfo, dt: float = 0.01) -> float:
        """
        Compute rudder angle command.

        Args:
            info: ControllerInfo with angles in RADIANS, yaw_rate in rad/s.
            dt: Time step in seconds for integral/derivative calculation.

        Returns:
            rudder_angle_deg: Rudder command in degrees [-45, 45].
        """
        # All internal calculations in radians
        course_error = normalize_angle(info.boat_heading - info.desired_heading)

        # heading_error = target - heading = -course_error
        heading_error = -course_error

        # Wind angle relative to boat heading (for sail trim)
        apparent_wind_angle = normalize_angle(info.wind_angle - info.boat_heading)
        apparent_wind_deg = abs(np.degrees(apparent_wind_angle))

        # --- Stall recovery ---
        # If stuck in irons (slow + pointing into wind), override to recovery mode
        if info.boat_speed < 0.5 and apparent_wind_deg < 50:
            # Turn toward the desired course (shorter path)
            # In nautical convention (clockwise positive):
            # heading_error > 0 means target is to starboard (right), need positive rudder
            # heading_error < 0 means target is to port (left), need negative rudder
            turn_sign = np.sign(heading_error) if heading_error != 0 else 1.0
            rudder_deg = turn_sign * 45.0  # Hard over toward target
            return float(rudder_deg)

        # --- Normal PID control ---
        self.integral += heading_error * dt
        self.integral = float(np.clip(self.integral, -0.5, 0.5))  # anti-windup

        # Dynamic D: low damping when far (turn fast), high damping when close (stable)
        error_magnitude = min(abs(heading_error), 1.0)  # cap at 1 radian (~57°)
        d_scale = 1.0 - 0.7 * error_magnitude  # 1.0 when on target, 0.3 when far off

        # PID output is desired rudder angle (radians, then converted to degrees)
        # No negation: nautical convention (clockwise positive) matches rudder convention
        rudder_desired = (
            self.kp * heading_error +
            self.ki * self.integral -
            self.kd * info.boat_yaw_rate * d_scale
        )
        rudder_desired_deg = np.degrees(rudder_desired)
        rudder_desired_deg = np.clip(rudder_desired_deg, -45.0, 45.0)

        return float(rudder_desired_deg)
