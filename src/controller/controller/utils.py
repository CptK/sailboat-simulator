"""The controllers' shared input, ControllerInfo, and an angle helper.

The rudder and sail controllers do not read ROS messages: they get the boat's state, the wind and
the desired heading in one ControllerInfo, with every angle in radians and nautical (0 = North,
clockwise positive). Whoever drives a controller fills it in:

- The controller node keeps one ControllerInfo and updates its fields as messages arrive, converting
  the messages' degrees to radians; it starts a control step only once no field is missing
  (`is_complete`).
- The protocol bots (sim_protocol.pilot) build a new one every step, with just the fields the rudder
  controller needs.

The fields are validated when a ControllerInfo is created (angles in [0, 2π], wind speed not
negative), but not when a field is assigned later, so the node's updates are not checked.
"""

from pydantic import BaseModel, field_validator
import numpy as np


class ControllerInfo(BaseModel):
    """
    Input for the controllers: boat state, wind and desired heading, angles in RADIANS.

    Every field starts as None (not received yet); `is_complete` tells when all are set. Angles are
    nautical: 0 = North, π/2 = East, clockwise positive.
    """

    boat_x: float | None = None
    """Position x in meters (world frame)."""
    boat_y: float | None = None
    """Position y in meters (world frame)."""
    boat_heading: float | None = None
    """Heading in radians [0, 2π), 0 = North, π/2 = East."""
    boat_vel_x: float | None = None
    """Velocity x in m/s (world frame)."""
    boat_vel_y: float | None = None
    """Velocity y in m/s (world frame)."""
    boat_speed: float | None = None
    """Speed in m/s, the magnitude of the velocity."""
    boat_yaw_rate: float | None = None
    """Yaw rate in rad/s, clockwise positive (turning to starboard)."""
    wind_angle: float | None = None
    """Direction the wind comes FROM, in radians [0, 2π), 0 = from North."""
    wind_speed: float | None = None
    """Wind speed in m/s, not negative."""
    desired_heading: float | None = None
    """Heading to steer, in radians [0, 2π)."""

    def is_complete(self) -> bool:
        """True once every field is set, i.e. none is still None."""
        for value in self.model_dump().values():
            if value is None:
                return False
        return True

    def reset(self) -> None:
        """Sets every field back to None, as if nothing had been received."""
        for key in self.model_dump().keys():
            setattr(self, key, None)

    @field_validator('boat_heading', 'wind_angle', 'desired_heading')
    @classmethod
    def validate_angle(cls, v: float | None) -> float | None:
        """Rejects an angle outside [0, 2π] radians, e.g. one still in degrees."""
        if v is not None and not (0.0 <= v <= 2 * np.pi):
            raise ValueError('Angle must be within [0, 2*pi) radians')
        return v

    @field_validator('wind_speed')
    @classmethod
    def validate_wind_speed(cls, v: float | None) -> float | None:
        """Rejects a negative wind speed."""
        if v is not None and v < 0.0:
            raise ValueError('wind_speed must be non-negative')
        return v


def normalize_angle(angle: float) -> float:
    """
    Normalize angle to [-π, π] radians.

    Used for the difference of two angles, e.g. a heading error: it turns 350° - 10° into -20°,
    the shorter way round.

    Args:
        angle: Angle in radians (any value)

    Returns:
        Equivalent angle in radians within [-π, π]
    """
    while angle > np.pi:
        angle -= 2 * np.pi
    while angle < -np.pi:
        angle += 2 * np.pi
    return angle