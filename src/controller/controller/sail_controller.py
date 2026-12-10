"""Sail controller: trims the sail in steps from the wind angle relative to the bow.

A sail works best at a certain angle to the wind: pulled in tight when the boat sails close to the
wind, so it acts like a wing, and let out when the wind comes from behind, so it catches the wind
like a parachute. This controller picks the sail angle from a lookup table on the angle between
the bow and the direction the wind comes from (0° head to wind, 180° wind from astern):

| Wind angle from the bow | Point of sail  | Sail angle |
|-------------------------|----------------|------------|
| below 50°               | close-hauled   | 20°        |
| 50° to 80°              | close reach    | 35°        |
| 80° to 120°             | beam reach     | 50°        |
| 120° to 150°            | broad reach    | 70°        |
| 150° and more           | running        | 85°        |

The angle uses the true wind, not the apparent wind: the boat's own motion is not included. The
sail angle is how far the boom may swing out, 0° centered to 90° fully out; the boom goes to
leeward on its own, so which side the wind comes from does not matter.

Stall recovery: when the boat is nearly stopped (below 0.5 m/s) inside the no-go zone (within 40°
of head to wind), the sail is opened to 60°, so it catches wind as soon as the bow falls off
instead of holding the boat in irons. Between 40° and 50° a slow boat is still on a sailable
close-hauled course and keeps the normal tight trim.
"""

import numpy as np


class SailController:
    """
    Sail angle from a lookup table on the wind angle relative to the bow; see the module docs.

    Unit conventions:
        Input: All angles in RADIANS
        Output: sail_angle in DEGREES [0, 90]
    """

    def compute_sail_angle(
        self, wind_angle: float, boat_heading: float, boat_speed: float | None = None
    ) -> float:
        """
        Compute sail angle command based on apparent wind angle.

        Args:
            wind_angle: Direction the wind comes from, in RADIANS (global frame, nautical).
            boat_heading: Boat heading in RADIANS (global frame, nautical).
            boat_speed: Boat speed in m/s (optional, for stall recovery).

        Returns:
            sail_angle_deg: Sail angle command in degrees [0, 90].
        """
        # Apparent wind angle relative to boat heading
        apparent_wind_angle = wind_angle - boat_heading
        # Normalize to [-pi, pi]
        apparent_wind_angle = (apparent_wind_angle + np.pi) % (2 * np.pi) - np.pi
        apparent_wind_deg = abs(np.degrees(apparent_wind_angle))

        # Stall recovery: if stuck in irons, open sail to catch wind when bow falls off.
        # Only inside the no-go zone (within 40° of head-to-wind) - a close-hauled
        # course at 40-50° is sailable and just needs normal tight trim.
        if boat_speed is not None and boat_speed < 0.5 and apparent_wind_deg < 40:
            return 60.0

        # Sail angle based on apparent wind angle
        # Close-hauled (< 50°): tight
        # Close reach (50-80°): moderate
        # Beam reach (80-120°): eased
        # Broad reach (120-150°): loose
        # Running (> 150°): fully eased
        if apparent_wind_deg < 50:
            sail_angle_deg = 20.0
        elif apparent_wind_deg < 80:
            sail_angle_deg = 35.0
        elif apparent_wind_deg < 120:
            sail_angle_deg = 50.0
        elif apparent_wind_deg < 150:
            sail_angle_deg = 70.0
        else:
            sail_angle_deg = 85.0

        return sail_angle_deg