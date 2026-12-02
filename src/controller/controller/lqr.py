"""LQR rudder controller, set up from a per-boat config file.

Each boat has a YAML file in resource/lqr/ (mujoco.yaml, unity.yaml, ...) that
holds everything the controller needs: the boat's yaw model, the LQR weights
and how the gains scale with speed. A new boat type is a new file:

    config = load_lqr_config("unity")            # a name in resource/lqr/, or a path
    controller = LQRController(config)
    rudder_deg = controller.compute_action(info)

The yaw model the gains are solved against:

    heading_dot  = yaw_rate
    yaw_rate_dot = rudder_authority * speed^speed_exponent * rudder - yaw_damping * yaw_rate
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.linalg import solve, solve_continuous_are

from controller.utils import ControllerInfo, normalize_angle


@dataclass(frozen=True)
class LQRConfig:
    """One boat's LQR setup; the fields are documented in resource/lqr/mujoco.yaml."""

    yaw_damping: float              # 1/s
    rudder_authority: float         # rad/s^2 per rad of rudder, per (m/s)^speed_exponent
    speed_exponent: float           # 2: rudder moment against inertia, 1: turns about the keel
    heading_error_weight: float     # Q[0, 0]
    yaw_rate_weight: float          # Q[1, 1]
    rudder_weight: float            # R
    design_speed: float             # m/s the gains are solved at
    max_gain_boost: float           # cap on the low-speed rescaling
    max_rudder_angle_deg: float = 45.0

    @classmethod
    def from_dict(cls, data: dict) -> "LQRConfig":
        plant, weights = data["plant"], data["weights"]
        return cls(
            yaw_damping=float(plant["yaw_damping"]),
            rudder_authority=float(plant["rudder_authority"]),
            speed_exponent=float(plant["speed_exponent"]),
            heading_error_weight=float(weights["heading_error"]),
            yaw_rate_weight=float(weights["yaw_rate"]),
            rudder_weight=float(weights["rudder"]),
            design_speed=float(data["design_speed"]),
            max_gain_boost=float(data["max_gain_boost"]),
            max_rudder_angle_deg=float(data.get("max_rudder_angle_deg", 45.0)),
        )


def config_dir() -> Path:
    """resource/lqr/: in the source tree, else in the installed package's share directory."""
    source = Path(__file__).resolve().parents[1] / "resource" / "lqr"
    if source.is_dir():
        return source
    from ament_index_python.packages import get_package_share_directory
    return Path(get_package_share_directory("controller")) / "resource" / "lqr"


def load_lqr_config(name_or_path: str | Path) -> LQRConfig:
    """A config by name ("mujoco", "unity": resource/lqr/<name>.yaml) or by path to a YAML file."""
    path = Path(name_or_path)
    if path.suffix not in (".yaml", ".yml"):
        path = config_dir() / f"{name_or_path}.yaml"
    if not path.is_file():
        known = ", ".join(sorted(p.stem for p in config_dir().glob("*.yaml")))
        raise FileNotFoundError(f"no LQR config {name_or_path!r} ({path}); known: {known}")
    return LQRConfig.from_dict(yaml.safe_load(path.read_text()))


class LQRController:
    """
    Rudder from state feedback on heading and yaw rate, gains solved once from an LQRConfig.

    Unit conventions:
        Input: All angles in RADIANS, yaw_rate in rad/s
        Output: rudder_angle in DEGREES [-max_rudder_angle_deg, max_rudder_angle_deg]
    """

    def __init__(self, config: LQRConfig):
        self.config = config
        c = config

        # The yaw model at the design speed, in MATHEMATICAL convention (state
        # [heading, yaw_rate], counterclockwise positive). The input sign is
        # negative because positive (starboard) rudder yaws the bow clockwise.
        authority = c.rudder_authority * c.design_speed ** c.speed_exponent
        self.A = np.array([[0.0, 1.0], [0.0, -c.yaw_damping]])
        self.B = np.array([[0.0], [-authority]])
        self.C = np.array([[1.0, 0.0]])             # we track heading
        self.Q = np.diag([c.heading_error_weight, c.yaw_rate_weight])
        self.R = np.array([[c.rudder_weight]])

        self.P = solve_continuous_are(self.A, self.B, self.Q, self.R)
        self.K = solve(self.R, self.B.T @ self.P)
        self.V = np.linalg.inv(-self.C @ np.linalg.inv(self.A - self.B @ self.K) @ self.B)

    def describe(self) -> str:
        poles = np.linalg.eigvals(self.A - self.B @ self.K)
        return (f"LQR at {self.config.design_speed} m/s: K={np.round(self.K.ravel(), 4)}, "
                f"closed-loop poles={np.round(poles, 3)}")

    def compute_action(self, info: ControllerInfo, dt=0.01) -> float:
        """
        Compute rudder angle command.

        Args:
            info: ControllerInfo with angles in RADIANS (NAUTICAL convention: 0=North).
                  yaw_rate in rad/s (nautical convention: clockwise positive).
            dt: Time step in seconds (not used in LQR but kept for interface consistency).

        Returns:
            rudder_angle_deg: Rudder command in degrees.

        Note:
            This controller expects inputs in NAUTICAL convention (same as PID controller)
            but internally converts to MATHEMATICAL convention for computation, since
            the A, B matrices are in math convention.
        """
        # Convert from nautical (0=North) to math (0=East) convention
        # Math convention: 0=East, counterclockwise positive
        boat_heading_math = (np.pi/2 - info.boat_heading) % (2 * np.pi)
        desired_heading_math = (np.pi/2 - info.desired_heading) % (2 * np.pi)
        # Negate yaw_rate for math convention (counterclockwise positive)
        yaw_rate_math = -info.boat_yaw_rate

        heading_error = normalize_angle(desired_heading_math - boat_heading_math)
        desired_heading_wrapped = boat_heading_math + heading_error

        state = np.array([[boat_heading_math], [yaw_rate_math]])
        desired_output = np.array([[desired_heading_wrapped]])

        u = -self.K @ state + self.V @ desired_output

        # Hold the loop gain constant across speeds: rudder authority grows as
        # speed^speed_exponent, so gains right at the design speed would be too
        # hot faster and too soft slower.
        c = self.config
        speed = info.boat_speed if info.boat_speed is not None else c.design_speed
        boost = (c.design_speed / max(speed, 1e-3)) ** c.speed_exponent
        u = u * min(boost, c.max_gain_boost)

        rudder_angle_deg = np.rad2deg(u.item())
        return float(np.clip(rudder_angle_deg, -c.max_rudder_angle_deg, c.max_rudder_angle_deg))
