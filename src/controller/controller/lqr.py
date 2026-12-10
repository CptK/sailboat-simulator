r"""LQR rudder controller, set up from a per-boat config file.

Like the PID controller, LQR (linear-quadratic regulator) sets the rudder from the heading error and
the yaw rate: one gain turns the boat toward the desired heading, the other damps the turn. The
difference is where the gains come from. Instead of being tuned by hand, they are computed from a
model of how the boat yaws and from weights that say what matters: being off course, turning fast,
or moving the rudder. LQR returns the gains that best balance these for that boat.

The model: the heading $\psi$ changes with the yaw rate $r$, the rudder $\delta$ turns the boat with
an authority that grows with speed $v$, and the water damps the turn:

$$
\dot\psi = r,
\qquad
\dot r = b\, v^{n}\, \delta - a\, r
$$

with $a$ = yaw_damping, $b$ = rudder_authority and $n$ = speed_exponent. The gains $K$ minimize

$$
J = \int_0^\infty \left( q_\psi\, e^2 + q_r\, r^2 + \rho\, \delta^2 \right) dt
$$

with $e$ the heading error and the weights $q_\psi$ = heading_error_weight, $q_r$ = yaw_rate_weight
and $\rho$ = rudder_weight. Raising $q_\psi$ steers back harder, raising $q_r$ turns more smoothly
with less overshoot, and raising $\rho$ makes the rudder gentler. Only the ratios matter. The
rudder is then

$$
\delta = -K \begin{bmatrix} \psi \\ r \end{bmatrix} + V \psi_d
$$

where the feedforward gain $V$ makes the heading settle exactly on the desired heading $\psi_d$.

In matrix form, as LQRController stores it: the state is $x = [\psi, r]^T$, the model is
$\dot x = A x + B \delta$ with the heading read out as $\psi = C x$, and the cost weights are
$Q = \mathrm{diag}(q_\psi, q_r)$ and $R = \rho$. Solving the Riccati equation for $P$ gives
$K = R^{-1} B^T P$, and $V$ follows from $A$, $B$, $C$ and $K$. Their attribute docs show each one.

The gains are solved once, at design_speed $v_0$. Since the rudder's authority grows as $v^n$, they
are rescaled every step by $\min\left((v_0 / v)^n,\ g_{\max}\right)$: weaker when faster, stronger
when slower, capped at $g_{\max}$ = max_gain_boost so a nearly stopped boat does not get a huge
gain. The rudder is clipped to max_rudder_angle_deg.

Each boat has a YAML file in resource/lqr/ (mujoco.yaml, unity.yaml, ...) that holds the model, the
weights and the speed scaling. A new boat type is a new file:

    config = load_lqr_config("unity")            # a name in resource/lqr/, or a path
    controller = LQRController(config)
    rudder_deg = controller.compute_action(info)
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

    yaw_damping: float
    """Yaw damping coefficient (1/s)."""
    rudder_authority: float
    """Rudder authority coefficient (rad/s^2 per rad of rudder, per (m/s)^speed_exponent)."""
    speed_exponent: float
    """How rudder authority scales with speed.

    2: the rudder moment works against the boat's inertia; 1: the boat turns about the keel.
    """
    heading_error_weight: float
    """Weight for heading error in the LQR cost function (Q[0, 0])."""
    yaw_rate_weight: float
    """Weight for yaw rate in the LQR cost function (Q[1, 1])."""
    rudder_weight: float
    """Weight for rudder input in the LQR cost function (R)."""
    design_speed: float
    """Speed (m/s) at which the LQR gains are solved."""
    max_gain_boost: float
    """Cap on the boost factor for low-speed rescaling of the gains."""
    max_rudder_angle_deg: float = 45.0
    """Maximum rudder angle (degrees)."""

    @classmethod
    def from_dict(cls, data: dict) -> "LQRConfig":
        """Reads a dictionary and turns it into a `LQRConfig` object"""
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

    Args:
        config: The boat's LQR setup, e.g. from `load_lqr_config`.
    """

    def __init__(self, config: LQRConfig) -> None:
        self.config: LQRConfig = config
        """The boat's config the gains were solved from."""
        c = config

        # The yaw model at the design speed, in MATHEMATICAL convention (state
        # [heading, yaw_rate], counterclockwise positive). The input sign is
        # negative because positive (starboard) rudder yaws the bow clockwise.
        authority = c.rudder_authority * c.design_speed ** c.speed_exponent
        self.A: np.ndarray = np.array([[0.0, 1.0], [0.0, -c.yaw_damping]])
        r"""State matrix (2x2) of the yaw model, state [heading, yaw_rate].

        $A = \begin{bmatrix} 0 & 1 \\ 0 & -a \end{bmatrix}$: the heading integrates the yaw rate,
        and the yaw rate decays with yaw_damping $a$.
        """
        self.B: np.ndarray = np.array([[0.0], [-authority]])
        r"""Input matrix (2x1): the rudder's effect on yaw rate at the design speed.

        $B = \begin{bmatrix} 0 \\ -b\, v_0^{n} \end{bmatrix}$ with rudder_authority $b$,
        design_speed $v_0$ and speed_exponent $n$. Negative because the model counts angles
        counterclockwise, and positive (starboard) rudder turns the bow clockwise.
        """
        self.C: np.ndarray = np.array([[1.0, 0.0]])
        r"""Output matrix (1x2): the tracked output is the heading.

        $C = \begin{bmatrix} 1 & 0 \end{bmatrix}$, so $C x = \psi$.
        """
        self.Q: np.ndarray = np.diag([c.heading_error_weight, c.yaw_rate_weight])
        r"""State cost (2x2, diagonal): heading and yaw rate weights.

        $Q = \begin{bmatrix} q_\psi & 0 \\ 0 & q_r \end{bmatrix}$ with heading_error_weight $q_\psi$
        and yaw_rate_weight $q_r$.
        """
        self.R: np.ndarray = np.array([[c.rudder_weight]])
        r"""Input cost (1x1): rudder weight.

        $R = [\rho]$ with rudder_weight $\rho$.
        """

        self.P: np.ndarray = solve_continuous_are(self.A, self.B, self.Q, self.R)
        r"""Solution (2x2) of the continuous algebraic Riccati equation.

        $A^T P + P A - P B R^{-1} B^T P + Q = 0$. $x^T P x$ is the lowest cost $J$ reachable from
        state $x$; the gains follow from it.
        """
        self.K: np.ndarray = solve(self.R, self.B.T @ self.P)
        r"""State feedback gain (1x2): heading and yaw rate gains.

        $K = R^{-1} B^T P$; the rudder is $\delta = -K x + V \psi_d$. The first entry steers toward
        the heading, the second damps the yaw rate.
        """
        closed_loop = self.A - self.B @ self.K
        self.V: np.ndarray = np.linalg.inv(-self.C @ np.linalg.inv(closed_loop) @ self.B)
        r"""Reference feedforward gain (1x1): makes the heading settle on the desired heading.

        $V = \left(-C (A - B K)^{-1} B\right)^{-1}$: the inverse of the closed loop's steady-state
        gain, so that a constant $\psi_d$ is reached without offset.
        """

    def describe(self) -> str:
        """One line with the design speed, the gains K and the closed-loop poles, for logs."""
        poles = np.linalg.eigvals(self.A - self.B @ self.K)
        return (f"LQR at {self.config.design_speed} m/s: K={np.round(self.K.ravel(), 4)}, "
                f"closed-loop poles={np.round(poles, 3)}")

    def compute_action(self, info: ControllerInfo, dt: float = 0.01) -> float:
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
