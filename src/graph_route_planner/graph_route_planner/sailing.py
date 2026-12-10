r"""The boat's sailing model: wind direction, polar diagram, leg costs.

The planner needs one number per leg: how long it takes. That depends on the leg's angle to the
wind, and this model supplies it.

**Polar diagram.** A sailboat's speed depends on the angle $\alpha$ between its heading and the
direction the wind comes from ($0$ = dead upwind, $180°$ = dead downwind). The model uses a fixed,
typical shape, with $\alpha_0$ the no-go half-angle (`no_go_deg`, 45° by default):

$$
v(\alpha) =
\begin{cases}
0 & \alpha < \alpha_0 \quad \text{(no-go zone)} \\
5 + 3\,\dfrac{\alpha - \alpha_0}{90° - \alpha_0} & \alpha_0 \le \alpha \le 90° \quad
    \text{(close-hauled to beam reach)} \\
8 + 2\,\dfrac{\alpha - 90°}{45°} & 90° < \alpha \le 135° \quad \text{(broad reach)} \\
10 - 2\,\dfrac{\alpha - 135°}{45°} & \alpha > 135° \quad \text{(running)}
\end{cases}
$$

The speeds are nominally knots, but only their ratios matter: the wind's strength is not
modelled, so the planner compares legs, it does not predict arrival times. A leg's time is its
length in metres divided by $v$, in those units.

**Tacking.** A leg inside the no-go zone cannot be sailed directly. The graph never contains
one: it only offers sailable legs, so a route upwind tacks through its own waypoints. For an
estimate across such a leg (the node's remaining time from the boat to its next waypoint), the
boat is assumed to zigzag at the angle $\alpha^*$ that makes the most progress upwind, the best
velocity made good $\text{VMG}^* = \max_\alpha v(\alpha) \cos\alpha$. A leg of length $d$ at
angle $\alpha$ off the wind then takes $d \cos\alpha / \text{VMG}^*$.

**Units and frames.** Positions are (east, north) metres, as map_loader projects them; bearings
are compass degrees, the direction the wind comes **from**.

Most methods come in pairs: an array form (`sailing_times`, `headings_are_sailable`, ...) that
the graph builder calls on hundreds of thousands of legs at once, and a scalar wrapper
(`sailing_time`, `heading_is_sailable`, ...) for one leg. The model is an object rather than
module constants so that a process can plan for more than one wind at a time, and so tests can
vary the wind without patching globals.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

Vector = tuple[float, float]
"""A direction (east, north), e.g. a unit vector; north is (0, 1), so bearing 0 points along +y."""

Point = tuple[float, float]
"""A position (east, north) in metres, as map_loader projects the maps."""


@dataclass
class SailingModel:
    """Boat performance as a function of heading relative to the wind; see the module docs.

    Build it from a compass bearing with `from_bearing`, or from a vector with the constructor.
    """

    wind_from: Vector = (0.0, 1.0)
    """Unit vector towards where the wind comes from, i.e. the heading that is dead upwind.

    Normalized on construction. The default (0, 1) is a northerly: wind from the top of the map.
    """
    no_go_deg: float = 45.0
    """Half-angle of the no-go zone in degrees, in (0, 90).

    Headings closer to the wind than this cannot be sailed directly and must be tacked.
    """

    optimal_tack_angle: float = field(init=False)
    """The upwind angle with the best VMG, in radians (computed, not a constructor argument)."""
    optimal_vmg: float = field(init=False)
    """The best velocity made good straight upwind, in polar speed units (computed)."""

    def __post_init__(self) -> None:
        """Normalizes `wind_from`, checks `no_go_deg` and computes the best tacking angle."""
        norm = math.hypot(*self.wind_from)
        if norm < 1e-9:
            raise ValueError("wind_from must be a non-zero vector")
        self.wind_from = (self.wind_from[0] / norm, self.wind_from[1] / norm)
        if not 0.0 < self.no_go_deg < 90.0:
            raise ValueError(f"no_go_deg must be in (0, 90), got {self.no_go_deg}")
        self.optimal_tack_angle, self.optimal_vmg = self._best_upwind_angle()

    @classmethod
    def from_bearing(cls, wind_bearing_deg: float, no_go_deg: float = 45.0) -> SailingModel:
        """Build a model from the compass bearing the wind blows *from*.

        Args:
            wind_bearing_deg: Bearing in degrees, 0 = north, clockwise. This is
                the convention used elsewhere in the sailboat stack.
            no_go_deg: Half-angle of the no-go zone in degrees.

        Returns:
            A model whose ``wind_from`` matches that bearing.
        """
        r = math.radians(wind_bearing_deg)
        return cls(wind_from=(math.sin(r), math.cos(r)), no_go_deg=no_go_deg)

    @property
    def no_go_rad(self) -> float:
        """The no-go half-angle in radians."""
        return math.radians(self.no_go_deg)

    @property
    def wind_bearing_deg(self) -> float:
        """The compass bearing the wind blows from: 0 = north, clockwise.

        Always in [0, 360). A northerly built from a bearing of exactly 360
        leaves atan2 a hair below zero, and the modulo would wrap that to
        359.999..., which rounds to 360.0 — reporting north as "360°".
        """
        bearing = math.degrees(math.atan2(self.wind_from[0], self.wind_from[1])) % 360.0
        return 0.0 if bearing > 360.0 - 1e-9 else bearing

    @property
    def blowing_towards(self) -> Vector:
        """Unit vector in the direction the wind blows, i.e. downwind."""
        return (-self.wind_from[0], -self.wind_from[1])

    def polar_speeds(self, alpha: ArrayLike) -> np.ndarray:
        """Boat speed for headings ``alpha`` radians off the wind.

        The shape is a typical sailboat's: nothing in the no-go zone, ramping
        up close-hauled, fastest on a reach, slightly slower running (the formula
        is in the module docs).

        This is the array form and the only implementation; `polar_speed` is a
        wrapper over it. Planning evaluates the polar once per graph edge, and
        on a fine grid that is hundreds of thousands of edges, so the loop
        belongs in numpy rather than in Python.

        Args:
            alpha: Angles between heading and the wind-from direction, in
                radians. 0 is dead upwind, pi is dead downwind. Any shape.

        Returns:
            Speeds in knots, same shape as `alpha`. Only ratios matter.
        """
        deg = np.degrees(np.asarray(alpha, dtype=float))
        speed = np.zeros(deg.shape, dtype=float)

        close = (deg >= self.no_go_deg) & (deg <= 90.0)
        reach = (deg > 90.0) & (deg <= 135.0)
        run = deg > 135.0

        # Each branch is evaluated only where its mask holds, so the no-go zone
        # cannot divide by a zero span and the ramps stay in their own domain.
        span = 90.0 - self.no_go_deg
        np.divide(deg - self.no_go_deg, span, out=speed, where=close)
        speed = np.where(close, 5.0 + 3.0 * speed, speed)          # 5 -> 8, close-hauled
        speed = np.where(reach, 8.0 + 2.0 * (deg - 90.0) / 45.0, speed)   # 8 -> 10, reaching
        speed = np.where(run, 10.0 - 2.0 * (deg - 135.0) / 45.0, speed)   # 10 -> 8, running
        return speed

    def polar_speed(self, alpha: float) -> float:
        """Boat speed for a single heading ``alpha`` radians off the wind.

        Args:
            alpha: Angle off the wind-from direction, in radians.

        Returns:
            Speed in knots.
        """
        return float(self.polar_speeds(alpha))

    def _deltas(
        self, u: ArrayLike, v: ArrayLike
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Leg vectors and lengths for arrays of endpoints.

        Args:
            u: Leg starts, shape (..., 2).
            v: Leg ends, shape (..., 2).

        Returns:
            ``(dx, dy, dist)``, each with the leading shape of the inputs.
        """
        u = np.asarray(u, dtype=float)
        v = np.asarray(v, dtype=float)
        dx = v[..., 0] - u[..., 0]
        dy = v[..., 1] - u[..., 1]
        return dx, dy, np.hypot(dx, dy)

    def angles_off_wind(self, u: ArrayLike, v: ArrayLike) -> np.ndarray:
        """Angles between the headings u->v and the wind-from direction.

        Args:
            u: Leg starts, shape (..., 2).
            v: Leg ends, shape (..., 2).

        Returns:
            Angles in radians in [0, pi]; 0 for zero-length legs.
        """
        dx, dy, dist = self._deltas(u, v)
        moving = dist >= 1e-9
        scale = np.where(moving, dist, 1.0)
        dot = (dx / scale) * self.wind_from[0] + (dy / scale) * self.wind_from[1]
        # A zero-length leg has no heading; clipping sends it to acos(1) = 0,
        # matching the degenerate case the scalar form special-cased.
        return np.arccos(np.clip(np.where(moving, dot, 1.0), -1.0, 1.0))

    def angle_off_wind(self, u: Point, v: Point) -> float:
        """Angle between the heading u->v and the wind-from direction.

        Args:
            u: Leg start, ``(east, north)`` in metres.
            v: Leg end, ``(east, north)`` in metres.

        Returns:
            Angle in radians in [0, pi]; 0 for a zero-length leg.
        """
        return float(self.angles_off_wind(u, v))

    def headings_are_sailable(self, u: ArrayLike, v: ArrayLike) -> np.ndarray:
        """Which of the headings u->v lie outside the no-go zone.

        Args:
            u: Leg starts, shape (..., 2).
            v: Leg ends, shape (..., 2).

        Returns:
            Boolean array. Zero-length legs are sailable: staying put needs no
            heading at all.
        """
        _, _, dist = self._deltas(u, v)
        return (self.angles_off_wind(u, v) >= self.no_go_rad) | (dist < 1e-9)

    def heading_is_sailable(self, u: Point, v: Point) -> bool:
        """Whether the direct heading u->v lies outside the no-go zone.

        Args:
            u: Leg start, ``(east, north)`` in metres.
            v: Leg end, ``(east, north)`` in metres.

        Returns:
            True if the leg can be sailed without tacking.
        """
        return bool(self.headings_are_sailable(u, v))

    def sailing_times(self, u: ArrayLike, v: ArrayLike) -> np.ndarray:
        """Times to sail u->v, tacking where the heading is in the no-go zone.

        Args:
            u: Leg starts, shape (..., 2).
            v: Leg ends, shape (..., 2).

        Returns:
            Travel times in metres per polar speed unit (only ratios matter), 0 for
            zero-length legs.
        """
        _, _, dist = self._deltas(u, v)
        alpha = self.angles_off_wind(u, v)
        speed = self.polar_speeds(alpha)

        direct = speed > 0.0
        time = np.zeros(np.shape(dist), dtype=float)
        np.divide(dist, speed, out=time, where=direct)

        # No-go zone: the boat must tack. Decomposing the tack legs so their
        # lateral components cancel gives an effective speed towards v, which is
        # optimal_vmg / cos(alpha) — so the time is dist * cos(alpha) / vmg.
        if self.optimal_vmg > 0.0:
            tacked = ~direct
            time = np.where(tacked, dist * np.cos(alpha) / self.optimal_vmg, time)

        return np.where(dist < 1e-9, 0.0, time)

    def sailing_time(self, u: Point, v: Point) -> float:
        """Time to sail from u to v, tacking if the heading is in the no-go zone.

        Args:
            u: Leg start, ``(east, north)`` in metres.
            v: Leg end, ``(east, north)`` in metres.

        Returns:
            Travel time in metres per polar speed unit (only ratios matter).
        """
        return float(self.sailing_times(u, v))

    def _best_upwind_angle(self) -> tuple[float, float]:
        """Find the close-hauled angle maximising velocity made good upwind.

        Tries every whole degree from the no-go angle up to 89°.

        Returns:
            ``(angle_rad, vmg)`` for the best upwind angle.
        """
        angles = np.radians(np.arange(int(self.no_go_deg), 90, dtype=float))
        if angles.size == 0:
            return self.no_go_rad, 0.0

        vmg = self.polar_speeds(angles) * np.cos(angles)
        best = int(np.argmax(vmg))          # first maximum wins, as the loop did
        if vmg[best] <= 0.0:
            return self.no_go_rad, 0.0
        return float(angles[best]), float(vmg[best])
