"""The forces on the boat: sail, rudder and hull, computed fresh for every physics step.

MuJoCo moves the boat; this module says what pushes it. compute_total_forces is the entry point,
called by SailboatSimulation before each step with the boat's state, the wind and the sheet. It
returns forces and torques that the simulation applies to the boat's joints.

## The sail

The sheet is a limit, not a spring: the sail angle says how far the boom may swing out, and the
wind swings it there. The boom swings freely towards the luffing position until the sheet goes
taut. Only a sail filled against a taut sheet drives the boat.

Its lift and drag follow the angle of attack, between the apparent wind and the boom. Lift peaks
at 25° and falls to nothing at 90°, while drag grows with the angle. Past 90° the sail only
drags. The sideways part of the sail force also heels the boat and gives it weather helm.

Within 40° of head to wind (the no-go zone, judged on the *true* wind) the sail luffs and gives
no drive. The boat drifts back slowly and falls off: towards the side the boom is held to if it
is out more than 10°, otherwise away from the wind. That is how a boat stuck in irons gets out.

## The rudder and the hull

The rudder turns the boat with a force proportional to v|v| of the water flowing past it along
the hull. Steering therefore reverses when the boat moves backwards, and does nothing below
0.05 m/s. The hull drags quadratically, 200 times harder sideways than forwards (the keel), and
damps turning.

## Units and frames

Everything here is in the world frame and the *mathematical* convention: x east, y north, angles
in radians from east, counterclockwise. The exceptions are the rudder and sail angles, which stay
in degrees as commanded. SailboatSimulation converts to compass degrees at its boundary (see the
Conventions page). Forces are nominally newtons and torques newton-metres, but the
coefficients were tuned for believable behaviour, not measured on a real boat.
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class PhysicsParams:
    """The coefficients of the force model; the defaults are the simulated boat."""

    air_density: float = 1.225
    """kg/m³."""

    sail_area: float = 10.0
    """m²."""
    lift_coefficient: float = 1.2
    """Scales the sail's lift curve; its peak, at 25° angle of attack, is about 1.2 × 0.77."""
    drag_coefficient: float = 0.1
    """The sail's drag at small angles of attack, below the lift peak."""

    water_density: float = 1000.0
    """kg/m³."""
    rudder_area: float = 0.2
    """m²."""
    rudder_cl: float = 1.0
    """Rudder lift per sin(rudder angle)."""
    rudder_arm: float = 1.1
    """Metres from the rudder to the boat's centre of rotation."""

    drag_forward: float = 10.0
    """Hull drag per (m/s)² along the hull."""
    drag_lateral: float = 2000.0
    """Hull drag per (m/s)² across it: the keel. The high ratio lets the boat sail upwind."""

    yaw_damping: float = 150.0
    """Turning resistance per rad/s of yaw rate."""

    sail_ce_aft: float = -0.3
    """The sail's centre of effort, in metres aft of the boat's centre (negative): weather helm."""
    sail_ce_height: float = 2.0
    """Height of the sail's centre of effort above the waterline, in metres: heel."""
    keel_clr_aft: float = -0.2
    """The keel's centre of lateral resistance, in metres aft of the boat's centre (negative)."""

    no_go_zone: float = np.radians(140)
    """The bow's angle from the downwind direction beyond which the sail luffs, in radians.

    140° means within 40° of head to wind.
    """


@dataclass
class BoatState:
    """What the forces depend on, read from MuJoCo every step (mathematical convention)."""

    heading: float
    """Yaw in radians: 0 = east, counterclockwise."""
    velocity: np.ndarray
    """[vx, vy, vz] in the world frame, m/s."""
    boom_angle: float
    """Radians; + = boom out to starboard."""
    rudder_angle: float
    """Degrees; + turns the boat to starboard."""
    yaw_rate: float
    """rad/s, counterclockwise."""


@dataclass
class WindState:
    """The true wind."""

    direction: float
    """Where the wind blows from, in radians: 0 = from the east, counterclockwise."""
    speed: float
    """m/s."""


@dataclass
class SailControl:
    """The sheet."""

    sail_angle: float
    """How far the boom may swing out, in degrees: 0 = sheeted in, 90 = fully out."""


@dataclass
class Forces:
    """Forces and torques for the boat's joints; all zero by default."""

    fx: float = 0.0
    """Force towards east (world x)."""
    fy: float = 0.0
    """Force towards north (world y)."""
    yaw: float = 0.0
    """Torque about the vertical, counterclockwise."""
    roll: float = 0.0
    """Heeling torque."""
    boom: float = 0.0
    """Torque on the boom's hinge."""


def get_wind_vector(wind: WindState) -> np.ndarray:
    """The wind's velocity, pointing where it blows *to*.

    Args:
        wind: The true wind.

    Returns:
        [vx, vy, 0] in m/s.
    """
    return np.array([
        -wind.speed * np.cos(wind.direction),
        -wind.speed * np.sin(wind.direction),
        0.0
    ])


def get_boat_speed(boat: BoatState) -> float:
    """The boat's speed over ground, in m/s (horizontal only)."""
    return np.linalg.norm(boat.velocity[:2])


def normalize_angle(angle: float) -> float:
    """The same angle in [-pi, pi], in radians."""
    return np.arctan2(np.sin(angle), np.cos(angle))


def compute_sail_forces(
    boat: BoatState,
    wind: WindState,
    sail: SailControl,
    params: PhysicsParams
) -> Forces:
    """The sail's forces on the boat and the wind's torque on the boom.

    Lift is perpendicular to the apparent wind and drag along it, both from the angle of attack;
    see the module docstring for the sheet, the no-go zone and how the boat gets out of irons.
    Nothing below 0.1 m/s of apparent wind.

    Args:
        boat: The boat's state.
        wind: The true wind.
        sail: The sheet.
        params: The coefficients.

    Returns:
        fx, fy, yaw (weather helm, or falling off in irons), roll (heel) and boom.
    """
    forces = Forces()

    wind_vec = get_wind_vector(wind)

    # Apparent wind (wind relative to moving boat)
    apparent_wind = wind_vec - boat.velocity
    apparent_speed = np.linalg.norm(apparent_wind[:2])

    if apparent_speed < 0.1:
        return forces

    # Apparent wind angle in world frame (direction wind is blowing TO)
    apparent_wind_angle = np.arctan2(apparent_wind[1], apparent_wind[0])

    # Sail angle directly specifies max boom swing (0=tight, 90=fully out)
    max_sail_angle = np.radians(sail.sail_angle)

    # === BOOM PHYSICS ===
    # The sheet is a LIMIT, not a spring. The wind pushes the boom freely
    # until the sheet goes taut (boom reaches max_sail_angle).

    # Sail chord direction in world frame (boom points aft from mast)
    sail_chord_angle = boat.heading + np.pi + boat.boom_angle

    # Angle of attack: angle between apparent wind and sail chord
    angle_of_attack = normalize_angle(apparent_wind_angle - sail_chord_angle)
    aoa_magnitude = abs(angle_of_attack)

    # Wind torque on the boom is proportional to the wind component normal to
    # the sail (sin of angle of attack). With a slack sheet the boom therefore
    # settles at the luffing position (AoA = 0, sail streaming with the wind)
    # instead of being driven past it to the sheet limit and backwinded.
    wind_pressure = 0.5 * params.air_density * apparent_speed ** 2
    wind_torque_on_boom = (
        wind_pressure * params.sail_area * 0.8 * np.sin(angle_of_attack)
    )

    boom_sign = np.sign(boat.boom_angle)
    wind_pushes_outward = np.sign(wind_torque_on_boom) == boom_sign

    # Apply boom torque
    if abs(boat.boom_angle) >= max_sail_angle and wind_pushes_outward:
        # Sheet is taut - boom can't swing further out
        # Apply small restoring force to keep it at limit (sheet tension)
        sheet_tension = (abs(boat.boom_angle) - max_sail_angle) * 200
        forces.boom = -sheet_tension * boom_sign
    else:
        # Sheet is slack - boom swings freely toward the luffing position
        forces.boom = wind_torque_on_boom

    # The sail only drives the boat when it is filled against a taut sheet
    sheet_is_taut = (
        abs(boat.boom_angle) >= max_sail_angle * 0.95 and wind_pushes_outward
    )

    # === SAIL FORCE ON BOAT ===
    # Only generate propulsive force when sheet is taut (boom at limit)
    # and we're not in the no-go zone

    # The no-go zone is evaluated on TRUE wind: apparent wind always shifts
    # forward as the boat accelerates, so an apparent-wind test would stall a
    # boat sailing a perfectly good close-hauled course. Whether a course is
    # sailable is a true-wind property. (0 = wind from stern, pi = from bow)
    true_wind_to_boat = normalize_angle(wind.direction + np.pi - boat.heading)

    if abs(true_wind_to_boat) > params.no_go_zone:
        # In irons - sail luffs, minimal backward drift but boat turns off wind
        #
        # Real behavior: backward drift is only 1-3% of wind speed (very small)
        # but the boat naturally turns until wind is on beam or stern

        # Backward drag - very small coefficient (0.015) for realistic drift
        # At 12 knots wind, this gives ~0.2-0.3 knots backward drift
        backward_drag = 0.5 * params.air_density * apparent_speed ** 2 * params.sail_area * 0.015
        forces.fx += -backward_drag * np.cos(boat.heading)
        forces.fy += -backward_drag * np.sin(boat.heading)

        # The boom position determines escape direction
        # Sailor holds boom to desired side to turn that way
        if abs(boat.boom_angle) > np.radians(10):
            # Backing yaw: boom to starboard (positive angle) creates force that
            # pushes the starboard-stern backward, turning bow to starboard (negative yaw)
            backing_yaw = -boat.boom_angle * wind_pressure * params.sail_area * 0.15
            forces.yaw += backing_yaw
        else:
            # Boom centered - natural tendency to fall off wind
            # "the wind will force the bow to fall off, forcing the boat into a turn"
            # This comes from asymmetric wind loading on hull and rigging
            if true_wind_to_boat != 0:
                # How far off head-to-wind (0 at head-to-wind, grows as we deviate)
                off_center = np.pi - abs(true_wind_to_boat)  # 0 to 40° in no-go zone
                # Turn away from wind - stronger as we're further off center.
                # Head-to-wind is an unstable equilibrium: wind blowing to
                # +170° rel. (i.e. from just starboard of the bow) must yaw
                # the bow to port (+), so the torque carries the sign of
                # true_wind_to_boat.
                natural_turn = np.sign(true_wind_to_boat) * wind_pressure * off_center * 2.0
                forces.yaw += natural_turn

        return forces

    if not sheet_is_taut:
        # Sheet is slack - sail flaps, no propulsive force on boat
        # (all wind energy goes into swinging the boom)
        return forces

    # Lift and drag coefficients as continuous functions of angle of attack.
    # Real cambered sails generate lift over a wide range of angles:
    # - Peak lift around 20-30° AoA
    # - Gradual decline but still useful lift up to 60-70°
    # - Drag increases with AoA, peaks around 90°
    # - Both go to zero as AoA approaches 180° (wind parallel to sail)

    # Drag: peaks at 90°, zero at 0° and 180°
    cd_base = 1.2 * np.sin(aoa_magnitude)

    # Lift: cambered sail generates lift over wide AoA range
    # Use a curve that peaks around 25-30° and gradually declines
    # but maintains useful lift up to ~70°
    if aoa_magnitude < np.radians(90):
        # Front of sail to wind - normal sailing
        # Lift peaks around 25° then gradually decreases
        peak_aoa = np.radians(25)
        if aoa_magnitude < peak_aoa:
            # Building to peak
            cl = params.lift_coefficient * np.sin(2 * aoa_magnitude)
            cd = params.drag_coefficient + 0.2 * (aoa_magnitude ** 2)
        else:
            # Past peak - gradual decline but maintain useful lift
            # At 25°: full lift, at 90°: zero lift
            decline = (aoa_magnitude - peak_aoa) / (np.radians(90) - peak_aoa)
            cl = params.lift_coefficient * np.sin(2 * peak_aoa) * (1 - decline ** 1.5)
            cd = cd_base
    else:
        # AoA > 90°: wind coming from behind sail chord
        # Still generates some drag force (parachute effect) but no lift
        cl = 0.0
        cd = cd_base

    # Dynamic pressure: q = 0.5 * rho * V²
    dynamic_pressure = 0.5 * params.air_density * apparent_speed ** 2

    # Lift and drag magnitudes
    lift_magnitude = dynamic_pressure * params.sail_area * cl
    drag_magnitude = dynamic_pressure * params.sail_area * cd

    # Force directions
    wind_unit = apparent_wind[:2] / apparent_speed
    if angle_of_attack > 0:
        lift_dir = np.array([-wind_unit[1], wind_unit[0]])  # 90° CCW
    else:
        lift_dir = np.array([wind_unit[1], -wind_unit[0]])  # 90° CW

    # Total force
    force_world = lift_magnitude * lift_dir + drag_magnitude * wind_unit
    forces.fx = force_world[0]
    forces.fy = force_world[1]

    # Convert to boat-local frame for yaw and heel
    cos_h = np.cos(boat.heading)
    sin_h = np.sin(boat.heading)
    force_local_y = -sin_h * force_world[0] + cos_h * force_world[1]

    # Weather helm
    forces.yaw = params.sail_ce_aft * force_local_y * 0.2

    # Heeling moment
    forces.roll = force_local_y * params.sail_ce_height * 0.01

    return forces


def compute_rudder_forces(boat: BoatState, params: PhysicsParams) -> Forces:
    """The rudder's turning moment.

    Hydrodynamic lift proportional to V|V| of the longitudinal flow, so the
    yaw moment reverses when the boat makes sternway (steering in reverse is
    inverted, which is how a real boat backs out of irons).

    Args:
        boat: The boat's state, rudder angle included.
        params: The coefficients.

    Returns:
        Only yaw; nothing below 0.05 m/s along the hull.
    """
    forces = Forces()

    # Signed longitudinal flow over the rudder (negative = making sternway)
    vel_forward = (
        np.cos(boat.heading) * boat.velocity[0] +
        np.sin(boat.heading) * boat.velocity[1]
    )

    if abs(vel_forward) < 0.05:
        return forces

    rudder_angle_rad = np.radians(boat.rudder_angle)

    # Hydrodynamic force: F = 0.5 * rho * V|V| * A * C * sin(angle)
    rudder_force = (
        0.5 * params.water_density * vel_forward * abs(vel_forward) *
        params.rudder_area * params.rudder_cl * np.sin(rudder_angle_rad)
    )

    forces.yaw = -rudder_force * params.rudder_arm
    return forces


def compute_water_drag(boat: BoatState, params: PhysicsParams) -> Forces:
    """The water's resistance to the hull and keel.

    Uses quadratic drag model with different coefficients
    for forward motion vs lateral (keel resists sideways motion).

    Args:
        boat: The boat's state.
        params: The coefficients.

    Returns:
        fx, fy (drag), and yaw (damping plus the keel's pivot effect).
    """
    forces = Forces()
    speed = np.linalg.norm(boat.velocity[:2])

    if speed < 0.001:
        return forces

    cos_h = np.cos(boat.heading)
    sin_h = np.sin(boat.heading)

    # Velocity in boat frame
    vel_forward = cos_h * boat.velocity[0] + sin_h * boat.velocity[1]
    vel_lateral = -sin_h * boat.velocity[0] + cos_h * boat.velocity[1]

    # Quadratic drag in boat frame
    drag_f = -params.drag_forward * vel_forward * abs(vel_forward)
    drag_l = -params.drag_lateral * vel_lateral * abs(vel_lateral)

    # Convert back to world frame
    forces.fx = cos_h * drag_f - sin_h * drag_l
    forces.fy = sin_h * drag_f + cos_h * drag_l

    # Yaw damping
    forces.yaw = -params.yaw_damping * boat.yaw_rate

    # Keel pivot effect
    yaw_from_lateral_drag = -params.keel_clr_aft * drag_l * 0.1
    forces.yaw += yaw_from_lateral_drag

    return forces


def compute_total_forces(
    boat: BoatState,
    wind: WindState,
    sail: SailControl,
    params: PhysicsParams
) -> Forces:
    """Everything acting on the boat: sail, rudder and hull, summed.

    Args:
        boat: The boat's state.
        wind: The true wind.
        sail: The sheet.
        params: The coefficients.

    Returns:
        The total, ready for SailboatSimulation to apply.
    """
    sail_forces = compute_sail_forces(boat, wind, sail, params)
    rudder_forces = compute_rudder_forces(boat, params)
    drag_forces = compute_water_drag(boat, params)

    return Forces(
        fx=sail_forces.fx + rudder_forces.fx + drag_forces.fx,
        fy=sail_forces.fy + rudder_forces.fy + drag_forces.fy,
        yaw=sail_forces.yaw + rudder_forces.yaw + drag_forces.yaw,
        roll=sail_forces.roll + rudder_forces.roll + drag_forces.roll,
        boom=sail_forces.boom + rudder_forces.boom + drag_forces.boom,
    )
