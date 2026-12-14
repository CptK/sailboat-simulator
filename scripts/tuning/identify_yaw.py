#!/usr/bin/env python3
"""Measure a protocol simulator's yaw plant for the LQR controller.

    python3 scripts/tuning/identify_yaw.py                          # Unity at ws://127.0.0.1:8765
    python3 scripts/tuning/identify_yaw.py --profile realistic --url ws://127.0.0.1:8770

Sails the boat steadily on a reach in open water, then puts the rudder over by
a fixed angle and watches the yaw rate answer: rudder step tests at several
wind speeds, headings and rudder angles. From each it takes the steady turn
rate and how long the yaw rate takes to get there, and fits

    yaw_rate_dot = rudder_authority * speed^n * rudder - yaw_damping * yaw_rate

the model controller/lqr.py solves its gains against. It prints the `plant:`
block of an LQR config (src/controller/resource/lqr/unity.yaml), one per
physics profile.

The Unity boat turns about its keel: the yaw rate settles at speed * rudder / L,
L about 4.6 m (the keel-to-rudder distance), in both physics profiles, so
n = 1 (MuJoCo's boat: n = 2, the rudder's moment against the hull's inertia).
The arcade boat gets there in ~0.1 s; the realistic one, with the water's added
mass and the hull's Munk moment, in ~0.3 s.

Needs the simulator running (docs/unity.md) and `pip install -e src/sim_protocol`.
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from sim_protocol import SimClient

#: Open water on Unity's Archipelago map, about 290 m from any shore.
OPEN_WATER = (-0.5, -135.0)
TICK = 0.02
SETTLE = 20.0          # s of steady sailing before the step
WATCH = 2.0            # s watched after it
WINDS = (5.0, 8.0)
HEADINGS = (90.0, 135.0)       # beam and broad reach, wind from the north
RUDDERS = (-10.0, -5.0, 5.0, 10.0)


def wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def sail_for(awa: float) -> float:
    awa = abs(awa)
    return 20 if awa < 50 else 35 if awa < 80 else 50 if awa < 120 else 70 if awa < 150 else 85


def step_test(sim: SimClient, delta: float, heading: float) -> np.ndarray:
    """Rows (time, yaw rate deg/s, speed, rudder deg) of one step, time 0 at the step."""
    obs = sim.reset(seed=1)
    sail = 50.0
    rows = []
    while obs.time < SETTLE + WATCH:
        b = obs.boats["me"]
        if obs.time < SETTLE:
            rudder = max(-35.0, min(35.0, wrap(heading - b.heading) - b.yaw_rate))
            sail = sail_for(b.apparent_wind.angle)
        else:
            rudder = delta
        rows.append((obs.time - SETTLE, b.yaw_rate, b.speed, b.rudder))
        obs = sim.step(TICK, {"me": (rudder, sail)})
    return np.array(rows)


def analyse(rows: np.ndarray):
    """(speed, turn length L, time to 63 %) of one step, or None if the boat was not steady first."""
    t, r, v, d = rows.T
    before = (t > -2) & (t < 0)
    if r[before].std() > 1.0:
        return None                    # rounding up or weaving: no steady start
    r0, d0 = r[before].mean(), d[before].mean()
    steady = (t > 0.6) & (t < 1.5)
    dr, dd, vs = (r - r0)[steady].mean(), (d - d0)[steady].mean(), v[steady].mean()
    if dr * dd <= 0:
        return None
    turn_length = vs * math.radians(dd) / math.radians(dr)
    after = t >= 0
    t63 = t[after][np.argmax((r - r0)[after] / dr > 0.63)]
    return vs, turn_length, t63


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="ws://127.0.0.1:8765")
    parser.add_argument("--profile", action="append", choices=("arcade", "realistic"),
                        help="physics profile(s) to measure (default: both)")
    parser.add_argument("--map", default="archipelago")
    parser.add_argument("--at", type=float, nargs=2, default=OPEN_WATER, metavar=("EAST", "NORTH"),
                        help="open water to sail in, ~150 m clear all round")
    args = parser.parse_args()

    results: dict[str, list] = {}
    with SimClient(args.url) as sim:
        for profile in args.profile or ("arcade", "realistic"):
            for wind in WINDS:
                for heading in HEADINGS:
                    east, north = args.at
                    scenario = {"map": args.map, "boat": {"east": east, "north": north},
                                "wind": {"direction": 0.0, "speed": wind}, "waypoints": [[east + 100, north]]}
                    sim.load(scenario, boats=[{"id": "me", "start": {"east": east - 60, "north": north,
                                                                     "heading": heading}}],
                             seed=1, options={"hazards": False, "physics": profile, "wave_height": 0.0},
                             name="identify_yaw")
                    for delta in RUDDERS:
                        fit = analyse(step_test(sim, delta, heading))
                        if fit is None:
                            print(f"{profile:9s} wind {wind:4.1f} heading {heading:5.1f} rudder {delta:+5.1f}: not steady, skipped")
                            continue
                        speed, length, t63 = fit
                        results.setdefault(profile, []).append(fit)
                        print(f"{profile:9s} wind {wind:4.1f} heading {heading:5.1f} rudder {delta:+5.1f}: "
                              f"speed {speed:4.2f} m/s, turn length {length:4.2f} m, 63 % in {t63:4.2f} s")

    if not results:
        raise SystemExit("no usable step: is the boat in open water?")
    for profile, fits in results.items():
        report(profile, np.array(fits))


def report(profile: str, fits: np.ndarray) -> None:
    speeds, lengths, t63s = fits.T
    # length = speed / (turn rate per rudder): constant in speed means n = 1
    n = 1.0 + np.polyfit(np.log(speeds), np.log(lengths), 1)[0] if np.ptp(speeds) > 0.5 else 1.0
    turn_length = float(np.median(lengths))
    # The yaw rate settles in about the rudder's own slew time; use at least
    # 0.1 s so the LQR does not count on a faster boat than the loop can see.
    tau = max(float(np.median(t63s)), 0.1)
    damping = 1.0 / tau
    print(f"\n{profile}: turn length {turn_length:.2f} m (IQR {np.percentile(lengths, 25):.2f}-{np.percentile(lengths, 75):.2f}), "
          f"yaw rate settles in {np.median(t63s):.2f} s, speed exponent from the data {n:.2f}")
    print(f"\nplant:                 # {profile} physics")
    print(f"  yaw_damping: {damping:.1f}")
    print(f"  rudder_authority: {damping / turn_length:.2f}")
    print("  speed_exponent: 1.0")


if __name__ == "__main__":
    main()
