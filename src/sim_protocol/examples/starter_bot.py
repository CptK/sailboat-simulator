#!/usr/bin/env python3
"""Starter bot: sails a race course on any simulator that speaks the protocol.

    python examples/starter_bot.py                       # Unity's Island Sprint on ws://127.0.0.1:8765
    python examples/starter_bot.py --scenario path/to/course.yaml

What it does, in about a hundred lines you can change:

- It reads the course from `loaded`: for each element the points to sail
  through, i.e. the course's via points, then round a mark on the side the
  course says (three points around it), or through the middle of a line.
- It steers for the next point. If that point is upwind (closer to the wind
  than TACK_ANGLE) it beats: close-hauled on one tack, tacking when it gets
  too far off the line to the point (LANE metres, or a quarter of the
  distance to the point when that is more).
- It waits behind the start line until shortly before the gun.

It decides a heading; the autopilot (sim_protocol.pilot: the navigation
stack's controller) steers it and trims the sail. With --direct it sets rudder
and sail itself instead: a proportional rudder and a sail eased with the
apparent wind.

It knows nothing about islands: the course's via points keep it clear.
"""

import argparse
import math

from sim_protocol import SimClient, bearing, distance_to, wrap180

TACK_ANGLE = 45.0     # deg: the closest it sails to the wind
LANE = 25.0           # m: how far off the direct line to a point it goes before it tacks (at least)
CLEARANCE = 8.0       # m: how wide it rounds a mark
REACHED = 8.0         # m: a point this close counts as reached
START_SPEED = 3.0     # m/s: a guess of its speed on the way to the start line


def add(p, v, k=1.0):
    return (p[0] + k * v[0], p[1] + k * v[1])


def right_of(v):
    """The unit vector 90 degrees to the right of direction v (east, north)."""
    return (v[1], -v[0])


def points_for(course, i):
    """The points to sail through to pass course element i."""
    into, out = course.leg_directions(i)
    here = course.point(i)
    if course.kind(i) == "start":
        return [add(here, out, CLEARANCE)]                  # just over the line, towards the next element
    points = course.via(i)
    if course.kind(i) == "round":
        # port: keep the mark on the left, i.e. sail on the right of the legs (starboard: the other way)
        side = 1.0 if course.side(i) == "port" else -1.0
        points += [add(add(here, into, -CLEARANCE), right_of(into), side * CLEARANCE),   # before the mark
                   add(here, course.rounding_ray(i), CLEARANCE),                         # outside the turn
                   add(add(here, out, CLEARANCE), right_of(out), side * CLEARANCE)]      # after it
    else:
        points.append(add(here, into, CLEARANCE))           # through the middle of the gate or finish line
    return points


class StarterBot:
    def __init__(self, course, limits):
        self.course = course
        self.limits = limits
        self.element = None      # the course element we are sailing for
        self.points = []
        self.tack = 1            # +1: wind from port (heading wind + TACK_ANGLE), -1: from starboard

    def target(self, boat):
        i = boat.race.next
        if i != self.element:                               # passed one: plan the next
            self.element, self.points = i, points_for(self.course, i)
        while len(self.points) > 1 and distance_to(boat, self.points[0]) < REACHED:
            self.points.pop(0)
        return self.points[0]

    def decide(self, obs, me):
        """What boat `me` should do: {"heading": compass deg, "sail": deg, or None for the autopilot's trim}."""
        boat, race_clock = obs.boats[me], obs.race_clock
        if boat.race.finished:
            return {"heading": boat.heading, "sail": 90.0}
        if boat.race.ocs:                                   # over early: back behind the start line
            into, out = self.course.leg_directions(0)
            target = add(self.course.point(0), out, -15.0)
        else:
            target = self.target(boat)

        wind = obs.wind.direction                           # the mean wind, where it comes from
        want = bearing((boat.east, boat.north), target)
        if abs(wrap180(want - wind)) < TACK_ANGLE:          # upwind: beat
            across = (math.cos(math.radians(wind)), -math.sin(math.radians(wind)))   # unit vector to wind + 90
            off = (boat.east - target[0]) * across[0] + (boat.north - target[1]) * across[1]
            if self.tack * off > max(LANE, 0.25 * distance_to(boat, target)):
                self.tack = -self.tack                      # too far out on this side: tack
            want = wind + self.tack * TACK_ANGLE
        else:                                               # remember the tack we would be on
            self.tack = 1 if wrap180(want - wind) > 0 else -1

        sail = None                                         # the autopilot trims
        if race_clock is not None and race_clock < 0 and boat.race.next == 0:
            if distance_to(boat, target) <= START_SPEED * -race_clock:
                sail = 90.0                                 # early: let the sail flap, drift
        return {"heading": want % 360.0, "sail": sail}

    def act(self, obs, me):
        """--direct: rudder and sail for boat `me` without the autopilot: {"rudder": deg, "sail": deg}."""
        boat, wish = obs.boats[me], self.decide(obs, me)
        rudder_max = self.limits.rudder_max
        rudder = max(-rudder_max, min(rudder_max, 1.2 * wrap180(wish["heading"] - boat.heading)))
        low, high = self.limits.boom_range
        sail = wish["sail"] if wish["sail"] is not None else 0.55 * abs(boat.apparent_wind.angle)
        return {"rudder": round(rudder, 2), "sail": round(max(low, min(high, sail)), 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="ws://127.0.0.1:8765")
    ap.add_argument("--scenario", default="sprint", help="a built-in name, or a scenario YAML file")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hazards", action="store_true", help="keep Unity's barrels, whales, ... (off by default)")
    ap.add_argument("--opponent", action="store_true", help="race the simulator's built-in bot")
    ap.add_argument("--step", type=float, default=0.2, help="seconds per step")
    ap.add_argument("--max-time", type=float, default=600.0)
    ap.add_argument("--direct", action="store_true", help="set rudder and sail itself instead of the autopilot")
    args = ap.parse_args()

    boats = [{"id": "me"}] + ([{"id": "rival", "controller": "builtin"}] if args.opponent else [])
    with SimClient(args.url, client="starter-bot/0.1") as sim:
        loaded = sim.load(args.scenario, boats=boats, seed=args.seed, options={"hazards": args.hazards})
        bot = StarterBot(sim.course, loaded.boats[0].limits)
        if not args.direct:
            from sim_protocol.pilot import Autopilot
            pilot = Autopilot(sim)
        obs = sim.reset()
        while obs.time < args.max_time and not obs.boats["me"].race.finished:
            if args.direct:
                obs = sim.step(args.step, {"me": bot.act(obs, "me")})
            else:
                obs = pilot.step(args.step, {"me": bot.decide(obs, "me")})
            for e in obs.events:
                if e.boat in ("me", None) and e.kind not in ("afloat", "righted"):
                    print(f"{obs.race_clock:7.1f} s  {e.kind} {e.element if e.element is not None else ''}"
                          f"{e.other or ''}")
        for boat_id, boat in obs.boats.items():
            race = boat.race
            result = f"finished in {race.passed[-1]:.1f} s" if race.finished else f"not finished (next {race.next})"
            print(f"{boat_id}: {result}, {race.mark_touches} mark touches")


if __name__ == "__main__":
    main()
