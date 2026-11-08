"""What a pilot is shown each decision, and what it answers."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .sailing import NO_GO_DEG, STALL_WARNING_DEG, compass_name, point_of_sail, wrap180


#: Below this many degrees between bow and course, the instruments just say
#: the bow is on course (it wanders a few degrees while sailing).
COURSE_NOTE_DEG = 3.0


@dataclass
class Observation:
    t: float                      # simulated seconds since the start
    index: int                    # decision number, from 1
    image: np.ndarray             # RGB, with the bearing scale drawn on it
    jpeg: bytes                   # the image as sent
    heading: float                # compass degrees
    speed: float                  # m/s
    wind_from_rel: float          # where the wind comes from, degrees off the bow (+ = starboard)
    wind_speed: float
    colliding: bool
    east: float                   # not shown to the pilot (it has no map); for logs
    north: float
    instruction: str
    history: list["Decision"] = field(default_factory=list)
    chart: np.ndarray | None = None   # top-down chart (--chart)
    chart_jpeg: bytes | None = None
    chart_width_m: float = 0.0        # metres across the chart
    wind_from: float = 0.0            # where the wind comes from, compass degrees
    arrow_length_m: float = 0.0       # how long the chart's boat arrow is drawn, in metres
    true_land_ahead: float | None = None   # map distance to land along the bow (logs only)
    #: The course the autopilot is steering (compass degrees). Usually the
    #: heading, but not while the boat is still turning onto a new course.
    course: float | None = None

    @property
    def bow_off_course(self) -> float:
        """Degrees the bow points off the course (+ = to starboard of it)."""
        return 0.0 if self.course is None else wrap180(self.heading - self.course)

    @property
    def in_no_go(self) -> bool:
        """Whether the bow is so close to the wind that the boat stalls."""
        return abs(self.wind_from_rel) < STALL_WARNING_DEG

    @property
    def close_hauled(self) -> tuple[float, float]:
        """The two sailable headings closest to the wind: (port tack, starboard tack)."""
        return ((self.wind_from + NO_GO_DEG) % 360.0, (self.wind_from - NO_GO_DEG) % 360.0)

    def course_text(self) -> str:
        course = self.heading if self.course is None else self.course
        off = self.bow_off_course
        if abs(off) < COURSE_NOTE_DEG:
            return f"- autopilot course: {course:.0f}° (the bow is on it)"
        side = "starboard" if off > 0 else "port"
        return (f"- autopilot course: {course:.0f}°; the bow points {abs(off):.0f}° to {side} "
                f"of it (still turning onto it, or settling), so the course lies at "
                f"{-off:+.0f}° on the image's bearing scale")

    def instruments_text(self, period_note: str) -> str:
        side = "starboard" if self.wind_from_rel > 0 else "port"
        relative = ("dead ahead" if abs(self.wind_from_rel) < 2 else
                    "dead astern" if abs(self.wind_from_rel) > 178 else
                    f"{abs(self.wind_from_rel):.0f}° to {side} of the bow")
        # The zone runs clockwise from wind - NO_GO to wind + NO_GO.
        zone_from = (self.wind_from - NO_GO_DEG) % 360.0
        zone_to = (self.wind_from + NO_GO_DEG) % 360.0
        lines = [
            f"Task: {self.instruction}",
            f"Time: {self.t:.0f} s since start, decision {self.index}. {period_note}",
            "Instruments:",
            f"- compass heading: {self.heading:.0f}°",
            self.course_text(),
            f"- speed: {self.speed:.2f} m/s",
            f"- wind: {self.wind_speed:.1f} m/s from {self.wind_from:.0f}° "
            f"({compass_name(self.wind_from)}), that is {relative}",
            f"- point of sail: {point_of_sail(self.wind_from_rel)}, "
            f"{abs(self.wind_from_rel):.0f}° off the wind",
            f"- no-go zone: the autopilot does not steer headings from {zone_from:.0f}° "
            f"clockwise to {zone_to:.0f}°; to go upwind it sails close-hauled on {zone_from:.0f}° "
            f"or {zone_to:.0f}°. Settling a few degrees inside that range while close-hauled "
            "is normal.",
            f"- touching land: {'YES' if self.colliding else 'no'}",
        ]
        note = next((d.progress for d in reversed(self.history) if d.progress), "")
        if note:
            lines.append(f"Your progress notes from your last decision: {note}")
        if self.history:
            lines.append("Your recent decisions (oldest first):")
            for d in self.history:
                steered = (f" (asked for {d.new_heading:.0f}°, inside the no-go zone: "
                           f"the autopilot steered {d.steered_heading:.0f}° instead)"
                           if d.steered_heading is not None else "")
                if d.maneuver:
                    steered += f" ({d.maneuver})"
                land = f", land ahead {d.land_ahead}" if d.land_ahead else ""
                course = ("" if d.course_before is None
                          or abs(wrap180(d.heading_before - d.course_before)) < COURSE_NOTE_DEG
                          else f" (course {d.course_before:.0f}°)")
                lines.append(f"- t={d.t:.0f} s, heading {d.heading_before:.0f}°{course}{land}: "
                             f"turn {d.turn_deg:+.0f}°{steered}, noted: {d.observation!r}")
        return "\n".join(lines)


@dataclass
class Decision:
    t: float = 0.0                # when the observation was taken
    heading_before: float = 0.0
    course_before: float | None = None   # the autopilot's course; turn_deg applies to it
    turn_deg: float = 0.0         # + = starboard
    observation: str = ""
    done: bool = False
    latency: float = 0.0          # wall seconds the pilot took
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0    # input read from the prompt cache (not in input_tokens)
    cache_write_tokens: int = 0   # input written to the prompt cache (not in input_tokens)
    stop_reason: str = ""
    error: str = ""
    progress: str = ""            # the pilot's running task notes (--memory)
    land_ahead: str = ""          # the pilot's estimate of land straight ahead
    maneuver: str = ""            # what the autopilot did with it: a tack, and how it went
    steered_heading: float | None = None   # set when the no-go guard changed the course
    #: The boat when the decision was acted on: {t, east, north, heading, speed}.
    #: Paused: as at t. Realtime: the boat sailed on while the pilot thought.
    applied_at: dict | None = None

    @property
    def age(self) -> float | None:
        """Simulated seconds between the observation and acting on it."""
        return None if self.applied_at is None else self.applied_at["t"] - self.t

    @property
    def new_heading(self) -> float:
        """The heading the pilot asked for."""
        base = self.heading_before if self.course_before is None else self.course_before
        return (base + self.turn_deg) % 360.0

    @property
    def applied_heading(self) -> float:
        """The heading the autopilot actually steered."""
        return self.new_heading if self.steered_heading is None else self.steered_heading
