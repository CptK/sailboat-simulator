"""What a pilot is shown each decision (Observation), and what it answers (Decision).

The harness fills an Observation from the simulation; a pilot reads the images and
instruments_text() and returns a Decision, which the harness completes with what the autopilot
made of it. Both are logged, one line per decision, in decisions.jsonl.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .sailing import NO_GO_DEG, STALL_WARNING_DEG, compass_name, point_of_sail, wrap180


COURSE_NOTE_DEG = 3.0
"""Below this many degrees between bow and course, the instruments just say the bow is on course
(it wanders a few degrees while sailing)."""


@dataclass
class Observation:
    """What the pilot is shown for one decision, plus a few true values for the logs."""

    t: float
    """Simulated seconds since the start."""
    index: int
    """Decision number, from 1."""
    image: np.ndarray
    """The onboard camera image, RGB, with the bearing scale and distance marks drawn on it."""
    jpeg: bytes
    """The image as sent."""
    heading: float
    """Compass degrees."""
    speed: float
    """m/s."""
    wind_from_rel: float
    """Where the wind comes from, degrees off the bow (+ = starboard)."""
    wind_speed: float
    """m/s."""
    colliding: bool
    """Whether the boat touches land."""
    east: float
    """Metres east; not shown to the pilot (it has no position), for the logs and the scripted
    pilot."""
    north: float
    """Metres north; as east."""
    instruction: str
    """The task in words."""
    history: list["Decision"] = field(default_factory=list)
    """The pilot's last few decisions (harness.HISTORY), oldest first."""
    chart: np.ndarray | None = None
    """The north-up chart, RGB (--chart); None without."""
    chart_jpeg: bytes | None = None
    """The chart as sent."""
    chart_width_m: float = 0.0
    """Metres across the chart."""
    wind_from: float = 0.0
    """Where the wind comes from, compass degrees."""
    arrow_length_m: float = 0.0
    """How long the chart's boat arrow is drawn, in metres (it is larger than the boat)."""
    true_land_ahead: float | None = None
    """Map distance to land along the bow, in metres; None for open water. Logs only."""
    course: float | None = None
    """The course the autopilot is steering (compass degrees).

    Usually the heading, but not while the boat is still turning onto a new course.
    """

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
        """The instruments' line on the autopilot course, and where it lies if the bow is off it."""
        course = self.heading if self.course is None else self.course
        off = self.bow_off_course
        if abs(off) < COURSE_NOTE_DEG:
            return f"- autopilot course: {course:.0f}° (the bow is on it)"
        side = "starboard" if off > 0 else "port"
        return (f"- autopilot course: {course:.0f}°; the bow points {abs(off):.0f}° to {side} "
                f"of it (still turning onto it, or settling), so the course lies at "
                f"{-off:+.0f}° on the image's bearing scale")

    def instruments_text(self, period_note: str) -> str:
        """The text part of the prompt: task, time, instruments, progress note and history.

        Args:
            period_note: A sentence on timing, e.g. that the simulation waits for the answer.
        """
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
    """A pilot's answer, and what the harness made of it.

    The pilot sets t, heading_before, course_before and its answer (turn_deg, observation, done,
    and land_ahead, progress if asked), or error if it has none. The harness adds
    steered_heading, maneuver and applied_at.
    """

    t: float = 0.0
    """Simulated time the observation was taken."""
    heading_before: float = 0.0
    """The boat's heading in the observation, compass degrees."""
    course_before: float | None = None
    """The autopilot's course in the observation; turn_deg applies to it."""
    turn_deg: float = 0.0
    """The course change asked for, degrees in [-180, 180]; + = starboard."""
    observation: str = ""
    """The pilot's one-sentence note on what it sees."""
    done: bool = False
    """Whether the pilot says the task is complete."""
    latency: float = 0.0
    """Wall seconds the pilot took."""
    input_tokens: int = 0
    """Uncached input tokens (Claude pilot)."""
    output_tokens: int = 0
    """Output tokens, thinking included (Claude pilot)."""
    cache_read_tokens: int = 0
    """Input read from the prompt cache (not in input_tokens)."""
    cache_write_tokens: int = 0
    """Input written to the prompt cache (not in input_tokens)."""
    stop_reason: str = ""
    """The API's stop reason (Claude pilot)."""
    error: str = ""
    """Why there is no answer; empty if there is one. The course is then kept."""
    progress: str = ""
    """The pilot's running task notes (--memory)."""
    land_ahead: str = ""
    """The pilot's estimate of land straight ahead, one of pilots.claude.LAND_AHEAD."""
    maneuver: str = ""
    """What the autopilot did with it: a tack, and how it went."""
    steered_heading: float | None = None
    """Set when the no-go guard changed the course: the heading steered instead."""
    applied_at: dict | None = None
    """The boat when the decision was acted on: {t, east, north, heading, speed}.

    Paused: as at t. Realtime: the boat sailed on while the pilot thought.
    """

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
