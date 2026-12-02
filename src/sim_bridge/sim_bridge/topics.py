"""Which ROS topics a sensor profile gives a policy: one table for sim_bridge_node and the checker.

No ROS here, so tests and scripts can use it anywhere.

    sense_topics(profile)            what the profile lets a policy subscribe to
    published_topics(profile, ...)   what sim_bridge_node publishes (adds the autopilot's inputs)
    policy_topics(profile, ...)      what a policy node may subscribe to and publish
    check(subscribed, published, profile, ...) -> list of violations

With the autopilot (controller_node steering /planning/desired_heading) the
bridge publishes /sense/boat_info and /sense/wind whatever the profile says:
they are the controller's inputs. A policy under a profile without them must
not read them; scripts/check_policy_topics.py checks a running node.
"""

from __future__ import annotations

from collections.abc import Iterable

#: The controller's inputs, published while the autopilot runs.
AUTOPILOT_INPUTS = ("/sense/boat_info", "/sense/wind")

#: Every node may subscribe to these (simulated time, ROS's own).
INFRASTRUCTURE = ("/clock", "/parameter_events", "/rosout")

#: Every node may publish these (ROS's own; not /clock: time is the simulator's).
INFRASTRUCTURE_PUB = ("/parameter_events", "/rosout")

#: What a policy may publish: a heading for the autopilot, or rudder and sail directly.
POLICY_COMMANDS = {
    "heading": ("/planning/desired_heading",),
    "direct": ("/control/rudder", "/control/sail"),
}


def sense_topics(profile) -> set[str]:
    """The /sense, /chart, /mission topics the profile gives a policy."""
    has = profile.has
    topics = set()
    if has("compass"):
        topics.add("/sense/heading")
    if has("wind"):
        topics.add("/sense/wind")
    if has("gps") and has("compass") and has("speed"):
        topics.add("/sense/boat_info")
    if has("contact"):
        topics.add("/sense/collision")
    if has("depth"):
        topics.add("/sense/depth")
    if has("race"):
        topics.add("/sense/race")
    topics.update(f"/sense/camera/{cam}" for cam in profile.cameras)
    topics.update(f"/chart/{item}" for item in profile.chart)
    if profile.instruction:
        topics.add("/mission/instruction")
    if has("chart.marks"):
        topics.update(("/planning/mission", "/env/wind"))      # the course as waypoints, and the forecast
    return topics


def published_topics(profile, autopilot: bool = True) -> set[str]:
    """What sim_bridge_node publishes (besides /clock): the profile's, plus the autopilot's inputs."""
    return sense_topics(profile) | (set(AUTOPILOT_INPUTS) if autopilot else set())


def policy_topics(profile, commands: str = "heading") -> tuple[set[str], set[str]]:
    """(may subscribe, may publish) for a policy node under `profile`, steering by `commands`."""
    if commands not in POLICY_COMMANDS:
        raise ValueError(f"commands: one of {sorted(POLICY_COMMANDS)}, not {commands!r}")
    return (sense_topics(profile) | set(INFRASTRUCTURE),
            set(POLICY_COMMANDS[commands]) | set(INFRASTRUCTURE_PUB))


def check(subscribed: Iterable[str], published: Iterable[str], profile, commands: str = "heading") -> list[str]:
    """What a policy node does beyond the profile: one line per topic, empty when it keeps to it."""
    may_sub, may_pub = policy_topics(profile, commands)
    problems = [f"subscribes to {t}: not in the profile" for t in sorted(set(subscribed) - may_sub)]
    problems += [f"publishes {t}: a policy publishes only {', '.join(POLICY_COMMANDS[commands])}"
                 for t in sorted(set(published) - may_pub)]
    return problems
