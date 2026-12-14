"""Which ROS topics a sensor profile gives a policy: one table for the bridge and the checker.

protocol_bridge_node publishes by it, and scripts/bots/check_policy_topics.py checks running nodes
against it. There is no ROS here, so tests and scripts can use it anywhere.

```python
from protocol_bridge.topics import check
from sim_protocol.sensors import SensorProfile

profile = SensorProfile.from_preset("vla")
check({"/sense/camera/onboard", "/sense/wind"}, {"/planning/desired_heading"}, profile)
# ['subscribes to /sense/wind: not in the profile']
```

With the autopilot (controller_node steering /planning/desired_heading) the bridge publishes
/sense/boat_info and /sense/wind whatever the profile says: they are the controller's inputs. A
policy under a profile without them must not read them.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sim_protocol.sensors import SensorProfile

AUTOPILOT_INPUTS = ("/sense/boat_info", "/sense/wind")
"""The controller's inputs, published while the autopilot runs."""

INFRASTRUCTURE = ("/clock", "/parameter_events", "/rosout")
"""Every node may subscribe to these (simulated time, ROS's own)."""

INFRASTRUCTURE_PUB = ("/parameter_events", "/rosout")
"""Every node may publish these (ROS's own; not /clock: time is the simulator's)."""

POLICY_COMMANDS = {
    "heading": ("/planning/desired_heading",),
    "direct": ("/control/rudder", "/control/sail"),
}
"""What a policy may publish: a heading for the autopilot, or rudder and sail directly."""


def sense_topics(profile: SensorProfile) -> set[str]:
    """The /sense, /chart and /mission topics the profile gives a policy.

    With the chart's marks, also /planning/mission and /env/wind: the course as waypoints, and
    the forecast.
    """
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
        topics.update(("/planning/mission", "/env/wind"))   # the course as waypoints, the forecast
    return topics


def published_topics(profile: SensorProfile, autopilot: bool = True) -> set[str]:
    """What protocol_bridge_node publishes besides /clock: the profile's topics, plus
    AUTOPILOT_INPUTS with the autopilot."""
    return sense_topics(profile) | (set(AUTOPILOT_INPUTS) if autopilot else set())


def policy_topics(profile: SensorProfile,
                  commands: str = "heading") -> tuple[set[str], set[str]]:
    """What a policy node under the profile may subscribe to and publish.

    Args:
        profile: What the policy is given.
        commands: "heading" (it steers by /planning/desired_heading) or "direct" (by
            /control/rudder and /control/sail).

    Returns:
        (may subscribe, may publish).

    Raises:
        ValueError: Another commands.
    """
    if commands not in POLICY_COMMANDS:
        raise ValueError(f"commands: one of {sorted(POLICY_COMMANDS)}, not {commands!r}")
    return (sense_topics(profile) | set(INFRASTRUCTURE),
            set(POLICY_COMMANDS[commands]) | set(INFRASTRUCTURE_PUB))


def check(subscribed: Iterable[str], published: Iterable[str], profile: SensorProfile,
          commands: str = "heading") -> list[str]:
    """What a policy node does beyond the profile.

    Args:
        subscribed: The topics the node subscribes to.
        published: The topics it publishes.
        profile: What the policy is given.
        commands: As for policy_topics.

    Returns:
        One line per topic too many; empty when the node keeps to the profile.
    """
    may_sub, may_pub = policy_topics(profile, commands)
    problems = [f"subscribes to {t}: not in the profile" for t in sorted(set(subscribed) - may_sub)]
    problems += [f"publishes {t}: a policy publishes only {', '.join(POLICY_COMMANDS[commands])}"
                 for t in sorted(set(published) - may_pub)]
    return problems
