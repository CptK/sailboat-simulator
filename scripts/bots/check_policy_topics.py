#!/usr/bin/env python3
"""Check that policy nodes use only the topics their sensor profile allows.

    python3 scripts/bots/check_policy_topics.py --scenario scenarios/unity_sprint_vla.yaml
    python3 scripts/bots/check_policy_topics.py --sensors navigator --node my_bot --commands direct
    python3 scripts/bots/check_policy_topics.py --scenario scenarios/unity_sprint_vla.yaml \\
        --watch 300

Run it beside a running graph (launch_graph.py sim:=unity plus the policy). It
looks up what each policy node subscribes to and publishes, and compares that
with what the profile gives a policy (protocol_bridge.topics, the same table
protocol_bridge_node publishes by):

- subscribe: the profile's /sense, /chart and /mission topics, and /clock.
  /sense/boat_info and /sense/wind are published for the autopilot whatever the
  profile says; a policy under a profile without them must not read them.
- publish: /planning/desired_heading (--commands heading, the default) or
  /control/rudder and /control/sail (--commands direct).

Policy nodes are those given with --node, or by default every node but the
stack's own (protocol_bridge_node, controller_node, the planner and follower) and
ROS's. Exits 1 if one does more than its profile allows. With --watch it keeps
checking for that many seconds (a node may subscribe late).

It sees ROS topics only. A submission that reads files, opens sockets or talks
to the simulator directly is not caught here: run submissions in their own
container, with only ROS networking (the simulator takes one client, the
bridge, so a second connection is refused anyway).
"""

import argparse
import sys
import time
from pathlib import Path

import rclpy
from rclpy.node import Node

from protocol_bridge.topics import POLICY_COMMANDS, check, policy_topics
from sim_protocol.sensors import SensorProfile

#: Nodes of the stack and of ROS itself: not policies.
HARNESS = {"protocol_bridge_node", "controller_node", "graph_route_planner_node", "route_follower_node",
           "mujoco_sim_node", "check_policy_topics", "launch_ros", "_ros2cli_daemon"}


def profile_of(args) -> SensorProfile:
    if args.sensors:
        return SensorProfile.from_spec(args.sensors, args.instruction)
    if args.scenario:
        from sim_protocol.scenario import load_scenario
        profile = load_scenario(str(Path(args.scenario))).sensor_profile
        return profile.with_instruction(args.instruction) if args.instruction else profile
    raise SystemExit("give --scenario or --sensors")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", help="the scenario the graph runs: its sensors, chart, instruction")
    ap.add_argument("--sensors", help="a preset or a list (gps,compass,...) instead of the scenario's")
    ap.add_argument("--instruction", help="counts as given (allows /mission/instruction)")
    ap.add_argument("--node", action="append", default=[], help="a policy node's name (default: all but the stack's)")
    ap.add_argument("--commands", choices=sorted(POLICY_COMMANDS), default="heading",
                    help="how the policy steers: heading (the autopilot) or direct (rudder, sail)")
    ap.add_argument("--watch", type=float, default=0.0, help="keep checking for this many seconds")
    ap.add_argument("--discovery", type=float, default=3.0, help="seconds to wait for nodes to appear")
    args = ap.parse_args()

    profile = profile_of(args)
    may_sub, may_pub = policy_topics(profile, args.commands)
    print(f"profile {profile.describe()}; a policy may subscribe to {', '.join(sorted(may_sub))}; "
          f"publish {', '.join(sorted(may_pub))}")

    rclpy.init()
    node = Node("check_policy_topics")
    failed: dict[str, list[str]] = {}
    seen: set[str] = set()
    try:
        deadline = time.monotonic() + args.discovery + args.watch
        while True:
            rclpy.spin_once(node, timeout_sec=0.2)
            for name, ns in node.get_node_names_and_namespaces():
                if (args.node and name not in args.node) or (not args.node and name in HARNESS):
                    continue
                subs = [t for t, _ in node.get_subscriber_names_and_types_by_node(name, ns)]
                pubs = [t for t, _ in node.get_publisher_names_and_types_by_node(name, ns)]
                problems = check(subs, pubs, profile, args.commands)
                full = f"{ns.rstrip('/')}/{name}"
                if full not in seen:
                    seen.add(full)
                    print(f"{full}: subscribes {', '.join(sorted(subs)) or '-'}; publishes {', '.join(sorted(pubs)) or '-'}")
                for p in problems:
                    if p not in failed.setdefault(full, []):
                        failed[full].append(p)
                        print(f"  VIOLATION {full}: {p}")
            if time.monotonic() >= deadline:
                break
    finally:
        node.destroy_node()
        rclpy.shutdown()

    missing = [n for n in args.node if not any(s.endswith("/" + n) for s in seen)]
    if missing:
        print(f"not found: {', '.join(missing)}")
        return 1
    if not seen:
        print("no policy nodes found")
        return 1
    bad = {n: p for n, p in failed.items() if p}
    print(f"{len(seen)} node(s) checked: " + ("OK" if not bad else f"{len(bad)} broke the profile"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
