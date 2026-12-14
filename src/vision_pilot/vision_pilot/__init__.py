"""Vision pilot: a pilot steers the boat from what it sees, and the controller holds the course.

The main stack plans a route on the map and follows it. Here a *pilot* decides instead, from what
a crew member would have: the onboard camera image, optionally a chart, the instruments and a task
in words ("Sail to the green buoy."). The pilot answers with a course change. The pilot is a
Claude model, a scripted baseline, or later a trained vision-language-action model.

Everything else is the real thing: the MuJoCo simulation, and the controller node with its live
parameters, which acts as the autopilot. It runs in-process on simulated time, without a ROS
graph. The guide, with results, costs and pitfalls, is the [LLM pilot][llm-pilot-page] page.

    camera image, chart, instruments ──> pilot ──> turn ──> autopilot (controller) ──> boat

## How a run goes

1. **Observe**: every period (2 s by default) the harness renders the camera image with a
   bearing scale and distance marks, and optionally a north-up chart with the course line and
   the no-go wedge. It writes the instruments as text: heading, autopilot course, speed, wind,
   point of sail, the no-go zone, touching land, and the pilot's last few decisions.
2. **Decide**: the pilot answers with a turn relative to the autopilot course (+ = starboard),
   a short observation, its estimate of land ahead, and whether the task is done.
3. **Steer**: the autopilot holds the new course. A course inside the no-go zone becomes the
   nearest sailable one (the guard). A turn through the wind is a tack, carried out with the
   route follower's maneuvers: it first picks up speed if the boat is slow, falls back to a jibe
   if the tack stalls, and the pilot is not asked again until it is done.
4. **End**: when the boat is within the radius of a target buoy, when the pilot says it is done,
   at the time limit, after being stuck on land, or after 5 failed requests in a row.

In paused mode the simulation waits for each answer, so runs are comparable. In realtime mode
the boat sails on while the pilot thinks, and the answer is acted on when it arrives.

## Running it

From the command line, in the ROS environment (`source install/setup.bash`):

```sh
python3 scripts/bots/llm_pilot.py landgraben --target green                     # Claude Haiku
python3 scripts/bots/llm_pilot.py landgraben --target green --pilot scripted    # no API key
python3 scripts/bots/llm_pilot.py landgraben --chart --model claude-sonnet-5-5 \\
    --instruction "Sail around the big island, ..."
```

Each run writes runs/llm_<scenario>_<time>/: the settings and a summary, every decision with
the prompt it was given, every image as sent, the boat's trace, a trajectory plot and the video.
The Claude pilot needs ANTHROPIC_API_KEY, in the environment or in the repository's .env.

## From Python

```python
import vision_pilot  # puts the stack's packages and scripts/ on sys.path
from scenario import load_scenario
from vision_pilot.harness import PilotRun
from vision_pilot.pilots.scripted import ScriptedPilot
from vision_pilot.task import make_task

scenario = load_scenario("landgraben")
task = make_task(scenario, target="green", instruction=None, radius=5.0)
run = PilotRun(scenario, task)
try:
    result = run.run(ScriptedPilot(task), max_time=120.0)
finally:
    run.close()
print(result.end_reason, f"{result.sim_time:.0f} s", len(result.decisions), "decisions")
# reached the target 105 s 53 decisions
```

A new pilot is one class with `decide(observation) -> Decision` and `settings() -> dict`; pass it
to `PilotRun.run`. The tests need no API (`pytest src/vision_pilot/test`).

## Setup

The package is plain Python, not built by colcon. Importing it puts the repository's ROS
packages (src/), scripts/sim/ and scripts/scenarios/ on sys.path, since the harness uses
them. It needs the ROS environment for rclpy and the messages.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
"""The repository's root."""
for _pkg in ("mujoco_sim", "controller", "route_follower", "graph_route_planner"):
    sys.path.insert(0, str(REPO / "src" / _pkg))
sys.path.insert(0, str(REPO / "scripts" / "scenarios"))   # scenario.py
sys.path.insert(0, str(REPO / "scripts" / "sim"))         # closed_loop.py
