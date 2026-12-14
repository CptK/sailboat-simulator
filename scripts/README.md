# Scripts

Tools around the ROS stack: run the simulation, make scenarios and maps, tune the controller,
check bots. Run them from the repository's root. Each script's docstring is its documentation
(on the site, a section per script; `--help` lists a script's options).

Most need one of three environments, given in the tables as:

- **ROS**: the built workspace, `source /opt/ros/jazzy/setup.bash && source install/setup.bash`
  (see the main [README](../README.md#installation), or use the Docker image).
- **MuJoCo**: `mujoco_sim` importable, which the ROS environment gives, and a display for
  the viewer.
- **Unity**: the Unity game with its protocol server running (see
  [Sailing with Unity](../docs/unity.md)), and `pip install -e src/sim_protocol`.

The others need only the Python packages of `requirements.txt`.

## Running the simulation: `sim/`

| Script | What it does | Needs |
|---|---|---|
| [run_simulation_graph.py](sim/run_simulation_graph.py) | Sail a scenario with the whole stack, live, and render a video | ROS (`--sim unity`: Unity) |
| [closed_loop.py](sim/closed_loop.py) | The same nodes in one process on a simulated clock: repeatable runs, plots, traces | ROS (`--sim unity`: Unity) |
| [unity_live.sh](sim/unity_live.sh) | The stack in Docker beside the Unity game, at real speed | Docker, Unity |
| [run_simulation.py](sim/run_simulation.py) | The original stack (route_planner) in open water, set up by constants | ROS |
| [play.py](sim/play.py) | Sail the MuJoCo boat by hand with the viewer's sliders | MuJoCo |
| [record_onboard.py](sim/record_onboard.py) | A video of the onboard camera beside the chase camera | MuJoCo |

## Scenarios and maps: `scenarios/`

| Script | What it does | Needs |
|---|---|---|
| [scenario_editor.py](scenarios/scenario_editor.py) | Place the boat, buoys and waypoints of a scenario with the mouse | Python |
| [render_maps.py](scenarios/render_maps.py) | Draw maps, and scenarios with their planned routes, to PNG | Python |
| [rescale_map.py](scenarios/rescale_map.py) | Change a map's scale and move its scenarios with it | Python |
| [export_unity_maps.py](scenarios/export_unity_maps.py) | Turn Unity's own maps into map files the stack loads | Unity |
| [scenario.py](scenarios/scenario.py) | Not a script: the scenario format, imported by the others | Python |

## Controller tuning: `tuning/`

| Script | What it does | Needs |
|---|---|---|
| [heading_test.py](tuning/heading_test.py) | Watch the LQR or PID rudder controller sail a series of heading steps | MuJoCo |
| [identify_yaw.py](tuning/identify_yaw.py) | Measure a protocol simulator's yaw response for the LQR config | Unity |

## Bots and pilots: `bots/`

| Script | What it does | Needs |
|---|---|---|
| [check_policy_topics.py](bots/check_policy_topics.py) | Check that a bot uses only the topics its sensor profile allows | ROS, a running graph |
| [llm_pilot.py](bots/llm_pilot.py) | Let a vision-language model steer by camera image | ROS, an API key (or `--pilot scripted`) |
| [check_island_task.py](bots/check_island_task.py) | Score a run of the island task | Python |

## Tests

[run_tests.sh](run_tests.sh) runs every test suite of the repository, the packages' and the
scripts', each in its own pytest run, and exits 1 if any failed. CI runs it in every image it
builds (`.github/workflows/docker-publish.yml`) and tags the image only if all pass.

```bash
scripts/run_tests.sh                      # all suites; needs ROS
scripts/run_tests.sh scripts              # only the scripts' tests
docker run --rm ghcr.io/cptk/sailboat-simulator:main bash scripts/run_tests.sh
```

The scripts' tests sit beside the scripts they test: `scenarios/test_*.py` (scenario files, the
editor, rescale_map) and `sim/test_closed_loop.py` (needs ROS).
