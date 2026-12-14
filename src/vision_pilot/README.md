# vision_pilot

A pilot steers the simulated boat from what it sees: the onboard camera image, optionally a chart,
the instruments and a task in words. It answers with a course change, and the stack's controller
holds the course and carries out the tacks. The pilot is a Claude model (`ClaudePilot`) or a
scripted baseline that needs no API key. A plain Python package, not built by colcon; it needs the
ROS environment.

```
camera image, chart, instruments ──> pilot ──> turn ──> autopilot (controller) ──> boat
```

## Documentation

- [LLM pilot](https://cptk.github.io/sailboat-simulator/llm_pilot/): setup, options, costs,
  pitfalls and results
- [Package overview](https://cptk.github.io/sailboat-simulator/ros/api/vision_pilot/): how a run
  goes, running it from Python, adding a pilot
- The same text is in the docstrings, starting with `vision_pilot/__init__.py`

## Quick start

```bash
source install/setup.bash
python3 scripts/bots/llm_pilot.py landgraben --target green --pilot scripted   # no API key
python3 scripts/bots/llm_pilot.py landgraben --target green                    # Claude Haiku
pytest src/vision_pilot/test                                              # no API calls
```

The Claude pilot needs `ANTHROPIC_API_KEY`, in the environment or in the repository's `.env`
(copy `.env.example`). Runs are written to `runs/llm_<scenario>_<time>/`.
