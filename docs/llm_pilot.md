# LLM pilot – sailboat simulator

A Claude model steers the simulated boat. Each decision it gets the onboard camera
image (optionally plus a chart) and the instruments, and answers with a course
change. The regular ROS controller holds that course until the next decision.
Tacks are carried out by the autopilot, not by the model.

## Setup (once)

```bash
source install/setup.bash          # ROS environment, needed every shell
cp .env.example .env               # then set ANTHROPIC_API_KEY=sk-ant-...
```

- `.env` is git- and docker-ignored, so the key never lands in the repo or images.
- A variable set in the environment (`export ...`) wins over `.env`.

## Running

```bash
# simple target (success check built in)
python3 scripts/llm_pilot.py landgraben --target green

# free instruction (no automatic success check; ends on "done" or time)
python3 scripts/llm_pilot.py landgraben --chart --model claude-sonnet-5-5 --effort medium \
  --max-time 600 --instruction "Drive around the big island, start on the side with the red buoy ..."

# no API, no cost: a privileged pilot that knows where the target is
python3 scripts/llm_pilot.py landgraben --target green --pilot scripted
```

Important options (`--help` lists all):

| Option | Meaning | Default |
|---|---|---|
| `--target COLOR\|N` | buoy as target (colour, or number if the colour exists twice) | – |
| `--instruction "..."` | any task in words | from `--target` |
| `--model` | `claude-haiku-5-5` / `claude-sonnet-5-5` / `claude-opus-5-5` | Haiku |
| `--effort` | `low` … `max` | low |
| `--chart` | also send a north-up chart (land, buoys, track, no-go wedge, course line) | off |
| `--memory` / `--no-memory` | the model keeps a running progress note | on with `--instruction` |
| `--max-time S` | simulated seconds until timeout | 240 |
| `--mode paused\|realtime` | paused: the simulation waits for the model (comparable runs) | paused |
| `--period S` | seconds between decisions (paused) | 2 |
| `--start E N`, `--heading H` | different start position and heading | from scenario |
| `--stop-on-grounding S` | end the run after S seconds stuck on land (0 = sail on) | 10 |
| `--no-guard` | autopilot may steer into the no-go zone | guard on |
| `--no-thinking` | thinking off (Haiku, Sonnet only) | – |
| `--ignore-done` | keep sailing when the model says "done" | – |
| `--no-video`, `--speedup X` | skip the video / change its speed | – |

## Cost and speed (as of Nov 2026)

| Model | Per decision | Cost |
|---|---|---|
| Haiku 5.5 | 1.5–5 s | cents per run, good for tests |
| Sonnet 5.5 | 2–3 s | about $1.40–2.50 per full lap |
| Opus 5.5 | about 8 s | about $2.50–3.60 per full lap |

Test changes with Haiku or `--pilot scripted` first; Sonnet/Opus only for the real runs.

## What a run writes

Everything goes to `runs/llm_<scenario>_<date-time>/`:

| File | Content |
|---|---|
| `run.json` | settings + summary (success, end reason, time, decisions, groundings, tacks, latency, tokens, cost) + every tack |
| `decisions.jsonl` | one line per decision: state (position, heading, speed, true land distance), the exact prompt text, the model's answer (observation, land_ahead, turn, done, progress), latency, tokens |
| `frames/NNNN.jpg`, `NNNN_chart.jpg` | every image exactly as it was sent |
| `trace.csv` | boat state at 10 Hz |
| `trajectory.png` | track on the map with every decision |
| `recording.npz`, `video_<speedup>x.mp4` | for and as the video |
| `scenario.yaml` | copy of the scenario as it was run |

Quickly read through a run's decisions:

```bash
python3 -c "import json,sys;[print(f\"{(e:=json.loads(l))['t']:6.0f}s {e['turn_deg']:+5.0f}° {e['observation'][:100]}\") for l in open(sys.argv[1])]" runs/<run>/decisions.jsonl
```

## Code structure

- `scripts/llm_pilot.py`: the command line only.
- The code is the `sail_pilot` package in `src/sail_pilot/`. It's a plain Python
  package, not built by colcon.

| Module | Content |
|---|---|
| `sailing.py` | no-go zone (`NO_GO_DEG = 47`), point of sail, guard, tack detection |
| `task.py`, `observation.py` | task; what the pilot sees (`Observation`) and answers (`Decision`) |
| `render.py` | bearing scale, distance marks, chart drawings |
| `harness.py` | `PilotRun`: physics + controller node + pilot, tacks, groundings, recording |
| `pilots/claude.py` | prompts, answer schema, `ClaudePilot`, prices |
| `pilots/scripted.py` | `ScriptedPilot` (knows the target, doesn't avoid land) |
| `output.py`, `cli.py` | run folder, plot, command line |

**Adding a new pilot** (e.g. a trained VLA): one class with
`decide(observation) -> Decision` and `settings() -> dict`, then pass it to
`PilotRun(...).run(pilot)`.

**Tests** (no API calls): `pytest src/sail_pilot/test` (81 tests).

## Scenarios and maps

```bash
python3 scripts/scenario_editor.py landgraben                   # edit with the mouse (boat, waypoints, buoys)
python3 scripts/scenario_editor.py my_course --map kornaten
python3 scripts/run_simulation_graph.py --check -s landgraben   # validate a scenario
python3 scripts/render_maps.py landgraben --scenarios           # map with planned routes
python3 scripts/rescale_map.py kornaten 1:30 --dry-run          # change a map's scale
```

- Scenarios: `scenarios/*.yaml`. Maps: `maps/catalog.yaml` and the KML files.
- Landgraben: wind from the south (180°), east channel downwind, west channel upwind.

## Pitfalls

- **Don't start into the wind:** `--heading 200` with wind from 180 at speed 0
  leaves the boat stuck (in irons). Use e.g. `--heading 230`.
- **Sail controller trim step at 50° off the wind:** the controller eases the sail
  at exactly 50°, which costs about a third of the speed. The pilot therefore
  sails close-hauled at 47°. The graph planner uses 50° (`min_tack_angle`), so
  the main stack likely sails upwind slower than it could. **Still open.**
- **The chart is an "oracle":** it shows the true buoy positions. A real boat would
  know the coastline but not the buoys.
- **"done" depends on the model:** with `--instruction` there's no automatic
  success check. Check by hand whether the task was really completed
  (`trajectory.png`, `trace.csv`).
- **More explicit instructions help a lot** ("to the north", "from east to west",
  "on the south side").

## Findings so far (details in the blog post)

- Single targets: works reliably with Haiku.
- Full lap around the island: Opus did it once completely; Sonnet came close
  several times.
- Main weaknesses: misjudging land at 10–50 m, and translating camera directions
  into map directions (north/south, "passed").
- What helped most: computing values for the model (true wind, no-go zone,
  distance marks, course line), letting the autopilot do the tacks, and memory
  notes.
- Open idea: the model leans on the camera even where the chart would be more
  reliable. Test chart-only and a heading-up chart.

## Reference runs and the island task

Instruction that worked best (Sonnet followed the direction reliably only with
this explicit wording):

> Drive around the big island, start on the side with the red buoy and follow
> the shore on your right side to the north so that you are between the shore
> and the island, pass the blue buoy from east to west, then pass the green buoy
> on the south side and end between the yellow buoys

Check any run against it (winding angle, sides, closest approach, gate):
`python3 scripts/check_island_task.py runs/<run>`

| Run (in `runs/`) | Model | Result |
|---|---|---|
| `llm_landgraben_success_opus` | Opus 5.5 | full lap, through the gate, no grounding, 290 s, $3.63 (video in the blog) |
| `llm_landgraben_success_sonnet` | Sonnet 5.5 | 342° of the lap, stopped 9 m before the gate (old blue position) |
| `llm_landgraben_2026-11-06_09-57-50` | Sonnet 5.5 | explicit instruction: right direction, green passed on the wrong side, stopped early |
| `llm_landgraben_to-green` | Haiku 5.5 | "Sail to the green buoy", 57 s, < 1 cent (video in the blog) |

Note: the blue buoy was moved to the channel centre (-52.9, 44.5) after the
Sonnet "success" run; each run directory has its own `scenario.yaml`.

## Next steps (open)

1. **Chart vs camera:** a `--no-camera` (chart-only) mode and a heading-up chart,
   to test whether the model leans on the camera because its answer is
   egocentric. Cheap with Haiku on short tasks.
2. **"Which side / passed" rule** in the prompt: answer north/south and "passed"
   questions from the chart (not built).
3. **Sail trim:** smooth trim in `src/controller/controller/sail_controller.py`
   instead of the step at 50° (affects the main stack too).
4. **Systematic batch:** 5–10 runs per variant with automatic step checks, for
   success rates instead of single runs.
5. **Towards the VLA** (agreed design): high-level model splits the instruction
   into steps and tracks progress; a low-level policy per step outputs the
   heading. Data from a scripted expert (task DSL -> via points -> graph planner
   + route follower) with geometric success checks (winding angle, gate
   crossing). The run logs (images, chart, instruments, decision, ground truth)
   are already close to that format. Not started: a ROS-free Gym env and the
   task DSL / demo generator.

Blog post: `blog/using-llms-to-steer-a-sailboat/` (`index.md`, Jekyll copy
`2026-11-06-using-llms-to-steer-a-sailboat.md`, media).
