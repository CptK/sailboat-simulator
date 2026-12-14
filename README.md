# ROS Workshop - Autonomous Sailboat Navigation

A complete ROS2-based autonomous sailboat navigation system with physics-based simulation, PID control, and intelligent route planning.

**Guide:** [cptk.github.io/sailboat-simulator](https://cptk.github.io/sailboat-simulator/): sailing with the Unity simulator, building your own bot, and the simulator protocol (built from `docs/` by `.github/workflows/docs.yml`).

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Packages](#packages)
- [Quick Start](#quick-start)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Running the Full System](#running-the-full-system)
  - [Maps](#maps)
  - [LLM pilot](#llm-pilot)
  - [Interactive Simulation](#interactive-simulation)
  - [Launch Individual Nodes](#launch-individual-nodes)
- [Docker Deployment](#docker-deployment)
- [Key Features](#key-features)
- [Unit Conventions](#unit-conventions)
- [Development](#development)
  - [Running Tests](#running-tests)
  - [Code Structure](#code-structure)
  - [Adding New Features](#adding-new-features)
- [Performance Tips](#performance-tips)
- [Troubleshooting](#troubleshooting)

## Overview

This project implements an end-to-end autonomous sailing system that combines:
- **High-fidelity physics simulation** using MuJoCo
- **PID-based heading control** with stall recovery
- **Intelligent route planning** with tacking and jibing maneuvers
- **Real-time visualization** of boat state, wind conditions, and planned routes

The system is designed for the Sailing Team Darmstadt (STDA) and serves as both a research platform and educational tool for autonomous marine vehicle control.

## System Architecture

```
┌─────────────────────┐
│  route_planner      │  Plans routes considering wind constraints
│                     │  Handles tacking/jibing maneuvers
└──────────┬──────────┘
           │ /planning/desired_heading
           ↓
┌─────────────────────┐
│  controller         │  PID control for rudder
│                     │  Wind-relative sail trim
└──────────┬──────────┘
           │ /control/rudder, /control/sail
           ↓
┌─────────────────────┐
│  simulation         │  MuJoCo physics simulation
│                     │  Renders video or live viewer
└──────────┬──────────┘
           │ /sense/boat_info, /sense/wind
           └─────────────────────────────┘
```

## Packages

### [boat_msgs](src/boat_msgs)
Custom ROS2 message definitions for sailboat navigation.
- BoatInfo, Wind, Heading, Route, Location
- RudderAngle, SailAngle control messages
- Environment setup messages

### [mujoco_sim](src/mujoco_sim)
Physics-based sailboat simulation using MuJoCo.
- Realistic sail aerodynamics with lift/drag model
- Boom dynamics with sheet limits
- Rudder hydrodynamics and water resistance
- Video recording and live rendering
- Dynamic environment creation

### [controller](src/controller)
PID controller for rudder and lookup-based sail controller.
- Heading tracking with dynamic damping
- Stall recovery (escape from "in irons")
- Wind-relative sail trim
- Performance monitoring and plotting

### [route_planner](src/route_planner)
Autonomous route planning with sailing constraints.
- Waypoint navigation with tacking/jibing
- No-sail zone handling
- Dynamic replanning on wind changes
- Off-course detection and correction

## Quick Start

### Prerequisites

- ROS2 Jazzy (or compatible distribution)
- Python 3.10+
- Docker (optional, for containerized deployment)

### Installation

1. Clone the repository:
```bash
cd ~/
git clone <repository-url> ros_workshop
cd ros_workshop
```

2. Install dependencies:
```bash
# Install Python packages
pip install -r requirements.txt

# Install ROS dependencies
rosdep update
rosdep install --from-paths src --ignore-src -r -y
```

3. Build the workspace:
```bash
source /opt/ros/jazzy/setup.bash
colcon build
source install/setup.bash
```

### Running the Full System

The easiest way to run the complete autonomous sailing system:

```bash
python scripts/sim/run_simulation.py
```

This script will:
1. Launch all three ROS2 nodes (simulation, controller, route_planner)
2. Create an environment with buoys
3. Send a route to navigate
4. Record a video of the mission
5. Automatically terminate when the route is completed

**Configuration:** Edit `scripts/sim/run_simulation.py` to customize:
- Boat starting position
- Buoy locations and colors
- Wind direction and speed
- Route waypoints
- Video output settings

### Maps

All maps live in [`maps/`](maps) (installed as the `sail_maps` package), named in
[`maps/catalog.yaml`](maps/catalog.yaml): `landgraben`, `openwater`, `test`, and
two archipelagos from Croatia, `kornaten` and `zirje_kaprije`. Those come from
OpenStreetMap coastline exports (overpass-turbo, `natural=coastline`), cropped and
scaled down 1:30 so the boat sails between real islands. The simulation and the
graph planner load a map by its catalog name, so both always see the same
geometry; the boat collides with land.

A **scenario** is a YAML file in [`scenarios/`](scenarios) that puts a course on
a map: the boat's start, wind, buoys and via points (format in
[`scenarios/README.md`](scenarios/README.md)).

```bash
python scripts/scenarios/scenario_editor.py my_course --map kornaten       # build one with the mouse
python scripts/sim/run_simulation_graph.py --scenario zirje_kaprije  # sail a scenario
python scripts/sim/run_simulation_graph.py --list                    # list scenarios
python scripts/sim/run_simulation_graph.py --check -s my_course      # validate only
python scripts/scenarios/render_maps.py --overview --scenarios             # maps, courses, planned routes
```

To make a map bigger or smaller, run `python scripts/scenarios/rescale_map.py <map> 1:N`; it
also moves every scenario on that map (their positions are in the map's scaled
metres). To add a map, put the KML in `maps/`, add a catalog entry (for OSM exports: a
`crop`, and a `scale`) and check it with `render_maps.py <name> --overview`. To add
a course, use the editor (or copy a file in `scenarios/` and edit it); the run script checks it
(structure, and that everything is on water) before launching anything, and
`pytest scripts/scenarios/test_scenario.py` checks every scenario file.

A scenario can also hold a race **course** (start line, marks with rounding
sides, gates, finish line) with the same rules as the Unity game; see
[`scenarios/README.md`](scenarios/README.md#course). The **simulator
protocol**, one interface for MuJoCo and the Unity game, is specified in
[`docs/sim_protocol.md`](docs/sim_protocol.md). Its Python package
[`src/sim_protocol`](src/sim_protocol/README.md) needs no ROS
(`pip install -e src/sim_protocol`): the message models, a client, a Gymnasium
environment and a starter bot for hackathon participants
(`pytest src/sim_protocol/test`). Unity serves the protocol today; MuJoCo does
not yet. [`src/protocol_bridge`](src/protocol_bridge/README.md) lets the navigation stack
sail the Unity boat: `protocol_bridge_node` takes the simulation node's place
(`launch_graph.py sim:=unity`), and `scripts/sim/closed_loop.py --sim unity` runs
the same nodes deterministically against it. Unity's maps are in the catalog
as `sprint` and `archipelago` (`scripts/scenarios/export_unity_maps.py`), its courses in
`scenarios/unity_*.yaml`.

### LLM pilot

A first step towards vision-language-action models: a Claude model steers the boat
from the onboard camera image and the instruments, one course change at a time,
and the regular controller holds each course. `scripts/bots/llm_pilot.py` is the
command line; the code is the `vision_pilot` package in `src/vision_pilot` (a plain
Python package, not built by colcon):

| Module | What it holds |
|---|---|
| `sailing.py` | no-go zone, points of sail, when a turn is a tack |
| `task.py`, `observation.py` | the task; what a pilot sees each decision and what it answers |
| `render.py` | marks on the camera image (bearings, distances) and the chart |
| `harness.py` | `PilotRun`: physics + controller node + pilot, tacks, groundings |
| `pilots/` | `ClaudePilot` (prompts, schemas, prices) and `ScriptedPilot` (privileged baseline) |
| `output.py`, `cli.py` | run directories, trajectory plot, the command line |

A new pilot only needs `decide(observation) -> Decision` and `settings() -> dict`.
Tests (no API calls): `pytest src/vision_pilot/test`.

```bash
python scripts/bots/llm_pilot.py landgraben --target orange                  # paused: sim waits for the model
python scripts/bots/llm_pilot.py landgraben --target orange --mode realtime  # boat sails on while it thinks
python scripts/bots/llm_pilot.py landgraben --target orange --pilot scripted # no API: a pilot that knows the way
```

Each run writes `runs/llm_<scenario>_<time>/` with every image the model saw
(`frames/`), every answer with its latency and tokens (`decisions.jsonl`), a
summary (`run.json`), the track on the map (`trajectory.png`) and a video. Useful
options (see `--help`):

- `--model claude-sonnet-5-5` (or `claude-opus-5-5`, ...), `--effort low|medium|high|xhigh|max`,
  `--no-thinking` (Haiku and Sonnet only)
- `--chart`: also send a top-down chart (north up, buoys, boat, its track)
- `--memory` / `--no-memory`: the model keeps a running progress note, for
  multi-step tasks (on by default with `--instruction`)
- `--instruction "..."`: any task in words (no automatic success check)
- `--stop-on-grounding 10`: end the run once stuck on land this long (default; 0 sails on)
- `--no-guard`: let the autopilot steer into the no-go zone when asked (it normally
  replaces such headings with the nearest sailable one)

It needs an Anthropic API key (Anthropic Console → Settings → API Keys). Put it
in a `.env` file in the repository root:

```bash
cp .env.example .env      # then fill in ANTHROPIC_API_KEY=sk-ant-...
```

`.env` is git-ignored and docker-ignored, so it is never committed and never
copied into an image (images built in CI never see it either). A variable set in
the environment (`export`, `docker run -e ANTHROPIC_API_KEY ...`) takes
precedence over the file.

### Interactive Simulation

#### Manual Control

To manually control the sailboat with UI sliders:

```bash
python scripts/sim/play.py
```

Use the sliders in the MuJoCo viewer to control rudder and sail angles directly.

#### Controller Testing

To test and compare LQR and PID controllers with automatic sail control:

```bash
# Test LQR controller (default)
python scripts/tuning/heading_test.py --controller lqr

# Test PID controller
python scripts/tuning/heading_test.py --controller pid
```

The script automatically cycles through multiple target headings to evaluate controller performance. Configure test parameters by editing constants at the top of `scripts/tuning/heading_test.py`:
- `DESIRED_HEADINGS`: List of target headings to test
- `SECONDS_PER_HEADING`: Duration to hold each heading
- `WIND_DIRECTION_DEG`, `WIND_SPEED_MS`: Wind conditions
- `LQR_CONFIG`: LQR controller config (`src/controller/resource/lqr/`)
- `PID_KP`, `PID_KI`, `PID_KD`: PID controller tuning

### Launch Individual Nodes

You can also launch nodes separately for development and testing:

```bash
# Terminal 1 - Simulation
ros2 launch mujoco_sim mujoco_sim.launch.py

# Terminal 2 - Controller
ros2 launch controller controller.launch.py

# Terminal 3 - Route Planner
ros2 launch route_planner route_planner.launch.py
```

Then publish commands manually:

```bash
# Create environment
ros2 topic pub /env/create boat_msgs/msg/EnvironmentCreation \
  "{buoys: [{east: 0, north: 0, color: {r: 1, g: 0.5, b: 0}}], \
    wind_direction: 45.0, wind_speed: 5.0, \
    boat_east: -10.0, boat_north: -10.0}" -1

# Send target route
ros2 topic pub /planning/target_route boat_msgs/msg/Route \
  "{waypoints: [{east: 10.0, north: 10.0}, {east: 20.0, north: 20.0}]}"
```

## Docker Deployment

Pre-built multi-platform Docker images are available for both `amd64` and `arm64` architectures through GitHub Container Registry.

### Using Pre-built Images

Pull and run the latest image:

```bash
# Pull the latest image
docker pull ghcr.io/cptk/sailboat-simulator:main

# Run container
docker run -it --rm ghcr.io/cptk/sailboat-simulator:main

# Inside container, run the simulation
python3 scripts/sim/run_simulation.py
```

Available tags:
- `main` - Latest build from main branch
- `v*` - Specific version releases (e.g., `v1.0.0`)
- `sha-<commit>` - Specific commit builds

### Building Locally

Alternatively, build the image from source:

```bash
# Build image
docker build -t ros_workshop .

# Run container
docker run -it --rm ros_workshop

# Inside container, run the simulation
python scripts/sim/run_simulation.py
```

The Docker image includes:
- ROS2 Jazzy base
- All Python dependencies (with CPU-only PyTorch)
- Pre-built workspace
- Headless rendering (MUJOCO_GL=osmesa)
- Support for both amd64 and arm64 architectures

### Enabling GPU Support

The Docker image ships with CPU-only PyTorch to keep the image size small. If you need GPU acceleration for training with stable_baselines3:

```bash
# Inside the container, install PyTorch with CUDA support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Or for a different CUDA version (e.g., CUDA 11.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

Note: You'll also need to run the container with GPU access:
```bash
docker run -it --rm --gpus all ghcr.io/cptk/sailboat-simulator:main
```

## Key Features

### Physics Simulation
- **Sail aerodynamics**: Lift/drag model with angle of attack
- **No-go zone**: Realistic behavior when pointing into wind
- **Boom dynamics**: Physical sheet limits and wind-driven swing
- **Stall recovery**: Backing maneuvers when stuck in irons
- **Water resistance**: Quadratic drag with high lateral resistance from keel

### Route Planning
- **Wind-aware**: Accounts for no-sail zones and tacking requirements
- **Automatic maneuvers**: Tacking and jibing with safety checks
- **Dynamic replanning**: Adapts to wind changes and off-course drift
- **Soft waypoints**: Intermediate tacking points for upwind navigation

### Control
- **PID rudder control**: Proportional-Integral-Derivative with anti-windup
- **Dynamic damping**: Adaptive gains for stability near target
- **Stall recovery**: Hard rudder when stuck pointing into wind
- **Sail trim**: Automatic adjustment based on apparent wind angle

### Visualization
- **Live viewer**: Interactive 3D visualization with camera following boat
- **Video recording**: Automated MP4 export of missions
- **Route display**: Visual feedback of planned waypoints
- **Heading indicator**: Shows desired vs. actual heading

## Unit Conventions

Throughout the system:
- **Angles in ROS messages**: DEGREES
- **Angles in internal calculations**: RADIANS
- **Heading convention**: Nautical (0°=North, 90°=East, clockwise positive)
- **Wind direction**: Direction wind is coming FROM
- **Positions**: Meters in East-North coordinate frame
- **Velocities**: m/s

## Development

### Running Tests

```bash
scripts/run_tests.sh                    # every test suite, each in its own pytest run
scripts/run_tests.sh src/mujoco_sim     # only the suites under this path
pytest src/route_planner/test/          # one suite directly
```

`run_tests.sh` needs the built workspace (`colcon build`), or run it in the Docker image:
`docker run --rm ghcr.io/cptk/sailboat-simulator:main bash scripts/run_tests.sh`. CI runs it in
every image it builds, and publishes the image only if all suites pass.

### Code Structure

```
ros_workshop/
├── src/
│   ├── boat_msgs/           # Message definitions
│   ├── mujoco_sim/          # MuJoCo simulation
│   │   ├── mujoco_sim/
│   │   │   ├── node.py              # ROS2 node
│   │   │   ├── sailboat_simulation.py  # High-level interface
│   │   │   ├── sailboat_physics.py     # Physics models
│   │   │   └── build_env.py            # Dynamic environment
│   │   └── test/
│   ├── controller/          # PID controller
│   │   ├── controller/
│   │   │   ├── node.py          # ROS2 node
│   │   │   ├── pid.py           # PID implementation
│   │   │   ├── sail_controller.py  # Sail trim
│   │   │   └── utils.py
│   │   └── test/
│   └── route_planner/       # Mission planning
│       ├── route_planner/
│       │   ├── node.py          # ROS2 node
│       │   ├── planner.py       # Mission planner
│       │   ├── waypoint.py      # Waypoint representation
│       │   ├── segment_action.py   # Straight/tacking segments
│       │   ├── maneuver_action.py  # Tack/jibe maneuvers
│       │   └── utils.py
│       └── test/
├── scripts/                 # Tools, documented in scripts/README.md
│   ├── sim/                 # Run the simulation: run_simulation_graph.py, closed_loop.py, ...
│   ├── scenarios/           # Scenario editor, map rendering and rescaling
│   ├── tuning/              # Controller tests and plant identification
│   └── bots/                # LLM pilot, checks for bots
├── launch/                  # Launch files
├── requirements.txt         # Python dependencies
├── Dockerfile               # Container configuration
└── README.md               # This file
```

### Adding New Features

Each package contains detailed READMEs:
- [boat_msgs/README.md](src/boat_msgs/README.md) - Message definitions
- [mujoco_sim/README.md](src/mujoco_sim/README.md) - Physics and rendering
- [controller/README.md](src/controller/README.md) - Control algorithms
- [route_planner/README.md](src/route_planner/README.md) - Planning logic

## Performance Tips

- **Video recording**: Use `render_mode:=none` for faster-than-realtime simulation
- **Route planning**: Adjust `step_interval` parameter to balance responsiveness vs. CPU usage
- **Controller tuning**: Modify PID gains in `controller/node.py` for different boat characteristics

## Troubleshooting

### Video Recording Issues
If video output is missing frames or corrupted:
```bash
pip install --upgrade imageio imageio-ffmpeg
```

### MuJoCo Rendering Issues
For headless environments:
```bash
export MUJOCO_GL=osmesa
```

For GPU rendering:
```bash
export MUJOCO_GL=egl  # or 'glfw' for desktop
```

### ROS2 Build Errors
Clear build artifacts and rebuild:
```bash
rm -rf build/ install/ log/
colcon build --symlink-install
```
