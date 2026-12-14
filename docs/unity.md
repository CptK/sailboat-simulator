[](){#unity-page}
# Sailing with Unity

The Unity sailing game (`unity-sailboat`) is a simulator as well as a game:
started with its protocol server, it waits for a client on
`ws://127.0.0.1:8765` and lets that client load races and sail its boats. Its
boat is a 6.5 m keelboat on waves, in gusty and shifting wind, among islands,
buoys and (optionally) barrels, whales and motorboats.

This page gets you from nothing to a boat sailing a race: first your own
Python, then the ROS navigation stack.

## What you need

| | For |
|---|---|
| Unity **6000.3.28f1** and the `unity-sailboat` project | the simulator |
| Python 3.10 or newer | bots, training, the scripts here |
| Docker Desktop | the ROS stack (it runs in a container; no ROS install needed) |
| this repository, checked out next to `unity-sailboat` | the ROS stack from the Unity menu |

```
Workspace/
  unity-sailboat/          the game
  sailboat-simulator/      this repository
```

## 1. Start the simulator

=== "In the editor (to watch)"

    Open the project in Unity, then choose **SailSim ▸ Play with protocol
    server** (not while already playing: stop Play first). The game enters
    Play mode and the Console says:

        SAILSIM protocol server listening on ws://127.0.0.1:8765

    The game now waits for a client; when one loads a race, you watch it
    sail. Pressing Play normally starts the game without the server.

=== "Headless (fast, for bots and training)"

    From a **copy** of the project (batch mode cannot open a project the
    editor has open):

    ```bash
    /Applications/Unity/Hub/Editor/6000.3.28f1/Unity.app/Contents/MacOS/Unity \
      -batchmode -nographics -projectPath <copy of unity-sailboat> \
      -executeMethod SailSim.Protocol.EditorTools.ProtocolServerRunner.Run \
      -sailsim-server 8765 -logFile server.log
    grep SAILSIM server.log      # "... listening on ws://127.0.0.1:8765"
    ```

    It serves until killed. `-nographics` means no cameras: `render` (and
    videos) need it left out.

The server takes **one client at a time**; a second connection is refused
until the first closes. It listens on 127.0.0.1 only (a Docker container
reaches it as `host.docker.internal`).

## 2. Sail it from Python

```bash
pip install -e "src/sim_protocol[pilot]"        # the client, and the autopilot (steer by heading)
pip install -e "src/sim_protocol[gym]"          # + Gymnasium, for training
```

Run the starter bot, a hundred lines that sail any course:

```bash
python src/sim_protocol/examples/starter_bot.py               # Island Sprint
python src/sim_protocol/examples/starter_bot.py --opponent    # race Unity's own bot
python src/sim_protocol/examples/starter_bot.py --hazards --seed 5    # barrels, whales, motorboats
```

It decides headings; the autopilot (the navigation stack's controller) steers
them and trims the sail. It finishes Island Sprint in about 171-176 s; Unity's
built-in bot takes about 160 s. [Build your own bot](bot.md) explains what it
reads and sends, and how to beat it.

The client in a few lines:

```python
from sim_protocol import SimClient
from sim_protocol.pilot import Autopilot

with SimClient("ws://127.0.0.1:8765") as sim:
    sim.load("sprint", boats=["me"])
    pilot = Autopilot(sim)
    obs = pilot.reset(seed=1)
    while not obs.boats["me"].race.finished and obs.time < 300:
        obs = pilot.step(0.5, {"me": 120.0})             # sail compass heading 120 for 0.5 s
        # or direct: obs = sim.step(0.2, {"me": (5.0, 60.0)})   # rudder, sail in degrees
```

### Train a policy

```python
import gymnasium as gym
import sim_protocol.env                                  # registers "SailSim-v0"

env = gym.make("SailSim-v0", url="ws://127.0.0.1:8765", scenario="sprint")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

Lockstep and deterministic: the same seed and actions give the same run.
Observation, action, reward and options are in
[Python client and Gym](python-client.md#gymnasium).

## 3. Watch the ROS stack sail the Unity boat

The navigation stack (graph route planner, route follower, LQR controller)
sails the Unity boat through `protocol_bridge_node`, which stands in for the MuJoCo
simulation node: it publishes the same `/sense/*` topics from what Unity
observes and sends `/control/*` to Unity. The stack runs unchanged, with
parameters tuned for the bigger, slower-turning Unity boat
(`src/protocol_bridge/resource/unity_profile.yaml`).

### One click, from the Unity editor

With Docker Desktop running, choose **SailSim ▸ Race the ROS stack ▸ Island
Sprint** (or *Archipelago*, or *... vs Unity bot* to race the game's own bot).
Unity enters Play mode with the server on and starts the stack in a Docker
container beside it. What happens:

1. The first time only, the image `ghcr.io/cptk/sailboat-simulator:main` is
   pulled. It is not updated on its own: `docker pull` it after updating this
   repository (the Console says so when it is too old).
2. The ROS packages are built from your checkout, so local edits are what
   runs.
3. The planner builds its graph of the map: about **30 s** on Island Sprint.
   The game stays frozen meanwhile, so no race time is lost.
4. The countdown runs and the boat sails. The ROS boat is held at its start
   slot until the gun: the stack has no start logic yet, so it starts from
   standstill behind the line while the Unity bot is already moving.

Lines from the stack appear in the Console as `ROS: ...`; everything is in
`Logs/ros_live.log` in the Unity project. Leaving Play mode stops the
container. If this repository is not at `../sailboat-simulator`, choose
**SailSim ▸ Race the ROS stack ▸ Choose sailboat-simulator folder...**.

### By hand

The menu runs [`scripts/sim/unity_live.sh`](../scripts/sim/unity_live.sh); with the
server already started (step 1, in the editor):

```bash
scripts/sim/unity_live.sh                                  # scenarios/unity_sprint.yaml
scripts/sim/unity_live.sh unity_archipelago opponent:=true
scripts/sim/unity_live.sh unity_sprint seed:=3 wave_height:=1.5 hazards:=true
scripts/sim/unity_live.sh --stop
```

Extra arguments are launch arguments of `launch/launch_graph.py`, which also
runs without the script wherever ROS 2 Jazzy is installed:

```bash
ros2 launch launch/launch_graph.py sim:=unity scenario:=scenarios/unity_sprint.yaml map:=sprint
```

### Deterministic runs, results and videos

`scripts/sim/closed_loop.py` runs the planner, follower and controller in one
process with the simulator in lockstep, as fast as it steps. Use it to compare
parameter changes or weather, and to record videos (the server needs graphics
for that: leave out `-nographics`).

```bash
python3 scripts/sim/closed_loop.py unity_sprint --sim unity --plot run.png
python3 scripts/sim/closed_loop.py unity_sprint --sim unity --wind 0 14 --wave-height 1.5 --opponent
python3 scripts/sim/closed_loop.py unity_sprint --sim unity --video run.mp4 --camera chase
python3 scripts/sim/closed_loop.py unity_sprint --sim unity --set-controller lqr_config=my_boat.yaml
```

It prints the race result (finish time, marks touched, groundings) and the
opponent's time with `--opponent`. Not for watching live: the world pauses
whenever the planner computes.

The LQR's yaw model for the Unity boat (`src/controller/resource/lqr/unity.yaml`)
was measured with rudder step tests; after a change to the boat's physics,
measure it again and copy the printed `plant:` values into that file:

```bash
python3 scripts/tuning/identify_yaw.py            # both physics profiles, ~1 min headless
```

## Maps and scenarios

Unity's maps `sprint` (Island Sprint) and `archipelago` are in this
repository too, exported from the game (`maps/unity_sprint.geojson`,
`maps/unity_archipelago.geojson`, catalogued as `sprint` and `archipelago`).
Unity sends each map's land with every `load`, and
[`scripts/scenarios/export_unity_maps.py`](../scripts/scenarios/export_unity_maps.py) turns that into
these files; rerun it when a map changes in the game.

A client loads either a race the game knows by name (`sprint`,
`archipelago`) or a scenario file from `scenarios/`, sent inline: your own
course on one of Unity's maps, in the [scenario format](scenarios.md).
`scenarios/unity_sprint.yaml` and `scenarios/unity_archipelago.yaml` are the
game's own courses in that format, with the waypoints the ROS stack sails.

## Troubleshooting

| Symptom | Cause |
|---|---|
| `ConnectionRefusedError` | No server: the game is not in Play mode with the server, or the headless process ended (see `server.log`). |
| `unsupported`, then the connection closes | Another client is still connected (an earlier script, a container): stop it. |
| The menu item does nothing | The game was already playing: stop Play, then choose it again. |
| `render` raises `unsupported` | The server runs with `-nographics`. |
| The ROS boat does not move for half a minute | The planner is building its graph; see `Logs/ros_live.log`. |
| "Docker is not running" in the Console | Start Docker Desktop. |
| The game view looks zoomed in and pixelated | The Game view's *Scale* slider is above 1x. |
