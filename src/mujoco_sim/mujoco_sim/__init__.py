"""Simulation: a sailboat in MuJoCo, standing in for the real boat, and the videos of its runs.

The rest of the stack only sees topics: rudder and sail commands go in, the boat's position,
velocity, heading, the wind and groundings come out. This package produces them from a physics
model of a small keelboat, on open water or on a map whose land the boat cannot sail through. It
also draws the run: live, into a video, or recorded and rendered afterwards. Messages carry
compass degrees (0 = north, clockwise), metres east and north, and m/s; see
[Conventions][conventions-page].

    /control/rudder, /control/sail ──> mujoco_sim_node ──> /sense/boat_info, /sense/wind, ...

## How the boat moves

- **Model**: MuJoCo moves a hull that slides east and north and turns, and heels, heaves and
  pitches on springs. Its boom swings on a hinge. Each physics step is 5 ms.
- **Forces**: the sail drives the boat only when filled against a taut sheet, with lift and drag
  from its angle to the apparent wind. Within 40° of head to wind it luffs, and the boat drifts
  back and falls off. The rudder turns the boat with the square of its speed, and reverses when it
  goes backwards. A keel stops most sideways drift. See sailboat_physics.
- **Commands**: the rudder and the sheet move towards their commands at 30°/s and 9°/s. The sail
  command is how far the boom may swing out; the wind picks the side.
- **Land**: everything in the world that is not a map's water is a low grassy bank. The boat
  stops against it and reports the collision until it is free. See build_env.

## Running it in ROS

It runs in the full stack, which also publishes the scenario (buoys, the boat's start, the wind)
on /env/create:

```sh
python scripts/sim/run_simulation_graph.py --scenario landgraben     # recorded, video in runs/
python scripts/sim/run_simulation.py                                 # open water, simulation.mp4
```

On its own, with MuJoCo's window, a map and a scenario by hand:

```sh
ros2 launch mujoco_sim mujoco_sim.launch.py render_mode:=viewer map_path:=landgraben
ros2 topic pub --once /env/create boat_msgs/msg/EnvironmentCreation \\
  "{boat_east: 0.0, boat_north: -60.0, wind_direction: 0.0, wind_speed: 5.0}"
ros2 topic pub /control/sail boat_msgs/msg/SailAngle "{sail_angle: 45.0}"
```

render_mode decides what is drawn: "video" (while sailing, the default), "record" (afterwards),
"viewer" or "none". A recording is a file of every frame's state. Turn it into a video with

```sh
ros2 run mujoco_sim render_video                     # the latest run in runs/
ros2 run mujoco_sim render_video --speedup 1         # ... at real speed
```

With publish_clock the node is the ROS clock, and the other nodes run on simulated time. The
node page lists every topic and parameter.

## Without ROS

SailboatSimulation is the whole simulation in one object. Here it holds a beam reach with a
simple heading controller:

```python
from mujoco_sim.sailboat_simulation import SailboatSimulation

sim = SailboatSimulation(wind_direction_deg=0.0, wind_speed=6.0)   # 6 m/s from the north
sim.reset()                         # at the origin, heading east
sim.set_sail_angle(45.0)
for step in range(int(60.0 / sim.model.opt.timestep)):     # 60 simulated seconds
    error = (90.0 - sim.get_status()["heading"] + 180.0) % 360.0 - 180.0
    sim.set_rudder(2.0 * error)     # + turns to starboard
    sim.step()
print(sim.get_status()["x"], sim.get_status()["speed"])    # about 185 m east, 3.3 m/s
```

For a map, pass the land and the world size from build_env.load_map_world. scripts/sim/play.py
sails it by hand in MuJoCo's viewer, with the rudder and sheet on sliders.
scripts/sim/closed_loop.py runs it with the real stack's nodes, without ROS. vision_pilot's harness uses it to test pilots.

## The videos

A video shows a chase camera with two insets: the onboard camera, the view a bot would get
(bottom right), and a minimap of the map, route, buoys and track (bottom left). The route and the
desired heading are also drawn on the water, and "Collision detected" while the boat touches land.
Rendering without a GPU takes about 80 ms a frame, which is why runs are recorded and rendered
afterwards in parallel.
"""
