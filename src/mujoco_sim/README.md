# simulation

A sailboat in MuJoCo, standing in for the real boat: it applies the rudder and sail commands,
publishes the boat's state, the wind and groundings, and draws the run live, into a video, or as a
recording that `render_video` turns into a video afterwards. Open water, or a map whose land the
boat cannot sail through.

```
/control/rudder, /control/sail ──> mujoco_sim_node ──> /sense/boat_info, /sense/wind, ...
```

## Documentation

- [Package overview](https://cptk.github.io/sailboat-simulator/ros/api/mujoco_sim/): how the boat
  moves, running it with and without ROS, the videos
- [The node](https://cptk.github.io/sailboat-simulator/ros/mujoco_sim_node/): topics and
  parameters
- The same text is in the docstrings, starting with `mujoco_sim/__init__.py`

## Quick start

```bash
colcon build --packages-select mujoco_sim

python3 scripts/sim/run_simulation_graph.py                                  # the whole stack
ros2 launch mujoco_sim mujoco_sim.launch.py render_mode:=viewer          # the node alone
ros2 run mujoco_sim render_video                                         # video of the latest run
python3 scripts/sim/play.py                                                  # sail by hand, no ROS
pytest src/mujoco_sim/test                                               # needs MuJoCo, no ROS
```

The boat's model is [`resource/sailboat.xml`](resource/sailboat.xml); maps are in the
repository's [`maps/`](../../maps) directory.
