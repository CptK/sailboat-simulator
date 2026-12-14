# controller

Holds the boat on a desired heading: the ROS node turns `/planning/desired_heading` into rudder
and sail commands, 100 times a second. The rudder uses an LQR controller (one config per boat type)
or a PID controller; the sail is trimmed from the wind angle.

```
/sense/boat_info          ─┐
/sense/wind               ─┼─> controller_node ──> /control/rudder
/planning/desired_heading ─┘                   ──> /control/sail
```

## Documentation

- [Package overview](https://cptk.github.io/sailboat-simulator/ros/api/controller/): choosing the
  rudder controller, adding a boat, using the controllers without ROS
- [The node](https://cptk.github.io/sailboat-simulator/ros/controller_node/): topics and parameters
- The same text is in the docstrings, starting with `controller/__init__.py`

## Quick start

```bash
colcon build --packages-select controller

ros2 launch controller controller.launch.py
ros2 topic pub -1 /planning/desired_heading boat_msgs/msg/Heading "{heading: 90.0}"

python scripts/tuning/heading_test.py --controller lqr    # or pid: a heading test in MuJoCo, no ROS
```

Parameters are in [`resource/parameters.yaml`](resource/parameters.yaml), the LQR configs per boat
in [`resource/lqr/`](resource/lqr).
