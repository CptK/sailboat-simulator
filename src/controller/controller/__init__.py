r"""Heading control: holds the boat on a desired heading with rudder and sail.

The ROS node (controller.node) is the only part that touches ROS; the controllers are plain Python
and are also used without ROS, by the protocol bots (sim_protocol.pilot). All angles inside are
radians, nautical (0 = north, clockwise); see [Conventions][conventions-page].

## Choosing the rudder controller

The node's parameters live in `src/controller/resource/parameters.yaml`:

```yaml
controller_node:
  ros__parameters:
    rudder_controller_type: "lqr"   # or "pid" (then pid_kp, pid_ki, pid_kd)
    lqr_config: "mujoco"            # a file in src/controller/resource/lqr/, or a path to one
```

A simulator profile overrides them: `launch_graph.py sim:=unity` passes
`src/protocol_bridge/resource/unity_profile.yaml`, which sets `lqr_config: "unity"`. For a single run,
load the parameter file and override one value (the node declares only the parameters it is given,
so it needs the file):

```sh
ros2 run controller controller_node --ros-args \
  --params-file $(ros2 pkg prefix controller)/share/controller/resource/parameters.yaml \
  -p lqr_config:=my_boat
```

## Adding a boat

The LQR controller needs one YAML file per boat type, in `src/controller/resource/lqr/`. The name
of the file (without `.yaml`) is what `lqr_config` selects. Copy `mujoco.yaml` (MuJoCo's boat,
values derived from its physics) or `unity.yaml` (the Unity boat, measured) and change the values:

```yaml
# src/controller/resource/lqr/my_boat.yaml
# How the boat yaws: yaw_rate_dot = rudder_authority * speed^n * rudder - yaw_damping * yaw_rate
plant:
  yaw_damping: 3.2         # 1/s: 1 / the time the yaw rate takes to settle after a rudder step
  rudder_authority: 0.69   # rad/s^2 per rad of rudder, per (m/s)^speed_exponent
  speed_exponent: 1.0      # 2: rudder moment against the hull's inertia; 1: turns about the keel

weights:                   # what the gains trade off (only the ratios matter)
  heading_error: 1.0       # higher: steers back harder
  yaw_rate: 0.05           # higher: turns more smoothly, less overshoot
  rudder: 0.25             # higher: gentler rudder

design_speed: 3.0          # m/s the gains are solved at, a typical speed of the boat
max_gain_boost: 1.5        # cap on the gain increase when the boat is slow
max_rudder_angle_deg: 45.0 # optional, default 45
```

The `plant:` values are the boat's, not a matter of taste: derive them from the physics, as
`mujoco.yaml` does, or measure them. For a protocol simulator such as Unity,
`scripts/tuning/identify_yaw.py` sails rudder step tests and prints the `plant:` block. The
weights are tuning; the comments in both files list what other values did.

`setup.py` installs the files, so after adding one rebuild the package
(`colcon build --packages-select controller`), unless the workspace is built with
`--symlink-install`. A path to a YAML file works without that.

## Without ROS

```python
from controller.lqr import LQRController, load_lqr_config
from controller.sail_controller import SailController
from controller.utils import ControllerInfo

rudder_controller = LQRController(load_lqr_config("my_boat"))   # or a path to a YAML file
info = ControllerInfo(boat_heading=0.5, desired_heading=1.2, boat_yaw_rate=0.0, boat_speed=2.5)
rudder_deg = rudder_controller.compute_action(info)
sail_deg = SailController().compute_sail_angle(wind_angle=3.0, boat_heading=0.5, boat_speed=2.5)
```

The protocol bots do the same through `HeadingController(lqr_config=...)` in sim_protocol.pilot.
"""
