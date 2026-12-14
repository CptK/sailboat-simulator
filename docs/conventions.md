[](){#conventions-page}
# Conventions

Units, frames and signs used across the project. Everything a node, a bot or a simulator exchanges
follows the first table; the other two only matter when reading or changing the code behind them.

## Between components: messages and protocol

The ROS messages (`src/boat_msgs/msg`) and the [simulator protocol](sim_protocol.md#conventions)
share one convention, so the ROS adapter (`protocol_bridge`) only renames fields and converts the yaw
rate.

| Quantity | Unit | Convention |
|---|---|---|
| Position | m | east, north in the map's local frame; ROS calls them `x` (east) and `y` (north) |
| Velocity | m/s | over ground, east and north components |
| Heading, bearing | deg | compass, [0, 360): 0 = north, 90 = east, clockwise |
| Wind direction | deg | compass, the direction the wind blows **from**: 0 = wind from the north |
| Yaw rate | rad/s in ROS, deg/s in the protocol | + = clockwise (turning to starboard) |
| Rudder | deg | [−45, 45], + = the boat turns right (to starboard) |
| Sail | deg | [0, 90], how far the boom may swing out: 0 = sheeted in, 90 = fully out |
| Boom | deg | actual boom angle, + = boom out to starboard |
| Speed | m/s | ROS messages and the protocol never use knots |
| Time | s | simulated seconds; ROS nodes run on `/clock` when the simulation publishes it |

The sail command has no side: the boom swings to leeward by itself, and the command only limits how
far. A value a simulator does not model (heel and depth in MuJoCo) is `null` in the protocol; see
[its conventions](sim_protocol.md#conventions) for those and the race clock.

## Inside the controllers

The controller node converts every angle to **radians** before handing it to the controllers
(`ControllerInfo` in `controller.utils`), and keeps the **nautical** orientation: 0 = north,
clockwise positive. The controllers return degrees again, ready to publish.

| Quantity | Unit | Convention |
|---|---|---|
| Heading, desired heading | rad | [0, 2π), 0 = north, π/2 = east, clockwise |
| Wind angle | rad | [0, 2π), the direction the wind blows from |
| Yaw rate | rad/s | + = clockwise |
| Heading error | rad | desired minus actual, normalized to [−π, π] (the shorter way round); + = turn to starboard |
| Rudder, sail output | deg | as in the messages |

## Mathematical convention (inside the maths)

Two places switch to the mathematical orientation, **0 = east, counterclockwise positive**, because
the physics or the control theory is written that way:

- **The MuJoCo simulation** (`mujoco_sim.sailboat_simulation`) models the boat in the world frame
  x = east, y = north, with the yaw angle measured from east counterclockwise. It converts to
  compass degrees (`heading = 90° − yaw`) and negates the yaw rate before publishing.
- **The LQR controller** (`controller.lqr`) solves its gains in the mathematical convention: it
  converts heading and yaw rate on the way in, which is why its input matrix `B` is negative
  (positive, starboard rudder turns the bow clockwise, i.e. negatively).

Everything outside these two uses the conventions above.

## Port and starboard

Seen from the boat looking forward, **starboard** is right and **port** is left. A positive rudder
turns the boat to starboard, a positive yaw rate is a turn to starboard, and a positive heading
error means the desired heading lies to starboard. Starboard tack means the wind comes from
starboard (the boom is out to port).
