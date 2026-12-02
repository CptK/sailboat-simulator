"""A protocol simulator (docs/sim_protocol.md), such as the Unity game, in place of the MuJoCo simulation.

- ``sim_bridge.physics.ProtocolPhysics``: the simulator as SailboatSimulation-like physics
  (scripts/closed_loop.py --sim unity uses it); no ROS needed.
- ``sim_bridge.node``: sim_bridge_node, the simulation node's topics over it.

Needs the sim_protocol package (pip install -e src/sim_protocol, in requirements.txt).
"""
