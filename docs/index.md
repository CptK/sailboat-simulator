# Sailboat simulator

Autonomous sailing: a ROS 2 navigation stack (route planner, route follower,
controller), two simulators to sail it in, and one protocol that lets anything
else sail them too: a bot of your own, a trained policy, or a person at the
keyboard.

```mermaid
flowchart LR
    subgraph clients [Who sails]
        bot[Your bot<br/>Python, or any language]
        gym[Training<br/>Gymnasium SailEnv]
        ros[ROS stack<br/>planner, follower, controller]
    end
    subgraph sims [Simulators]
        unity[Unity sailing game<br/>waves, gusts, heel, islands, hazards]
        mujoco[MuJoCo<br/>flat water, constant wind]
    end
    bot -- simulator protocol --> unity
    gym -- simulator protocol --> unity
    ros -- protocol_bridge_node --> unity
    ros -- mujoco_sim_node --> mujoco
```

The **simulator protocol** is JSON over a WebSocket: load a race, step time,
send rudder and sail, read what happened. The Unity game serves it today; it is
also the interface your own bot programs against.

## Start here

<div class="grid cards" markdown>

- **[Sailing with Unity](unity.md)**: start the game as a simulator, run the
  starter bot, train, and watch the ROS stack sail the Unity boat live.
- **[Build your own bot](bot.md)**: what a bot sees, what it sends, how a
  race is judged, and a skeleton to start from.
- **[Simulator protocol](sim_protocol.md)**: the full specification, every
  message and field.
- **[Python client and Gym](python-client.md)**: `SimClient`, course
  helpers, `SailEnv`.
- **[Scenarios and courses](scenarios.md)**: the scenario file format and
  the race rules.

</div>

## The repository

| Where | What |
|---|---|
| `src/sim_protocol` | The protocol in Python: client, message models, course and land helpers, Gymnasium environment, starter bot. No ROS needed. |
| `src/protocol_bridge` | `protocol_bridge_node`: a protocol simulator (Unity) in place of the MuJoCo simulation node, so the ROS stack sails it unchanged. |
| `src/graph_route_planner`, `src/route_follower`, `src/controller` | The navigation stack. |
| `src/mujoco_sim` | The MuJoCo simulator and its ROS node. |
| `scenarios/`, `maps/` | Races and the water they are sailed on, including Unity's maps exported from the game. |
| `scripts/` | [Tools](../scripts/README.md): running the simulation (`sim/`), scenario and map tools (`scenarios/`), controller tuning (`tuning/`), bot checks and the LLM pilot (`bots/`). |

The main [README](../README.md) covers the ROS stack with MuJoCo: installing ROS
2, building, Docker images.
