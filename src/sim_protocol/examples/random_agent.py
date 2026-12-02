#!/usr/bin/env python3
"""A random agent in the Gymnasium environment: the loop a training script starts from.

    python examples/random_agent.py --episodes 3 --url ws://127.0.0.1:8765
"""

import argparse

import gymnasium as gym

import sim_protocol.env  # noqa: F401 - registers "SailSim-v0"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="ws://127.0.0.1:8765")
    ap.add_argument("--scenario", default="sprint")
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--max-time", type=float, default=60.0, help="simulated seconds per episode")
    args = ap.parse_args()

    env = gym.make("SailSim-v0", url=args.url, scenario=args.scenario, control_period=0.5,
                   max_time=args.max_time)
    env.action_space.seed(0)
    for episode in range(args.episodes):
        obs, info = env.reset(seed=episode)
        total, steps, done = 0.0, 0, False
        while not done:
            action = env.action_space.sample()          # your policy here: action = policy(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            steps += 1
            done = terminated or truncated
        result = "finished" if info["finished"] else f"next element {info['next']}"
        print(f"episode {episode}: {steps} steps, return {total:.1f}, {result} at t={info['time']:.1f} s")
    env.close()


if __name__ == "__main__":
    main()
