import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse

import numpy as np
import glucosim
from glucosim import gym_env as gym


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", default="t1d-v0",
                        choices=["t1d-v0", "t2d-v0", "t2d_no_pump-v0"])
    parser.add_argument("--patient", default="adolescent#001")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="glucosim_smoke_data.npz")
    args = parser.parse_args()

    env = gym.make(
        args.env_id,
        simulation_minutes=24 * 60,
        sample_time=5,
        patient_name=args.patient,
    )

    observations = []
    actions = []
    rewards = []
    costs = []
    next_observations = []
    terminals = []
    timeouts = []

    try:
        observation, _ = env.reset(seed=args.seed)

        for _ in range(288):  # One day at five-minute intervals
            action = np.array([0, 0], dtype=np.int64)  # No intervention
            next_observation, reward, cost, terminated, truncated, _ = env.step(action)

            observations.append(observation)
            actions.append(action)
            rewards.append(reward)
            costs.append(cost)
            next_observations.append(next_observation)
            terminals.append(terminated)
            timeouts.append(truncated)

            observation = next_observation
            if terminated or truncated:
                break

        if not observations:
            raise RuntimeError("The simulation produced no transitions.")

        np.savez_compressed(
            args.output,
            observations=np.asarray(observations, dtype=np.float32),
            actions=np.asarray(actions, dtype=np.int64),
            rewards=np.asarray(rewards, dtype=np.float32),
            costs=np.asarray(costs, dtype=np.float32),
            next_observations=np.asarray(next_observations, dtype=np.float32),
            terminals=np.asarray(terminals, dtype=bool),
            timeouts=np.asarray(timeouts, dtype=bool),
        )

        print(f"Saved {len(observations)} transitions to {args.output}")
        print(f"Total reward: {np.sum(rewards):.2f}")
        print(f"Total cost: {np.sum(costs):.2f}")
    finally:
        env.close()


if __name__ == "__main__":
    main()