import os

# Set this before importing GlucoSim/JAX for a consistent CPU run.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse

import numpy as np
import glucosim  # Registers GlucoSim environments.
from glucosim import gym_env as gym


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", choices=["t1d-v0", "t2d-v0", "t2d_no_pump-v0"],
                        default="t1d-v0")
    parser.add_argument("--patient", default="adolescent#001")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    env = gym.make(
        args.env_id,
        simulation_minutes=24 * 60,
        sample_time=5,
        patient_name=args.patient,
    )

    try:
        observation, _ = env.reset(seed=args.seed)
        cgm_values = [float(observation[0])]
        total_reward = 0.0
        total_cost = 0.0
        steps = 0
        terminated = truncated = False

        # One simulated day at five-minute intervals is at most 288 steps.
        no_intervention = np.array([0, 0], dtype=np.int64)

        while not (terminated or truncated) and steps < 288:
            observation, reward, cost, terminated, truncated, _ = env.step(
                no_intervention
            )

            observation = np.asarray(observation)
            if not np.isfinite(observation).all():
                raise ValueError(f"Non-finite observation at step {steps + 1}")
            if not np.isfinite([reward, cost]).all():
                raise ValueError(f"Non-finite reward or cost at step {steps + 1}")

            cgm_values.append(float(observation[0]))
            total_reward += float(reward)
            total_cost += float(cost)
            steps += 1

        if steps == 0:
            raise RuntimeError("The simulation ended without taking any steps.")

        cgm = np.asarray(cgm_values)
        time_in_range = np.mean((cgm >= 70) & (cgm <= 180)) * 100

        print(f"Environment: {args.env_id}")
        print(f"Virtual patient: {args.patient}")
        print(f"Seed: {args.seed}")
        print(f"Steps completed: {steps}")
        print(f"CGM min / mean / max: {cgm.min():.1f} / {cgm.mean():.1f} / "
              f"{cgm.max():.1f} mg/dL")
        print(f"Time in range (70-180): {time_in_range:.1f}%")
        print(f"Total reward: {total_reward:.2f}")
        print(f"Total safety cost: {total_cost:.2f}")
        print(f"Episode ended: terminated={terminated}, truncated={truncated}")
        print("Smoke test passed.")

    finally:
        env.close()


if __name__ == "__main__":
    main()