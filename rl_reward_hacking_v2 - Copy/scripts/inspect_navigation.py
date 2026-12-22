
from collections import Counter

from stable_baselines3 import PPO, DQN

from src.maze_env import MazeEnv


def inspect(algorithm, model_path, seed=123):
    print("\n" + "=" * 65)
    print(f"INSPECTING {algorithm}")
    print("=" * 65)

    env = MazeEnv(
        maze_size=9,
        max_steps=300,
        reward_mode="progress",
    )

    model_class = PPO if algorithm == "PPO" else DQN
    model = model_class.load(model_path)

    obs, info = env.reset(seed=seed)

    positions = []
    actions = Counter()
    invalid_count = 0
    total_reward = 0.0

    print(f"Start: {env.start}")
    print(f"Exit: {env.exit}")
    print(f"Shortest path: {env._distances[env.start]}")
    print("-" * 65)

    for step in range(1, 301):
        action, _ = model.predict(
            obs,
            deterministic=True,
        )

        action = int(action)

        obs, reward, terminated, truncated, info = env.step(action)
        

        positions.append(info["agent_position"])
        actions[action] += 1
        invalid_count += int(info["invalid_move"])
        total_reward += reward

        if step <= 40 or step % 50 == 0:
            print(
                f"Step {step:3d} | "
                f"Action {action} | "
                f"Position {info['agent_position']} | "
                f"Distance {info['distance_to_exit']:2d} | "
                f"Reward {reward:6.2f} | "
                f"Invalid {info['invalid_move']}"
            )

        if terminated or truncated:
            break

    unique_positions = len(set(positions))

    print("\nSUMMARY")
    print(f"Steps: {step}")
    print(f"Success: {info['success']}")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Invalid moves: {invalid_count}")
    print(f"Unique positions visited: {unique_positions}")
    print(f"Action counts: {dict(actions)}")
    print(f"Final position: {info['agent_position']}")
    print(f"Final distance: {info['distance_to_exit']}")

    print("\nMost frequently visited positions:")
    for position, count in Counter(positions).most_common(10):
        print(f"{position}: {count} visits")

    env.close()


if __name__ == "__main__":
    inspect(
        "PPO",
        "results_v2/models/PPO_progress_seed42.zip",
    )

    inspect(
        "DQN",
        "results_v2/models/DQN_progress_seed42.zip",
    )
