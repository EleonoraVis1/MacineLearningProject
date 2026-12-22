
import numpy as np
from src.maze_env import MazeEnv


def inspect_observation(seed):
    env = MazeEnv(
        maze_size=9,
        max_steps=300,
        reward_mode="progress",
    )

    obs, _ = env.reset(seed=seed)

    print(f"\nSEED {seed}")
    print("Observation shape:", obs.shape)

    channel_names = [
        "Walls",
        "Agent",
        "Exit",
        "Station",
        "Station collected",
    ]

    for i, name in enumerate(channel_names):
        print(f"\n{name}:")
        print(obs[i].astype(int))

    print("\nAgent position:", env.start)
    print("Exit position:", env.exit)

    env.close()

    return obs


def main():
    train_obs = inspect_observation(42)
    unseen_obs = inspect_observation(123)

    print("\nOBSERVATION COMPARISON")
    print("----------------------")

    print("Identical:", np.array_equal(train_obs, unseen_obs))
    print("Different elements:", np.sum(train_obs != unseen_obs))
    print("Total elements:", train_obs.size)


if __name__ == "__main__":
    main()
