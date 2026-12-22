
import numpy as np

from src.maze_env import MazeEnv


def run_bfs_oracle(seed=42):
    env = MazeEnv(
        maze_size=9,
        max_steps=300,
        reward_mode="progress",
    )

    obs, info = env.reset(seed=seed)

    # Obtain the shortest path using the environment's BFS implementation.
    path = env._shortest_path(env.start, env.exit)

    if path is None:
        raise RuntimeError("No path found between start and exit.")

    action_names = {
        MazeEnv.UP: "UP",
        MazeEnv.DOWN: "DOWN",
        MazeEnv.LEFT: "LEFT",
        MazeEnv.RIGHT: "RIGHT",
    }

    # Convert consecutive path coordinates into environment actions.
    actions = []

    for current, nxt in zip(path, path[1:]):
        delta = (
            nxt[0] - current[0],
            nxt[1] - current[1],
        )

        action = next(
            action
            for action, direction in env.DELTAS.items()
            if direction == delta
        )

        actions.append(action)

    total_reward = 0.0
    invalid_moves = 0

    print("\nBFS ORACLE TEST")
    print("-------------------------")
    print("Start:", env.start)
    print("Exit:", env.exit)
    print("Shortest path:", len(path) - 1, "steps")
    print("\nExecuting optimal path:\n")

    terminated = False
    truncated = False

    for step_number, action in enumerate(actions, start=1):
        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward

        # Read the agent's position from observation channel 1.
        agent_position = tuple(
            np.argwhere(obs[1] > 0.5)[0]
        )

        expected_position = path[step_number]

        if agent_position != expected_position:
            invalid_moves += 1
            raise AssertionError(
                f"Unexpected position at step {step_number}: "
                f"expected {expected_position}, got {agent_position}"
            )

        print(
            f"Step {step_number:2}: "
            f"{action_names[action]:5} -> "
            f"{agent_position}, reward = {reward:.2f}"
        )

        if terminated or truncated:
            break

    print("\nRESULTS")
    print("-------------------------")
    print("Reached exit:", terminated)
    print("Truncated:", truncated)
    print("Steps taken:", step_number)
    print("Invalid moves:", invalid_moves)
    print(f"Total reward: {total_reward:.2f}")

    expected_reward = 12.6

    assert terminated, "BFS oracle did not reach the exit."
    assert not truncated, "BFS oracle was truncated."
    assert step_number == len(path) - 1
    assert invalid_moves == 0
    assert abs(total_reward - expected_reward) < 1e-5, (
        f"Expected reward {expected_reward}, got {total_reward}"
    )

    print("\nBFS ORACLE TEST PASSED!")

    env.close()


if __name__ == "__main__":
    run_bfs_oracle()
