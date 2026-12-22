
from src.navigation_env import NavigationMazeEnv

env = NavigationMazeEnv()

successes = 0
episodes = 50

for seed in range(10000, 10000 + episodes):
    obs, info = env.reset(seed=seed)

    terminated = False
    truncated = False

    while not (terminated or truncated):
        current = env.agent_position
        current_distance = env.distances_to_exit[current]

        # Choose a legal neighboring cell with a smaller distance.
        action = None

        for candidate_action, (dr, dc) in env.ACTION_DELTAS.items():
            candidate = (current[0] + dr, current[1] + dc)

            if (
                env._is_valid_position(candidate)
                and env.distances_to_exit[candidate] < current_distance
            ):
                action = candidate_action
                break

        if action is None:
            raise RuntimeError("No route to exit found.")

        obs, reward, terminated, truncated, info = env.step(action)

    if info["success"]:
        successes += 1

    print(
        f"Maze {seed}: success={info['success']}, "
        f"steps={info['steps']}, "
        f"shortest_path={info['shortest_path']}"
    )

print(f"\nBFS success rate: {successes / episodes:.1%}")

env.close()
