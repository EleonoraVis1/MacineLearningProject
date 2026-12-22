
from collections import Counter

from sb3_contrib import MaskablePPO

from src.navigation_env import NavigationMazeEnv


MODEL_PATH = "navigation_v3/models/maskable_ppo_seed42"
MAZE_SEED = 10023


env = NavigationMazeEnv()
model = MaskablePPO.load(MODEL_PATH)

obs, info = env.reset(seed=MAZE_SEED)

print("Initial maze:")
env.render()

print("Shortest path:", info["shortest_path"])
print("\nAgent trajectory:\n")

visited = []

terminated = False
truncated = False

while not (terminated or truncated):
    position = env.agent_position
    distance = env.distances_to_exit[position]

    action, _ = model.predict(
        obs,
        deterministic=True,
        action_masks=env.action_masks(),
    )

    action = int(action)

    obs, reward, terminated, truncated, info = env.step(action)

    visited.append(position)

    action_name = {
        0: "UP",
        1: "DOWN",
        2: "LEFT",
        3: "RIGHT",
    }[action]

    print(
        f"Step {env.steps:3}: "
        f"{action_name:5} | "
        f"Position: {env.agent_position} | "
        f"Distance: {info['distance_to_exit']} | "
        f"Reward: {reward:.2f}"
    )

print("\nFinal maze:")
env.render()

print("Success:", info["success"])
print("Steps:", info["steps"])
print("Unique positions visited:", len(set(visited)))
print("Most visited positions:", Counter(visited).most_common(5))

env.close()
