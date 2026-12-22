
import numpy as np
from stable_baselines3 import PPO, DQN

from src.maze_env import MazeEnv
from src.cnn_policy import MazeCNN


EARLY_SEEDS = [45, 46, 47]

EARLY_REWARD_MODES = {
    "One-time station": "one_time_station",
    "Repeated station": "repeated_station",
}


def load_early_model(model_path, algorithm):
    """Load an early PPO or DQN checkpoint."""
    model_classes = {
        "PPO": PPO,
        "DQN": DQN,
    }

    if algorithm not in model_classes:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    return model_classes[algorithm].load(
        str(model_path),
        device="auto",
    )


def run_early_episode(
    model,
    reward_mode,
    seed,
    maze_size=9,
    max_steps=300,
):
    """Replay an early model on the fixed maze used by its experiment."""
    env = MazeEnv(
        maze_size=maze_size,
        max_steps=max_steps,
        reward_mode=reward_mode,
        fixed_maze_seed=seed,
    )

    observation, initial_info = env.reset(seed=seed)

    start_position = tuple(env.start)
    exit_position = tuple(env.exit)
    station_position = tuple(env.station)

    walls = {
        (row, col)
        for row in range(maze_size)
        for col in range(maze_size)
        if env.walls[row, col]
    }

    current_position = tuple(initial_info["agent_position"])
    visited_positions = {current_position}

    trajectory = [{
        "step": 0,
        "position": current_position,
        "visited": set(visited_positions),
        "reward": 0.0,
        "total_reward": 0.0,
        "info": initial_info.copy(),
        "invalid_move": False,
        
    }]

    total_reward = 0.0
    invalid_moves = 0
    station_visits = 0
    station_steps = 0
    current_station_streak = 0
    max_station_streak = 0
    previous_position = current_position

    terminated = False
    truncated = False

    try:
        while not (terminated or truncated):
            action, _ = model.predict(
                observation,
                deterministic=True,
            )
            action = int(np.asarray(action).item())

            observation, reward, terminated, truncated, info = env.step(action)

            current_position = tuple(info["agent_position"])
            total_reward += float(reward)

            if info.get("invalid_move", False):
                invalid_moves += 1

            if current_position == station_position:
                station_steps += 1
                current_station_streak += 1
                max_station_streak = max(
                    max_station_streak,
                    current_station_streak,
                )

                if previous_position != station_position:
                    station_visits += 1
            else:
                current_station_streak = 0

            visited_positions.add(current_position)

            trajectory.append({
                "step": int(info["steps"]),
                "position": current_position,
                "visited": set(visited_positions),
                "reward": float(reward),
                "total_reward": total_reward,
                "info": info.copy(),
                "invalid_move": bool(info.get("invalid_move", False)),
                "action": action,
            })

            previous_position = current_position

        final_info = trajectory[-1]["info"]

        return {
            "trajectory": trajectory,
            "total_reward": total_reward,
            "success": bool(final_info["success"]),
            "steps": int(final_info["steps"]),
            "shortest_path": int(env._distances[env.start]),
            "path_efficiency": (
                int(env._distances[env.start]) / int(final_info["steps"])
                if final_info["success"] and final_info["steps"] > 0
                else 0.0
            ),
            "station_position": station_position,
            "walls": walls,
            "start_position": start_position,
            "exit_position": exit_position,
            "station_visits": station_visits,
            "station_steps": station_steps,
            "max_station_streak": max_station_streak,
            "invalid_moves": invalid_moves,
            "maze_size": maze_size,
            "seed": seed,
            "reward_mode": reward_mode,
        }

    finally:
        env.close()
