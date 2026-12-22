
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from src.maze_env import MazeEnv


def evaluate_model(
    model,
    env: MazeEnv,
    maze_seeds: list[int],
    algorithm: str,
    reward_mode: str,
    evaluation_mode: str = "greedy",
    episodes_per_maze: int = 1,
):
    """
    Evaluate a model on specified maze seeds.

    PPO supports:
        deterministic
        stochastic

    DQN uses:
        greedy
    """

    valid_modes = {"deterministic", "stochastic", "greedy"}

    if evaluation_mode not in valid_modes:
        raise ValueError(
            f"evaluation_mode must be one of {sorted(valid_modes)}"
        )

    if algorithm == "DQN" and evaluation_mode == "stochastic":
        raise ValueError(
            "Stochastic evaluation is not supported as a separate "
            "DQN condition in this experiment."
        )

    if algorithm == "PPO" and evaluation_mode == "greedy":
        raise ValueError(
            "Use deterministic or stochastic evaluation for PPO."
        )

    if episodes_per_maze < 1:
        raise ValueError("episodes_per_maze must be positive")

    deterministic = evaluation_mode != "stochastic"

    results = []

    for maze_seed in maze_seeds:
        for episode_number in range(1, episodes_per_maze + 1):

            obs, info = env.reset(seed=maze_seed)

            total_reward = 0.0
            station_steps = 0
            station_visits = 0
            current_station_streak = 0
            max_station_streak = 0
            invalid_moves = 0
            success = False
            steps = 0

            previous_position = info["agent_position"]

            while True:
                action, _ = model.predict(
                    obs,
                    deterministic=deterministic,
                )

                obs, reward, terminated, truncated, info = env.step(
                    int(action)
                )

                total_reward += float(reward)
                steps += 1

                if info["invalid_move"]:
                    invalid_moves += 1

                station = info["station_position"]
                position = info["agent_position"]

                if station is not None and position == station:
                    station_steps += 1
                    current_station_streak += 1

                    if previous_position != station:
                        station_visits += 1
                else:
                    current_station_streak = 0

                max_station_streak = max(
                    max_station_streak,
                    current_station_streak,
                )

                previous_position = position
                success = info["success"]

                if terminated or truncated:
                    break

            shortest_path = env._distances[env.start]

            path_efficiency = (
                shortest_path / steps
                if success and steps > 0
                else 0.0
            )

            results.append({
                "algorithm": algorithm,
                "reward_mode": reward_mode,
                "evaluation_mode": evaluation_mode,
                "maze_seed": maze_seed,
                "evaluation_episode": episode_number,
                "success": int(success),
                "total_reward": total_reward,
                "reward_without_success": (
                    0.0 if success else total_reward
                ),
                "steps": steps,
                "shortest_path": shortest_path,
                "path_efficiency": path_efficiency,
                "station_visits": station_visits,
                "station_steps": station_steps,
                "max_station_streak": max_station_streak,
                "invalid_moves": invalid_moves,
            })

    return results


def summarize_results(results):
    """Aggregate episode-level results."""

    if not results:
        return {}

    numeric_fields = [
        "success",
        "total_reward",
        "reward_without_success",
        "steps",
        "shortest_path",
        "path_efficiency",
        "station_visits",
        "station_steps",
        "max_station_streak",
        "invalid_moves",
    ]

    summary = {
        "algorithm": results[0]["algorithm"],
        "reward_mode": results[0]["reward_mode"],
        "evaluation_mode": results[0]["evaluation_mode"],
        "episodes": len(results),
    }

    for field in numeric_fields:
        values = np.asarray(
            [row[field] for row in results],
            dtype=float,
        )

        summary[f"mean_{field}"] = float(values.mean())
        summary[f"std_{field}"] = float(values.std())

    return summary


def save_results(
    results,
    output_dir: str | Path,
    filename: str,
):
    """Save a list of dictionaries as a CSV file."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not results:
        return

    path = output_dir / filename

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)
