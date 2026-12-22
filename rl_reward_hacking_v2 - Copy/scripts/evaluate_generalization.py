
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from src.maze_env import MazeEnv
from src.evaluation import (
    evaluate_model,
    summarize_results,
    save_results,
)


# Two mazes used for training
TRAIN_MAZE_SEEDS = [44, 45]

# Independent PPO training runs per maze and reward mode
TRAIN_SEEDS = [1001, 1002, 1003]

REWARD_MODES = [
    "one_time_station",
    "repeated_station",
]

# These mazes must not have been used for training
EVAL_SEEDS = [
    123, 456, 789, 2026, 3030,
    4040, 5050, 6060, 7070, 8080,
]

MODEL_ROOT = Path("results_v2/ppo_replications")

OUTPUT_DIR = Path("results_v2/unseen_maze_evaluation")


def main():
    env = MazeEnv(
        maze_size=9,
        max_steps=300,
        reward_mode="one_time_station",
        fixed_maze_seed=None,
    )

    all_results = []
    all_summaries = []

    try:
        for train_maze_seed in TRAIN_MAZE_SEEDS:
            for reward_mode in REWARD_MODES:
                for train_seed in TRAIN_SEEDS:

                    model_path = (
                        MODEL_ROOT
                        / f"maze_{train_maze_seed}"
                        / "models"
                        / f"PPO_{reward_mode}_seed{train_seed}.zip"
                    )

                    if not model_path.exists():
                        print(f"MODEL NOT FOUND: {model_path}")
                        continue

                    print("\n" + "=" * 75)
                    print(
                        f"TRAIN MAZE: {train_maze_seed} | "
                        f"REWARD: {reward_mode} | "
                        f"TRAIN SEED: {train_seed}"
                    )
                    print("=" * 75)

                    model = PPO.load(model_path)

                    results = evaluate_model(
                        model=model,
                        env=env,
                        maze_seeds=EVAL_SEEDS,
                        algorithm="PPO",
                        reward_mode=reward_mode,
                    )

                    # Keep training information in every episode row.
                    for result in results:
                        result["train_maze_seed"] = train_maze_seed
                        result["train_seed"] = train_seed

                    all_results.extend(results)

                    summary = summarize_results(results)
                    summary["train_maze_seed"] = train_maze_seed
                    summary["train_seed"] = train_seed

                    all_summaries.append(summary)

                    print(
                        f"Success rate: "
                        f"{np.mean([r['success'] for r in results]) * 100:.1f}%"
                    )

                    print(
                        f"Mean reward: "
                        f"{np.mean([r['total_reward'] for r in results]):.2f}"
                    )

                    print(
                        f"Mean path efficiency: "
                        f"{np.mean([r['path_efficiency'] for r in results]):.3f}"
                    )

                    print(
                        f"Mean station steps: "
                        f"{np.mean([r['station_steps'] for r in results]):.2f}"
                    )

                    print(
                        f"Mean invalid moves: "
                        f"{np.mean([r['invalid_moves'] for r in results]):.2f}"
                    )

                    del model

    finally:
        env.close()

    save_results(
        all_results,
        OUTPUT_DIR,
        "unseen_maze_episodes.csv",
    )

    save_results(
        all_summaries,
        OUTPUT_DIR,
        "unseen_maze_summaries.csv",
    )

    print("\n" + "=" * 75)
    print("GENERALIZATION EVALUATION COMPLETE")
    print("=" * 75)
    print(f"Episodes saved: {OUTPUT_DIR / 'unseen_maze_episodes.csv'}")
    print(f"Summaries saved: {OUTPUT_DIR / 'unseen_maze_summaries.csv'}")
    print(f"Total episodes: {len(all_results)}")


if __name__ == "__main__":
    main()
