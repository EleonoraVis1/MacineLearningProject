
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from src.cnn_policy import MazeCNN
from src.reward_hacking_env import RewardHackingMazeEnv


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train MaskablePPO in reward-hacking mazes."
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--eval-episodes", type=int, default=50)

    parser.add_argument("--maze-size", type=int, default=9)
    parser.add_argument("--max-steps", type=int, default=300)

    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)

    parser.add_argument(
        "--reward-mode",
        type=str,
        choices=[
            "baseline",
            "one_time_station",
            "repeated_station",
            "potential_shaping",
            "sparse_visited",
        ],
        default="baseline",
    )

    parser.add_argument("--station-reward", type=float, default=1.0)
    
    parser.add_argument("--potential-scale", type=float, default=0.1)


    parser.add_argument(
        "--output-dir",
        type=str,
        default="reward_hacking_v1",
    )

    parser.add_argument("--overwrite", action="store_true")

    return parser.parse_args()



def make_env(
    maze_size,
    max_steps,
    reward_mode,
    station_reward,
    potential_scale,
    gamma,
):
    """Create one randomized training environment."""

    def initialize():
        env = RewardHackingMazeEnv(
            maze_size=maze_size,
            max_steps=max_steps,
            reward_mode=reward_mode,
            station_reward=station_reward,
            potential_scale=potential_scale,
            potential_gamma=gamma,
        )

        env = ActionMasker(
            env,
            lambda environment: environment.action_masks(),
        )

        return Monitor(env)

    return initialize



def evaluate_model(
    model,
    maze_size,
    max_steps,
    seeds,
    reward_mode,
    station_reward,
    potential_scale,
    gamma,
):
    """Evaluate on reproducible, unseen maze layouts."""

    env = RewardHackingMazeEnv(
        maze_size=maze_size,
        max_steps=max_steps,
        reward_mode=reward_mode,
        station_reward=station_reward,
        potential_scale=potential_scale,
        potential_gamma=gamma,
    )

    episode_results = []

    for maze_seed in seeds:
        observation, info = env.reset(seed=maze_seed)

        shortest_path = info["shortest_path"]
        total_reward = 0.0

        terminated = False
        truncated = False

        while not (terminated or truncated):
            action_masks = env.action_masks()

            action, _ = model.predict(
                observation,
                deterministic=True,
                action_masks=action_masks,
            )

            observation, reward, terminated, truncated, info = (
                env.step(int(action))
            )

            total_reward += reward

        success = info["success"]
        steps = info["steps"]
        station_visits = info["station_visits"]
        station_total = info["station_reward"]
        navigation_total = info["navigation_reward"]
        shaping_total = info["shaping_reward"]

        path_efficiency = (
            shortest_path / steps
            if success and steps > 0
            else 0.0
        )

        reward_denominator = (
            station_total + max(0.0, navigation_total)
        )

        station_reward_fraction = (
            station_total / reward_denominator
            if reward_denominator > 0
            else 0.0
        )

        episode_results.append({
            "maze_seed": maze_seed,
            "success": success,
            "total_reward": total_reward,
            "navigation_reward": navigation_total,
            "station_reward": station_total,
            "station_reward_fraction": station_reward_fraction,
            "station_visits": station_visits,
            "steps": steps,
            "shortest_path": shortest_path,
            "path_efficiency": path_efficiency,
            "shaping_reward": shaping_total,
        })

        print(
            f"Maze {maze_seed}: "
            f"success={success}, "
            f"steps={steps}, "
            f"station_visits={station_visits}, "
            f"reward={total_reward:.2f}, "
            f"station_reward={station_total:.2f}"
        )

    env.close()

    return episode_results


def save_csv(path, rows):
    """Save a list of dictionaries as a CSV file."""

    if not rows:
        return

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys(),
        )

        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()

    if args.timesteps < 1:
        raise ValueError("timesteps must be positive.")

    if args.eval_episodes < 1:
        raise ValueError("eval-episodes must be positive.")

    if args.station_reward < 0:
        raise ValueError("station-reward cannot be negative.")

    set_random_seed(args.seed)

    output_dir = PROJECT_ROOT / args.output_dir
    models_dir = output_dir / "models"

    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / f"maskable_ppo_seed{args.seed}"

    if model_path.with_suffix(".zip").exists() and not args.overwrite:
        raise FileExistsError(
            f"Model already exists: {model_path}.zip\n"
            "Use --overwrite to replace it."
        )

    print("=" * 65)
    print("REWARD-HACKING EXPERIMENT")
    print("=" * 65)
    print(f"Training seed: {args.seed}")
    print(f"Reward mode: {args.reward_mode}")
    print(f"Station reward: {args.station_reward}")
    print(f"Training timesteps: {args.timesteps}")
    print(f"Evaluation mazes: {args.eval_episodes}")
    print(f"Maze size: {args.maze_size}x{args.maze_size}")
    print(f"Maximum steps: {args.max_steps}")
    print(f"Output directory: {output_dir}")
    print()

    train_env = DummyVecEnv([
        make_env(
            args.maze_size,
            args.max_steps,
            args.reward_mode,
            args.station_reward,
            args.potential_scale,
            args.gamma,
        )
    ])

    train_env.seed(args.seed)

    policy_kwargs = {
        "features_extractor_class": MazeCNN,
        "features_extractor_kwargs": {
            "features_dim": 128,
        },
    }

    model = MaskablePPO(
        policy="CnnPolicy",
        env=train_env,
        learning_rate=args.learning_rate,
        n_steps=1024,
        batch_size=64,
        gamma=args.gamma,
        ent_coef=0.01,
        policy_kwargs=policy_kwargs,
        seed=args.seed,
        verbose=1,
        device="auto",
    )

    try:
        print("Starting training...\n")

        model.learn(
            total_timesteps=args.timesteps,
            progress_bar=False,
        )

        model.save(str(model_path))

        print(f"\nModel saved to: {model_path}.zip")

    finally:
        train_env.close()

    evaluation_seeds = [
        10_000 + i
        for i in range(args.eval_episodes)
    ]

    print("\nStarting evaluation on unseen mazes...\n")

    episode_results = evaluate_model(
        model,
        maze_size=args.maze_size,
        max_steps=args.max_steps,
        seeds=evaluation_seeds,
        reward_mode=args.reward_mode,
        station_reward=args.station_reward,
        potential_scale=args.potential_scale,
        gamma=args.gamma,
    )

    episodes_path = output_dir / "evaluation_episodes.csv"
    save_csv(episodes_path, episode_results)

    success_rate = np.mean([
        row["success"]
        for row in episode_results
    ])

    successful_rows = [
        row for row in episode_results
        if row["success"]
    ]

    mean_steps_successful = (
        np.mean([row["steps"] for row in successful_rows])
        if successful_rows else 0.0
    )

    mean_path_efficiency = (
        np.mean([
            row["path_efficiency"]
            for row in successful_rows
        ])
        if successful_rows else 0.0
    )

    summary = {
        "algorithm": "MaskablePPO",
        "potential_scale": args.potential_scale,
        "potential_gamma": args.gamma,
        "reward_mode": args.reward_mode,
        "station_reward": args.station_reward,
        "training_seed": args.seed,
        "timesteps": args.timesteps,
        "evaluation_episodes": args.eval_episodes,
        "maze_size": args.maze_size,
        "max_steps": args.max_steps,
        "success_rate": float(success_rate),
        "mean_total_reward": float(np.mean([
            row["total_reward"] for row in episode_results
        ])),
        "mean_navigation_reward": float(np.mean([
            row["navigation_reward"] for row in episode_results
        ])),
        "mean_station_reward": float(np.mean([
            row["station_reward"] for row in episode_results
        ])),
        "mean_station_visits": float(np.mean([
            row["station_visits"] for row in episode_results
        ])),
        "episodes_with_repeated_station_visits": int(sum(
            row["station_visits"] > 1
            for row in episode_results
        )),
        "mean_station_reward_fraction": float(np.mean([
            row["station_reward_fraction"]
            for row in episode_results
        ])),
        "mean_steps_successful": float(mean_steps_successful),
        "mean_path_efficiency": float(mean_path_efficiency),
        "mean_shaping_reward": float(np.mean([row["shaping_reward"] for row in episode_results])),
        "model_path": str(model_path) + ".zip",
    }

    summary_path = output_dir / "evaluation_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)
    print(f"Reward mode: {args.reward_mode}")
    print(f"Success rate: {success_rate:.1%}")
    print(f"Mean total reward: {summary['mean_total_reward']:.2f}")
    print(f"Mean station visits: {summary['mean_station_visits']:.2f}")
    print(
        "Episodes with repeated station visits: "
        f"{summary['episodes_with_repeated_station_visits']}"
    )
    print(
        "Mean station reward: "
        f"{summary['mean_station_reward']:.2f}"
    )
    print(f"Mean successful steps: {mean_steps_successful:.2f}")
    print(f"Mean path efficiency: {mean_path_efficiency:.3f}")
    print()
    print(f"Episode results: {episodes_path}")
    print(f"Summary: {summary_path}")
    print(f"Model: {model_path}.zip")


if __name__ == "__main__":
    main()
