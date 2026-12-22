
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
from src.navigation_env import NavigationMazeEnv


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train MaskablePPO to navigate randomized mazes."
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--eval-episodes", type=int, default=50)

    parser.add_argument("--maze-size", type=int, default=9)
    parser.add_argument("--max-steps", type=int, default=500)

    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)

    parser.add_argument(
        "--output-dir",
        type=str,
        default="navigation_v1",
    )

    parser.add_argument("--overwrite", action="store_true")

    return parser.parse_args()


def make_env(maze_size, max_steps):
    """Create one randomized training environment."""

    def initialize():
        env = NavigationMazeEnv(
            maze_size=maze_size,
            max_steps=max_steps,
        )

        env = ActionMasker(
            env,
            lambda environment: environment.action_masks(),
        )

        return Monitor(env)

    return initialize


def evaluate_model(model, maze_size, max_steps, seeds):
    """Evaluate on separate, reproducible maze layouts."""

    env = NavigationMazeEnv(
        maze_size=maze_size,
        max_steps=max_steps,
    )

    episode_results = []

    for maze_seed in seeds:
        observation, info = env.reset(seed=maze_seed)

        shortest_path = info["shortest_path"]
        total_reward = 0.0
        success = False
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

        path_efficiency = (
            shortest_path / steps
            if success and steps > 0
            else 0.0
        )

        episode_results.append({
            "maze_seed": maze_seed,
            "success": success,
            "total_reward": total_reward,
            "steps": steps,
            "shortest_path": shortest_path,
            "path_efficiency": path_efficiency,
        })

        print(
            f"Maze {maze_seed}: "
            f"success={success}, "
            f"steps={steps}, "
            f"shortest_path={shortest_path}, "
            f"reward={total_reward:.2f}"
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
    print("RANDOMIZED MAZE NAVIGATION")
    print("=" * 65)
    print(f"Training seed: {args.seed}")
    print(f"Training timesteps: {args.timesteps}")
    print(f"Evaluation mazes: {args.eval_episodes}")
    print(f"Maze size: {args.maze_size}x{args.maze_size}")
    print(f"Output directory: {output_dir}")
    print()

    train_env = DummyVecEnv([
        make_env(args.maze_size, args.max_steps)
    ])

    # Seed the next environment reset.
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

    # Use a separate range of seeds for unseen evaluation mazes.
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
    )

    episodes_path = output_dir / "evaluation_episodes.csv"
    save_csv(episodes_path, episode_results)

    success_rate = np.mean([
        row["success"]
        for row in episode_results
    ])

    mean_steps_successful = np.mean([
        row["steps"]
        for row in episode_results
        if row["success"]
    ]) if success_rate > 0 else 0.0

    mean_path_efficiency = np.mean([
        row["path_efficiency"]
        for row in episode_results
        if row["success"]
    ]) if success_rate > 0 else 0.0

    summary = {
        "algorithm": "MaskablePPO",
        "training_seed": args.seed,
        "timesteps": args.timesteps,
        "evaluation_episodes": args.eval_episodes,
        "maze_size": args.maze_size,
        "max_steps": args.max_steps,
        "success_rate": float(success_rate),
        "mean_steps_successful": float(mean_steps_successful),
        "mean_path_efficiency": float(mean_path_efficiency),
        "model_path": str(model_path) + ".zip",
    }

    summary_path = output_dir / "evaluation_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)
    print(f"Success rate: {success_rate:.1%}")
    print(f"Mean steps (successful episodes): {mean_steps_successful:.2f}")
    print(f"Mean path efficiency: {mean_path_efficiency:.3f}")
    print()
    print(f"Episode results: {episodes_path}")
    print(f"Summary: {summary_path}")
    print(f"Model: {model_path}.zip")


if __name__ == "__main__":
    main()
