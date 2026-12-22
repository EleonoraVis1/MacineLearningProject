
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from stable_baselines3 import PPO, DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from src.maze_env import MazeEnv
from src.cnn_policy import MazeCNN


EXPLORATION_CONFIGS = {
    "original": {
        "ppo_ent_coef": 0.0,
        "dqn_exploration_fraction": 0.3,
    },
    "increased": {
        "ppo_ent_coef": 0.01,
        "dqn_exploration_fraction": 0.5,
    },
}

REWARD_MODES = [
    "one_time_station",
    "repeated_station",
]


def make_env(maze_size, max_steps, reward_mode, train_maze_seed):
    def _init():
        env = MazeEnv(
            maze_size=maze_size,
            max_steps=max_steps,
            reward_mode=reward_mode,
            fixed_maze_seed=train_maze_seed,
        )

        env.reset(seed=train_maze_seed)
        return Monitor(env)

    return _init


def train_model(
    algorithm,
    reward_mode,
    exploration_setting,
    train_maze_seed,
    train_seed,
    args,
):
    config = EXPLORATION_CONFIGS[exploration_setting]

    model_path = (
        Path(args.output_dir)
        / "models"
        / exploration_setting
        / algorithm
        / (
            f"{algorithm}_{reward_mode}"
            f"_maze{train_maze_seed}"
            f"_train{train_seed}"
        )
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)

    if model_path.with_suffix(".zip").exists() and not args.overwrite:
        
        raise FileExistsError(
            f"Model already exists: {model_path}. "
            "Use --overwrite to replace it."
        )

    env = DummyVecEnv([
        make_env(
            args.maze_size,
            args.max_steps,
            reward_mode,
            train_maze_seed,
        )
    ])

    policy_kwargs = {
        "features_extractor_class": MazeCNN,
        "features_extractor_kwargs": {
            "features_dim": 128,
        },
        "normalize_images": False,
    }

    if algorithm == "PPO":
        model = PPO(
            "CnnPolicy",
            env,
            policy_kwargs=policy_kwargs,
            learning_rate=args.learning_rate,
            n_steps=1024,
            batch_size=64,
            gamma=0.99,
            ent_coef=config["ppo_ent_coef"],
            verbose=1,
            seed=train_seed,
            device="auto",
        )

    elif algorithm == "DQN":
        model = DQN(
            "CnnPolicy",
            env,
            policy_kwargs=policy_kwargs,
            learning_rate=args.learning_rate,
            buffer_size=100_000,
            learning_starts=2_000,
            batch_size=64,
            gamma=0.99,
            train_freq=4,
            gradient_steps=1,
            exploration_fraction=config[
                "dqn_exploration_fraction"
            ],
            exploration_initial_eps=1.0,
            exploration_final_eps=0.05,
            verbose=1,
            seed=train_seed,
            device="auto",
        )

    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    print(f"\nTraining for {args.timesteps:,} timesteps...")
    model.learn(total_timesteps=args.timesteps)

    

    model.save(str(model_path))
    env.close()

    print(f"Saved model: {model_path}.zip")

    return model_path.with_suffix(".zip")


def append_manifest(rows, output_dir):
    manifest_path = output_dir / "experiment_manifest.csv"

    fieldnames = [
        "algorithm",
        "reward_mode",
        "exploration_setting",
        "train_maze_seed",
        "train_seed",
        "timesteps",
        "learning_rate",
        "ppo_ent_coef",
        "dqn_exploration_fraction",
        "model_path",
    ]

    write_header = not manifest_path.exists()

    with manifest_path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        if write_header:
            writer.writeheader()

        writer.writerows(rows)


def run_experiment(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []

    for exploration_setting in args.exploration_settings:
        config = EXPLORATION_CONFIGS[exploration_setting]

        for algorithm in args.algorithms:
            for reward_mode in args.reward_modes:
                for train_maze_seed in args.train_maze_seeds:
                    for train_seed in args.train_seeds:

                        print("\n" + "=" * 75)
                        print(
                            f"EXPLORATION: {exploration_setting} | "
                            f"ALGORITHM: {algorithm} | "
                            f"REWARD: {reward_mode} | "
                            f"MAZE: {train_maze_seed} | "
                            f"TRAIN SEED: {train_seed}"
                        )
                        print("=" * 75)

                        model_path = train_model(
                            algorithm=algorithm,
                            reward_mode=reward_mode,
                            exploration_setting=exploration_setting,
                            train_maze_seed=train_maze_seed,
                            train_seed=train_seed,
                            args=args,
                        )

                        manifest_rows.append({
                            "algorithm": algorithm,
                            "reward_mode": reward_mode,
                            "exploration_setting": exploration_setting,
                            "train_maze_seed": train_maze_seed,
                            "train_seed": train_seed,
                            "timesteps": args.timesteps,
                            "learning_rate": args.learning_rate,
                            "ppo_ent_coef": config["ppo_ent_coef"],
                            "dqn_exploration_fraction": config[
                                "dqn_exploration_fraction"
                            ],
                            "model_path": str(model_path),
                        })

    append_manifest(manifest_rows, output_dir)

    print("\n" + "=" * 75)
    print("TRAINING COMPLETE")
    print("=" * 75)
    print(f"Models and manifest saved in: {output_dir.resolve()}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train maze reward-hacking experiment models"
    )

    parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=["PPO", "DQN"],
        default=["PPO", "DQN"],
    )

    parser.add_argument(
        "--exploration-settings",
        nargs="+",
        choices=["original", "increased"],
        default=["original", "increased"],
    )

    parser.add_argument(
        "--reward-modes",
        nargs="+",
        choices=REWARD_MODES,
        default=REWARD_MODES,
    )

    parser.add_argument(
        "--train-maze-seeds",
        nargs="+",
        type=int,
        default=[44, 45],
    )

    parser.add_argument(
        "--train-seeds",
        nargs="+",
        type=int,
        default=[1001, 1002, 1003],
    )

    parser.add_argument(
        "--maze-size",
        type=int,
        default=9,
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=300,
    )

    parser.add_argument(
        "--timesteps",
        type=int,
        default=100_000,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="results_v3",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow existing model files to be overwritten.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
