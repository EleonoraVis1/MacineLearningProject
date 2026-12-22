
from pathlib import Path

from stable_baselines3 import PPO

from src.maze_env import MazeEnv
from src.evaluation import evaluate_model


MODEL_ROOT = Path("results_v2/ppo_replications")

TRAIN_MAZE_SEEDS = [44, 45]
TRAIN_SEEDS = [1001, 1002, 1003]

REWARD_MODES = [
    "one_time_station",
    "repeated_station",
]

UNSEEN_SEED = 123


def main():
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
                    print(f"Missing model: {model_path}")
                    continue

                model = PPO.load(model_path)

                # Match the reward mode of the trained model.
                env = MazeEnv(
                    maze_size=9,
                    max_steps=300,
                    reward_mode=reward_mode,
                    fixed_maze_seed=None,
                )

                try:
                    for label, maze_seed in [
                        ("TRAINING MAZE", train_maze_seed),
                        ("UNSEEN MAZE", UNSEEN_SEED),
                    ]:
                        results = evaluate_model(
                            model=model,
                            env=env,
                            maze_seeds=[maze_seed],
                            algorithm="PPO",
                            reward_mode=reward_mode,
                        )

                        result = results[0]

                        print(
                            f"{label:13} | "
                            f"Train maze: {train_maze_seed} | "
                            f"Mode: {reward_mode:17} | "
                            f"Train run: {train_seed} | "
                            f"Eval maze: {maze_seed} | "
                            f"Success: {result['success']} | "
                            f"Steps: {result['steps']} | "
                            f"Invalid: {result['invalid_moves']} | "
                            f"Station: {result['station_steps']}"
                        )

                finally:
                    env.close()

                del model


if __name__ == "__main__":
    main()
