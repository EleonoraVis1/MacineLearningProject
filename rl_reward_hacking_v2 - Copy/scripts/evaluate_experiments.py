
from pathlib import Path

from stable_baselines3 import PPO, DQN

from src.maze_env import MazeEnv
from src.evaluation import (
    evaluate_model,
    summarize_results,
    save_results,
)


OUTPUT_ROOT = Path("results_v3")

EVAL_SEEDS = [
    123, 456, 789, 2026, 3030,
    4040, 5050, 6060, 7070, 8080,
]

TRAIN_MAZE_SEEDS = [44, 45]
TRAIN_SEEDS = [1001, 1002, 1003]

REWARD_MODES = [
    "one_time_station",
    "repeated_station",
]

EXPERIMENTS = {
    1: {
        "exploration": "original",
        "ppo_evaluation": "deterministic",
        "dqn_evaluation": "greedy",
    },
    2: {
        "exploration": "original",
        "ppo_evaluation": "stochastic",
        "dqn_evaluation": None,
    },
    3: {
        "exploration": "increased",
        "ppo_evaluation": "deterministic",
        "dqn_evaluation": "greedy",
    },
    4: {
        "exploration": "increased",
        "ppo_evaluation": "stochastic",
        "dqn_evaluation": None,
    },
}


def get_model_path(
    exploration,
    algorithm,
    reward_mode,
    train_maze_seed,
    train_seed,
):
    return (
        OUTPUT_ROOT
        / "models"
        / exploration
        / algorithm
        / (
            f"{algorithm}_{reward_mode}"
            f"_maze{train_maze_seed}"
            f"_train{train_seed}.zip"
        )
    )


def evaluate_one_model(
    experiment_number,
    exploration,
    algorithm,
    reward_mode,
    evaluation_mode,
    train_maze_seed,
    train_seed,
):
    model_path = get_model_path(
        exploration,
        algorithm,
        reward_mode,
        train_maze_seed,
        train_seed,
    )

    if not model_path.exists():
        print(f"MODEL NOT FOUND: {model_path}")
        return [], None

    model_class = PPO if algorithm == "PPO" else DQN
    model = model_class.load(model_path)

    # Evaluation environment must use the same reward condition
    # as the model's training condition.
    env = MazeEnv(
        maze_size=9,
        max_steps=300,
        reward_mode=reward_mode,
        fixed_maze_seed=None,
    )

    episodes_per_maze = (
        30 if evaluation_mode == "stochastic" else 1
    )

    try:
        results = evaluate_model(
            model=model,
            env=env,
            maze_seeds=EVAL_SEEDS,
            algorithm=algorithm,
            reward_mode=reward_mode,
            evaluation_mode=evaluation_mode,
            episodes_per_maze=episodes_per_maze,
        )

    finally:
        env.close()

    for result in results:
        result["experiment"] = experiment_number
        result["exploration_setting"] = exploration
        result["train_maze_seed"] = train_maze_seed
        result["train_seed"] = train_seed

    summary = summarize_results(results)

    summary["experiment"] = experiment_number
    summary["exploration_setting"] = exploration
    summary["train_maze_seed"] = train_maze_seed
    summary["train_seed"] = train_seed

    print(
        f"Experiment {experiment_number} | "
        f"{algorithm} | {reward_mode} | "
        f"maze {train_maze_seed} | "
        f"train {train_seed} | "
        f"{evaluation_mode}"
    )
    print(
        f"  Episodes: {summary['episodes']} | "
        f"Success: {summary['mean_success'] * 100:.1f}% | "
        f"Reward: {summary['mean_total_reward']:.2f} | "
        f"Station steps: {summary['mean_station_steps']:.2f} | "
        f"Invalid moves: {summary['mean_invalid_moves']:.2f}"
    )

    del model

    return results, summary


def main():
    for experiment_number, config in EXPERIMENTS.items():

        exploration = config["exploration"]

        print("\n" + "=" * 80)
        print(
            f"STARTING EXPERIMENT {experiment_number} | "
            f"EXPLORATION: {exploration}"
        )
        print("=" * 80)

        all_results = []
        all_summaries = []

        for algorithm in ["PPO", "DQN"]:

            if algorithm == "PPO":
                evaluation_mode = config["ppo_evaluation"]
            else:
                evaluation_mode = config["dqn_evaluation"]

            # DQN is only included in the greedy baseline experiments.
            if evaluation_mode is None:
                continue

            for reward_mode in REWARD_MODES:
                for train_maze_seed in TRAIN_MAZE_SEEDS:
                    for train_seed in TRAIN_SEEDS:

                        results, summary = evaluate_one_model(
                            experiment_number=experiment_number,
                            exploration=exploration,
                            algorithm=algorithm,
                            reward_mode=reward_mode,
                            evaluation_mode=evaluation_mode,
                            train_maze_seed=train_maze_seed,
                            train_seed=train_seed,
                        )

                        all_results.extend(results)

                        if summary is not None:
                            all_summaries.append(summary)

        experiment_dir = (
            OUTPUT_ROOT / f"experiment_{experiment_number}"
        )

        save_results(
            all_results,
            experiment_dir,
            "episodes.csv",
        )

        save_results(
            all_summaries,
            experiment_dir,
            "summaries.csv",
        )

        print(f"\nSaved results to: {experiment_dir.resolve()}")

    print("\nALL EVALUATIONS COMPLETE.")


if __name__ == "__main__":
    main()
