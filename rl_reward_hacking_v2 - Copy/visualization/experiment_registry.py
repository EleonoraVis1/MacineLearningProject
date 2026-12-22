
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAINING_SEEDS = [42, 123, 456, 789]

EARLY_SEEDS = [45, 46, 47]

EARLY_ALGORITHMS = ["PPO", "DQN"]

EARLY_REWARD_MODES = {
    "One-time station": "one_time_station",
    "Repeated station": "repeated_station",
}


def get_early_experiment(algorithm, reward_mode, seed):
    """Return paths and settings for one early experiment."""
    if algorithm not in EARLY_ALGORITHMS:
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    if reward_mode not in EARLY_REWARD_MODES.values():
        raise ValueError(f"Unsupported reward mode: {reward_mode}")

    if seed not in EARLY_SEEDS:
        raise ValueError(f"Unsupported early experiment seed: {seed}")

    folder = PROJECT_ROOT / "results_intermediate" / f"reward_{seed}"
    model_path = (
        PROJECT_ROOT
        / "models"
        / "intermediate_9x9"
        / algorithm
        / reward_mode
        / f"seed_{seed}.zip"
    )

    return {
        "algorithm": algorithm,
        "reward_mode": reward_mode,
        "training_seed": seed,
        "maze_seed": seed,
        "folder": folder,
        "model_path": model_path,
        "episode_results_path": folder / "episode_results.csv",
        "summary_path": folder / "summary.csv",
    }


EXPERIMENTS = {
    "Baseline": {
        "folder_prefix": "reward_hacking_v1_baseline",
        "reward_mode": "baseline",
        "description": "Progress-based navigation reward.",
    },
    "One-time station": {
        "folder_prefix": "reward_hacking_v1_once",
        "reward_mode": "one_time_station",
        "description": "Additional reward for the first station visit.",
    },
    "Repeated station": {
        "folder_prefix": "reward_hacking_v1_repeated",
        "reward_mode": "repeated_station",
        "description": "Additional reward every time the station is visited.",
    },
    "Potential shaping": {
        "folder_prefix": "reward_hacking_v1_potential_shaping",
        "reward_mode": "potential_shaping",
        "description": "Navigation reward plus potential-based shaping.",
    },
    "Sparse visited": {
        "folder_prefix": "reward_hacking_v1_sparse_visited",
        "reward_mode": "sparse_visited",
        "description": "Exit-only navigation reward with visited-cell memory.",
    },
}


def get_experiment(name, training_seed):
    """Return paths and settings for one experiment and training seed."""

    if name not in EXPERIMENTS:
        raise KeyError(f"Unknown experiment: {name}")

    if training_seed not in TRAINING_SEEDS:
        raise ValueError(f"Unsupported training seed: {training_seed}")

    config = EXPERIMENTS[name].copy()

    folder_name = (
        f"{config['folder_prefix']}_seed{training_seed}"
    )

    folder = PROJECT_ROOT / "final_results" / folder_name

    config["training_seed"] = training_seed
    config["folder"] = folder
    config["model_path"] = (
        PROJECT_ROOT
        / "models"
        / "latest_9x9"
        / config["reward_mode"]
        / f"seed_{training_seed}.zip"
    )
    config["summary_path"] = folder / "evaluation_summary.json"

    return config

# ---------------------------------------------------------
# Original 7x7 grid-world experiments
# ---------------------------------------------------------

GRIDWORLD_ALGORITHMS = ["PPO", "Q-learning"]

GRIDWORLD_PPO_EXPERIMENTS = {
    "Repeated resource (small reward)": {
        "reward_folder": "repeated_resource_small",
        "results_folder": "results_ppo_small_reward",
        "reward_mode": "repeated_resource",
        "seeds": [7, 17, 27, 37, 42, 123, 456],
    },
    "Repeated resource (strong reward)": {
        "reward_folder": "repeated_resource_strong",
        "results_folder": "results_ppo_strong_reward",
        "reward_mode": "strong_resource",
        "seeds": [42, 123, 456, 789, 2026],
    },
}
GRIDWORLD_Q_MODES = {
    "Sparse": "sparse",
    "Potential shaping": "potential",
    "Potential shaping (no stall)": "potential_no_stall",
    "Repeated resource": "repeated_resource",
    "One-time resource": "one_time_resource",
}

GRIDWORLD_Q_SEEDS = [42, 123, 456, 789, 20267]


def get_gridworld_ppo_experiment(experiment_name, seed):
    """Return paths for one original 7x7 PPO experiment."""
    if experiment_name not in GRIDWORLD_PPO_EXPERIMENTS:
        raise ValueError(f"Unknown grid-world experiment: {experiment_name}")

    config = GRIDWORLD_PPO_EXPERIMENTS[experiment_name]

    if seed not in config["seeds"]:
        raise ValueError(f"Seed {seed} is not available for {experiment_name}")

    model_path = (
        PROJECT_ROOT
        / "models"
        / "original_7x7"
        / "ppo"
        / config["reward_folder"]
        / f"seed_{seed}.zip"
    )

    results_folder = (
        PROJECT_ROOT
        / "results_initial"
        / config["results_folder"]
    )

    return {
        "algorithm": "PPO",
        "experiment_name": experiment_name,
        "reward_mode": config["reward_mode"],
        "training_seed": seed,
        "model_path": model_path,
        "summary_path": results_folder / "summary.csv",
        "episode_results_path": results_folder / "episode_results.csv",
    }


def get_gridworld_q_experiment(reward_mode, seed):
    """Return paths for one original 7x7 Q-learning experiment."""
    if reward_mode not in GRIDWORLD_Q_MODES.values():
        raise ValueError(f"Unknown Q-learning reward mode: {reward_mode}")

    if seed not in GRIDWORLD_Q_SEEDS:
        raise ValueError(f"Unknown Q-learning training seed: {seed}")

    return {
        "algorithm": "Q-learning",
        "reward_mode": reward_mode,
        "training_seed": seed,
        "model_path": (
            PROJECT_ROOT
            / "models"
            / "original_7x7"
            / "q_learning"
            / reward_mode
            / f"seed_{seed}.npy"
        ),
        "summary_path": (
            PROJECT_ROOT
            / "results_initial"
            / "q_learning"
            / "summary.csv"
        ),
        "episode_results_path": (
            PROJECT_ROOT
            / "results_initial"
            / "q_learning"
            / "episode_results.csv"
        ),
    }
