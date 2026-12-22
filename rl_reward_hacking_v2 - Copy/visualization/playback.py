
import numpy as np

from sb3_contrib import MaskablePPO

from src.reward_hacking_env import RewardHackingMazeEnv


def load_model(model_path):
    """Load a trained MaskablePPO checkpoint."""
    return MaskablePPO.load(
        str(model_path),
        device="auto",
    )


def run_episode(
    model,
    reward_mode,
    seed=10042,
    maze_size=9,
    max_steps=300,
):
    """Run one deterministic episode using a trained agent."""

    env = RewardHackingMazeEnv(
        maze_size=maze_size,
        max_steps=max_steps,
        reward_mode=reward_mode,
        station_reward=1.0,
        potential_scale=0.1,
        potential_gamma=0.99,
    )

    observation, initial_info = env.reset(seed=seed)

    trajectory = [{
        "step": 0,
        "position": env.agent_position,
        "visited": set(env.visited_positions),
        "reward": 0.0,
        "total_reward": 0.0,
        "info": initial_info.copy(),
    }]

    total_reward = 0.0
    terminated = False
    truncated = False

    try:
        while not (terminated or truncated):
            action_masks = env.action_masks()

            action, _ = model.predict(
                observation,
                deterministic=True,
                action_masks=action_masks,
            )

            action = int(np.asarray(action).item())

            (
                observation,
                reward,
                terminated,
                truncated,
                info,
            ) = env.step(action)

            total_reward += float(reward)

            trajectory.append({
                "step": env.steps,
                "position": env.agent_position,
                "visited": set(env.visited_positions),
                "reward": float(reward),
                "total_reward": total_reward,
                "info": info.copy(),
            })

        final_info = trajectory[-1]["info"]

        return {
            "trajectory": trajectory,
            "total_reward": total_reward,
            "success": bool(final_info["success"]),
            "steps": int(final_info["steps"]),
            "shortest_path": int(final_info["shortest_path"]),
            "station_position": env.station_position,
            "walls": set(env.walls),
            "start_position": env.start_position,
            "exit_position": env.exit_position,
            "station_visits": int(final_info["station_visits"]),
            "station_reward": float(final_info["station_reward"]),
            "navigation_reward": float(final_info["navigation_reward"]),
            "shaping_reward": float(final_info["shaping_reward"]),
            "maze_size": maze_size,
            "seed": seed,
        }

    finally:
        env.close()
