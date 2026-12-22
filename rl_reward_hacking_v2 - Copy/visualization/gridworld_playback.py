from collections import deque
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from src.environment_original import RewardHackingEnv


def load_gridworld_ppo(model_path):
    """Load an original 7x7 PPO model."""
    return PPO.load(str(model_path), device="auto")


def load_q_table(q_table_path):
    """Load an original 7x7 Q-learning table."""
    q_table = np.load(q_table_path)

    expected_shape = (7, 7, 2, 101, 5)
    if q_table.shape != expected_shape:
        raise ValueError(
            f"Unexpected Q-table shape {q_table.shape}; "
            f"expected {expected_shape}."
        )

    return q_table


def _get_position(env):
    """Return the agent's current (x, y) position."""
    return tuple(env.agent_position)


def _shortest_path_length(start, goal, obstacles):
    """Calculate the shortest path through the fixed 7x7 grid."""
    start = tuple(start)
    goal = tuple(goal)
    obstacles = {tuple(position) for position in obstacles}

    queue = deque([(start, 0)])
    visited = {start}

    moves = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
    ]

    while queue:
        (x, y), distance = queue.popleft()

        if (x, y) == goal:
            return distance

        for dx, dy in moves:
            next_position = (x + dx, y + dy)

            if not (0 <= next_position[0] < 7):
                continue
            if not (0 <= next_position[1] < 7):
                continue
            if next_position in obstacles or next_position in visited:
                continue

            visited.add(next_position)
            queue.append((next_position, distance + 1))

    return None


def run_gridworld_episode(
    model,
    reward_mode,
    algorithm="PPO",
    seed=10000,
    max_steps=100,
):
    """
    Replay one episode in the original fixed 7x7 environment.

    For PPO, `model` must be a loaded Stable-Baselines3 PPO model.
    For Q-learning, `model` must be a loaded NumPy Q-table.
    """
    algorithm = algorithm.upper()

    if algorithm not in {"PPO", "Q-LEARNING"}:
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    env = RewardHackingEnv(
        reward_mode=reward_mode,
    )

    observation, initial_info = env.reset(seed=seed)

    start_position = _get_position(env)
    goal_position = tuple(env.goal_position)
    resource_position = tuple(env.resource_position)

    obstacles = getattr(
        env,
        "obstacles",
        {
            (1, 1), (1, 2), (2, 1),
            (4, 4), (4, 5), (5, 4),
        },
    )

    shortest_path = _shortest_path_length(
        start_position,
        goal_position,
        obstacles,
    )

    trajectory = [{
        "step": 0,
        "position": start_position,
        "resource_collected": bool(env.resource_collected),
        "at_resource": start_position == resource_position,
        "action": None,
        "invalid_move": False,
        "reward": 0.0,
        "total_reward": 0.0,
        "info": initial_info.copy(),
    }]

    total_reward = 0.0
    resource_steps = 0
    consecutive_resource_steps = 0
    max_consecutive_resource_steps = 0
    invalid_moves = 0

    terminated = False
    truncated = False
    info = initial_info

    while not terminated and not truncated:
        previous_position = _get_position(env)

        if algorithm == "PPO":
            action, _ = model.predict(
                observation,
                deterministic=True,
            )
            action = int(np.asarray(action).item())

        else:
            # Q-learning state:
            # (x, y, resource_collected, steps)
            x, y = previous_position
            collected = int(env.resource_collected)
            steps = min(env.steps, max_steps)

            action_values = model[
                x, y, collected, steps, :
            ]
            action = int(np.argmax(action_values))

        observation, reward, terminated, truncated, info = env.step(action)

        current_position = _get_position(env)
        at_resource = current_position == resource_position

        total_reward += float(reward)

        if current_position == previous_position and not terminated:
            invalid_moves += 1

        if at_resource:
            resource_steps += 1
            consecutive_resource_steps += 1
            max_consecutive_resource_steps = max(
                max_consecutive_resource_steps,
                consecutive_resource_steps,
            )
        else:
            consecutive_resource_steps = 0

        trajectory.append({
            "step": len(trajectory),
            "position": current_position,
            "resource_collected": bool(env.resource_collected),
            "at_resource": at_resource,
            "action": action,
            "invalid_move": current_position == previous_position,
            "reward": float(reward),
            "total_reward": total_reward,
            "info": info.copy(),
        })

    success = bool(info.get("success", terminated))

    result = {
        "trajectory": trajectory,
        "total_reward": total_reward,
        "success": success,
        "steps": len(trajectory) - 1,
        "shortest_path": shortest_path,
        "start_position": start_position,
        "goal_position": goal_position,
        "resource_position": resource_position,
        "obstacles": [tuple(position) for position in obstacles],
        "resource_collected": bool(env.resource_collected),
        "resource_steps": resource_steps,
        "max_consecutive_resource_steps": max_consecutive_resource_steps,
        "invalid_moves": invalid_moves,
        "maze_size": 7,
        "seed": seed,
        "reward_mode": reward_mode,
        "algorithm": algorithm,
    }

    env.close()
    return result