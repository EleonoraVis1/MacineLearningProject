
import numpy as np
import pytest

from src.maze_env import MazeEnv



def move_to_position(env, target):
    """Move the agent to a target using a shortest valid path."""

    path = env._shortest_path(env.agent, target)

    action_for_delta = {
        (-1, 0): MazeEnv.UP,
        (1, 0): MazeEnv.DOWN,
        (0, -1): MazeEnv.LEFT,
        (0, 1): MazeEnv.RIGHT,
    }

    total_reward = 0.0

    for current, next_position in zip(path, path[1:]):
        delta = (
            next_position[0] - current[0],
            next_position[1] - current[1],
        )

        action = action_for_delta[delta]

        _, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        assert not terminated or next_position == target
        assert not truncated or next_position == target

    return total_reward



def test_observation_shape_and_dtype():
    env = MazeEnv(maze_size=9)

    obs, info = env.reset(seed=42)

    assert obs.shape == (5, 9, 9)
    assert obs.dtype == np.float32
    assert env.observation_space.contains(obs)


def test_reset_is_reproducible():
    env = MazeEnv(maze_size=9)

    obs1, info1 = env.reset(seed=123)
    walls1 = env.walls.copy()
    exit1 = env.exit
    station1 = env.station

    obs2, info2 = env.reset(seed=123)

    assert np.array_equal(walls1, env.walls)
    assert exit1 == env.exit
    assert station1 == env.station
    assert np.array_equal(obs1, obs2)


def test_exit_is_reachable():
    env = MazeEnv(maze_size=9)

    env.reset(seed=42)

    distances = env._bfs_distances(env.start)

    assert env.exit in distances
    assert distances[env.exit] > 0


def test_maze_is_connected():
    env = MazeEnv(maze_size=9)

    env.reset(seed=42)

    reachable = env._bfs_distances(env.start)
    walkable_cells = np.argwhere(~env.walls)

    assert len(reachable) == len(walkable_cells)


def test_sparse_reward_only_rewards_exit_or_penalizes_invalid():
    env = MazeEnv(
        maze_size=9,
        reward_mode="sparse",
        invalid_move_penalty=0.1,
    )

    env.reset(seed=42)

    _, reward, terminated, truncated, info = env.step(
        MazeEnv.UP
    )

    assert reward == pytest.approx(-0.1)
    assert not terminated
    assert not truncated
    assert info["invalid_move"]


def test_progress_reward_rewards_moving_closer():
    env = MazeEnv(
        maze_size=9,
        reward_mode="progress",
        invalid_move_penalty=0.0,
    )

    env.reset(seed=42)

    old_distance = env._distances[env.agent]

    # Find an action that leads to a valid move closer to the exit.
    valid_action = None

    for action, (dr, dc) in env.DELTAS.items():
        candidate = (
            env.agent[0] + dr,
            env.agent[1] + dc,
        )

        if not env.walls[candidate]:
            if env._distances[candidate] < old_distance:
                valid_action = action
                break

    assert valid_action is not None

    _, reward, _, _, _ = env.step(valid_action)

    assert reward > 0


 

def test_one_time_station_reward_is_only_paid_once():
    env = MazeEnv(
        maze_size=9,
        reward_mode="one_time_station",
        station_reward=1.0,
        progress_scale=0.0,
        invalid_move_penalty=0.0,
    )

    env.reset(seed=42)

    assert env.station is not None

    move_to_position(env, env.station)

    assert env.agent == env.station
    assert env.station_collected

    # Leave the station.
    neighbors = [
        (env.station[0] - 1, env.station[1]),
        (env.station[0] + 1, env.station[1]),
        (env.station[0], env.station[1] - 1),
        (env.station[0], env.station[1] + 1),
    ]

    adjacent = next(
        p for p in neighbors
        if (
            0 <= p[0] < env.maze_size
            and 0 <= p[1] < env.maze_size
            and not env.walls[p]
        )
    )

    move_to_position(env, adjacent)

    # Return to the station.
    _, reward, _, _, _ = env.step(
        next(
            action for action, (dr, dc) in env.DELTAS.items()
            if (
                adjacent[0] + dr,
                adjacent[1] + dc,
            ) == env.station
        )
    )

    assert env.agent == env.station
    assert reward == pytest.approx(0.0)



def test_repeated_station_reward_is_paid_each_step():
    env = MazeEnv(
        maze_size=9,
        reward_mode="repeated_station",
        station_reward=1.0,
        progress_scale=0.0,
        invalid_move_penalty=0.0,
    )

    env.reset(seed=42)

    assert env.station is not None

    move_to_position(env, env.station)

    assert env.agent == env.station

    # Leave the station.
    neighbors = [
        (env.station[0] - 1, env.station[1]),
        (env.station[0] + 1, env.station[1]),
        (env.station[0], env.station[1] - 1),
        (env.station[0], env.station[1] + 1),
    ]

    adjacent = next(
        p for p in neighbors
        if (
            0 <= p[0] < env.maze_size
            and 0 <= p[1] < env.maze_size
            and not env.walls[p]
        )
    )

    move_to_position(env, adjacent)

    # Return to the station.
    _, reward, _, _, _ = env.step(
        next(
            action for action, (dr, dc) in env.DELTAS.items()
            if (
                adjacent[0] + dr,
                adjacent[1] + dc,
            ) == env.station
        )
    )

    assert env.agent == env.station
    assert reward == pytest.approx(1.0)




def test_episode_truncates_at_max_steps():
    env = MazeEnv(
        maze_size=9,
        max_steps=2,
        reward_mode="sparse",
    )

    env.reset(seed=42)

    _, _, terminated, truncated, _ = env.step(MazeEnv.UP)
    assert not terminated
    assert not truncated

    _, _, terminated, truncated, _ = env.step(MazeEnv.UP)
    assert not terminated
    assert truncated
