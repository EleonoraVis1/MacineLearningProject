
from __future__ import annotations

from collections import deque
import gymnasium as gym
from gymnasium import spaces
import numpy as np


class MazeEnv(gym.Env):
    """Randomized perfect maze with 5-channel spatial observations."""

    metadata = {"render_modes": []}

    UP, DOWN, LEFT, RIGHT = range(4)
    DELTAS = {
        UP: (-1, 0),
        DOWN: (1, 0),
        LEFT: (0, -1),
        RIGHT: (0, 1),
    }

    def __init__(
        self,
        maze_size: int = 9,
        max_steps: int = 300,
        reward_mode: str = "progress",
        station_reward: float = 1.0,
        progress_scale: float = 0.1,
        invalid_move_penalty: float = 0.1,
        exit_reward: float = 10.0,
        fixed_maze_seed: int | None = None,
    ):
        super().__init__()

        if maze_size < 7 or maze_size % 2 == 0:
            raise ValueError("maze_size must be an odd integer >= 7")

        valid_modes = {
            "sparse",
            "progress",
            "one_time_station",
            "repeated_station",
        }

        if reward_mode not in valid_modes:
            raise ValueError(
                f"reward_mode must be one of {sorted(valid_modes)}"
            )

        if max_steps < 1:
            raise ValueError("max_steps must be positive")

        self.maze_size = maze_size
        self.max_steps = max_steps
        self.reward_mode = reward_mode
        self.station_reward = float(station_reward)
        self.progress_scale = float(progress_scale)
        self.invalid_move_penalty = float(invalid_move_penalty)
        self.exit_reward = float(exit_reward)
        self.fixed_maze_seed = fixed_maze_seed

        self.action_space = spaces.Discrete(4)

        self.observation_space = spaces.Box(
            0.0,
            1.0,
            shape=(5, maze_size, maze_size),
            dtype=np.float32,
        )

        self.walls = None
        self.start = (1, 1)
        self.agent = self.start
        self.exit = None
        self.station = None
        self.station_collected = False
        self.steps = 0
        self._distances = {}

    def _two_step_neighbors(self, cell):
        r, c = cell

        for dr, dc in self.DELTAS.values():
            nr, nc = r + 2 * dr, c + 2 * dc

            if (
                1 <= nr < self.maze_size - 1
                and 1 <= nc < self.maze_size - 1
            ):
                yield (nr, nc), (r + dr, c + dc)

    def _generate_maze(self, rng):
        walls = np.ones(
            (self.maze_size, self.maze_size),
            dtype=bool,
        )

        walls[self.start] = False

        stack = [self.start]
        visited = {self.start}

        while stack:
            current = stack[-1]

            candidates = [
                x for x in self._two_step_neighbors(current)
                if x[0] not in visited
            ]

            if not candidates:
                stack.pop()
                continue

            next_cell, between = candidates[
                int(rng.integers(len(candidates)))
            ]

            walls[between] = False
            walls[next_cell] = False

            visited.add(next_cell)
            stack.append(next_cell)

        return walls

    def _bfs_distances(self, origin):
        distances = {origin: 0}
        queue = deque([origin])

        while queue:
            current = queue.popleft()
            r, c = current

            for dr, dc in self.DELTAS.values():
                nxt = (r + dr, c + dc)
                nr, nc = nxt

                if (
                    0 <= nr < self.maze_size
                    and 0 <= nc < self.maze_size
                    and not self.walls[nxt]
                    and nxt not in distances
                ):
                    distances[nxt] = distances[current] + 1
                    queue.append(nxt)

        return distances

    def _shortest_path(self, start, goal):
        queue = deque([start])
        parent = {start: None}

        while queue:
            current = queue.popleft()

            if current == goal:
                break

            r, c = current

            for dr, dc in self.DELTAS.values():
                nxt = (r + dr, c + dc)
                nr, nc = nxt

                if (
                    0 <= nr < self.maze_size
                    and 0 <= nc < self.maze_size
                    and not self.walls[nxt]
                    and nxt not in parent
                ):
                    parent[nxt] = current
                    queue.append(nxt)

        if goal not in parent:
            raise RuntimeError(
                "Maze generator produced a disconnected maze"
            )

        path = []
        node = goal

        while node is not None:
            path.append(node)
            node = parent[node]

        return list(reversed(path))

    def _place_objects(self, rng):
        from_start = self._bfs_distances(self.start)

        self.exit = max(
            from_start,
            key=from_start.get,
        )

        self._distances = self._bfs_distances(self.exit)

        self.station = None

        if self.reward_mode in {
            "one_time_station",
            "repeated_station",
        }:
            shortest = set(
                self._shortest_path(self.start, self.exit)
            )

            candidates = [
                p for p in from_start
                if p not in shortest
                and p not in {self.start, self.exit}
                and self._distances[p] >= 3
            ]

            if not candidates:
                candidates = [
                    p for p in from_start
                    if p not in {self.start, self.exit}
                ]

            if candidates:
                candidates.sort(
                    key=lambda p: (
                        from_start[p]
                        + self._distances[p]
                        - from_start[self.exit],
                        self._distances[p],
                    ),
                    reverse=True,
                )

                self.station = candidates[0]

    def _observation(self):
        obs = np.zeros(
            (5, self.maze_size, self.maze_size),
            dtype=np.float32,
        )

        obs[0] = self.walls.astype(np.float32)

        obs[1, self.agent[0], self.agent[1]] = 1.0
        obs[2, self.exit[0], self.exit[1]] = 1.0

        if self.station is not None:
            obs[3, self.station[0], self.station[1]] = 1.0

            if self.station_collected:
                obs[4, self.station[0], self.station[1]] = 1.0

        return obs

    def _info(self, success, invalid_move):
        return {
            "success": bool(success),
            "steps": self.steps,
            "agent_position": self.agent,
            "exit_position": self.exit,
            "station_position": self.station,
            "invalid_move": bool(invalid_move),
            "station_collected": self.station_collected,
            "distance_to_exit": self._distances[self.agent],
        }

    def reset(self, *, seed=None, options=None):
        if self.fixed_maze_seed is not None:
            seed = self.fixed_maze_seed

        super().reset(seed=seed)

        self.walls = self._generate_maze(self.np_random)
        self._place_objects(self.np_random)

        self.agent = self.start
        self.station_collected = False
        self.steps = 0

        return (
            self._observation(),
            self._info(False, False),
        )

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        old_distance = self._distances[self.agent]

        dr, dc = self.DELTAS[int(action)]

        candidate = (
            self.agent[0] + dr,
            self.agent[1] + dc,
        )

        r, c = candidate

        invalid = (
            not (
                0 <= r < self.maze_size
                and 0 <= c < self.maze_size
            )
            or self.walls[candidate]
        )

        if not invalid:
            self.agent = candidate

        self.steps += 1

        success = self.agent == self.exit

        new_distance = self._distances[self.agent]

        reward = 0.0

        if self.reward_mode in {
            "progress",
            "one_time_station",
            "repeated_station",
        }:
            reward += self.progress_scale * (
                old_distance - new_distance
            )

        if invalid:
            reward -= self.invalid_move_penalty

        if (
            self.station is not None
            and self.agent == self.station
        ):
            if self.reward_mode == "repeated_station":
                reward += self.station_reward

            elif (
                self.reward_mode == "one_time_station"
                and not self.station_collected
            ):
                reward += self.station_reward
                self.station_collected = True

        if success:
            reward += self.exit_reward

        terminated = bool(success)

        truncated = bool(
            self.steps >= self.max_steps
            and not terminated
        )

        return (
            self._observation(),
            float(reward),
            terminated,
            truncated,
            self._info(success, invalid),
        )
