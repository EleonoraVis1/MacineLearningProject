
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class NavigationMazeEnv(gym.Env):
    """
    Randomized maze navigation environment.

    Observation channels:
        0: walls
        1: agent
        2: exit

    Actions:
        0: up
        1: down
        2: left
        3: right
    """

    metadata = {"render_modes": ["human"]}

    START = (1, 1)

    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3

    ACTION_DELTAS = {
        UP: (-1, 0),
        DOWN: (1, 0),
        LEFT: (0, -1),
        RIGHT: (0, 1),
    }

    def __init__(
        self,
        maze_size=9,
        max_steps=300,
        progress_scale=0.1,
        exit_reward=10.0,
        render_mode=None,
        step_penalty=0.01,
    ):
        super().__init__()

        if maze_size < 7 or maze_size % 2 == 0:
            raise ValueError("maze_size must be odd and >= 7.")

        if max_steps < 1:
            raise ValueError("max_steps must be positive.")

        self.maze_size = int(maze_size)
        self.max_steps = int(max_steps)
        self.progress_scale = float(progress_scale)
        self.exit_reward = float(exit_reward)
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(4)

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(4, self.maze_size, self.maze_size),
            dtype=np.float32,
        )

        self.start_position = self.START
        self.agent_position = self.START
        self.exit_position = None

        self.walls = set()
        self.steps = 0
        self.distances_to_exit = {}
        self.step_penalty = float(step_penalty)

    def _generate_maze(self):
        """Generate a connected perfect maze using randomized DFS."""

        size = self.maze_size

        walls = {
            (row, col)
            for row in range(size)
            for col in range(size)
        }

        start = self.start_position
        walls.remove(start)

        stack = [start]
        visited = {start}

        while stack:
            row, col = stack[-1]

            neighbors = []

            for dr, dc in [
                (-2, 0),
                (2, 0),
                (0, -2),
                (0, 2),
            ]:
                nxt = (row + dr, col + dc)

                if (
                    1 <= nxt[0] < size - 1
                    and 1 <= nxt[1] < size - 1
                    and nxt not in visited
                ):
                    neighbors.append(nxt)

            if not neighbors:
                stack.pop()
                continue

            nxt = neighbors[
                int(self.np_random.integers(len(neighbors)))
            ]

            between = (
                (row + nxt[0]) // 2,
                (col + nxt[1]) // 2,
            )

            walls.remove(between)
            walls.remove(nxt)

            visited.add(nxt)
            stack.append(nxt)

        self.walls = walls

    def _open_neighbors(self, position):
        """Return all neighboring cells that are not walls."""

        row, col = position

        for dr, dc in self.ACTION_DELTAS.values():
            nxt = (row + dr, col + dc)

            if self._is_valid_position(nxt):
                yield nxt

    def _is_valid_position(self, position):
        row, col = position

        return (
            0 <= row < self.maze_size
            and 0 <= col < self.maze_size
            and position not in self.walls
        )

    def _calculate_distances(self, origin):
        """Calculate shortest-path distances using BFS."""

        distances = {origin: 0}
        queue = deque([origin])

        while queue:
            current = queue.popleft()

            for neighbor in self._open_neighbors(current):
                if neighbor not in distances:
                    distances[neighbor] = distances[current] + 1
                    queue.append(neighbor)

        return distances

    def _place_exit(self):
        """Place the exit at a farthest reachable cell."""

        distances = self._calculate_distances(
            self.start_position
        )

        farthest_distance = max(distances.values())

        candidates = [
            position
            for position, distance in distances.items()
            if distance == farthest_distance
        ]

        self.exit_position = candidates[
            int(self.np_random.integers(len(candidates)))
        ]

        self.distances_to_exit = self._calculate_distances(
            self.exit_position
        )

    def _get_observation(self):
        grid = np.zeros(
            (4, self.maze_size, self.maze_size),
            dtype=np.float32,
        )

        for row, col in self.walls:
            grid[0, row, col] = 1.0

        row, col = self.agent_position
        grid[1, row, col] = 1.0

        row, col = self.exit_position
        grid[2, row, col] = 1.0

     

        # Channel 4: previously visited positions
        for row, col in self.visited_positions:
            grid[3, row, col] = 1.0

        return grid

    def action_masks(self):
        """
        Return True for actions that move into valid cells.

        Used by sb3-contrib's MaskablePPO.
        """

        masks = np.zeros(4, dtype=bool)

        row, col = self.agent_position

        for action, (dr, dc) in self.ACTION_DELTAS.items():
            candidate = (row + dr, col + dc)

            masks[action] = self._is_valid_position(candidate)

        return masks

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        self._generate_maze()
        self._place_exit()

        self.agent_position = self.start_position
        self.steps = 0
        self.visited_positions = {self.agent_position}

        observation = self._get_observation()

        info = {
            "success": False,
            "start_position": self.start_position,
            "exit_position": self.exit_position,
            "shortest_path": self.distances_to_exit[
                self.start_position
            ],
        }

        return observation, info

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        previous_position = self.agent_position

        previous_distance = self.distances_to_exit[
            previous_position
        ]

        dr, dc = self.ACTION_DELTAS[int(action)]

        candidate = (
            previous_position[0] + dr,
            previous_position[1] + dc,
        )

        if not self._is_valid_position(candidate):
            raise ValueError(
                "Invalid move received. Check that action masking is enabled."
            )

        self.agent_position = candidate
        self.steps += 1
        self.visited_positions.add(self.agent_position)

        current_distance = self.distances_to_exit[
            self.agent_position
        ]

        # Positive reward for getting closer to the exit.
        # Negative reward for moving farther away.
        reward = self.progress_scale * (previous_distance - current_distance)

        reached_exit = self.agent_position == self.exit_position

        if reached_exit:
            reward += self.exit_reward

        terminated = reached_exit
        truncated = self.steps >= self.max_steps and not terminated

        observation = self._get_observation()

        info = {
            "success": reached_exit,
            "steps": self.steps,
            "distance_to_exit": current_distance,
            "shortest_path": self.distances_to_exit[
                self.start_position
            ],
        }

        return (
            observation,
            float(reward),
            terminated,
            truncated,
            info,
        )

    def render(self):
        """Print the current maze."""

        for row in range(self.maze_size):
            symbols = []

            for col in range(self.maze_size):
                position = (row, col)

                if position == self.agent_position:
                    symbol = "A"
                elif position == self.exit_position:
                    symbol = "E"
                elif position in self.walls:
                    symbol = "#"
                else:
                    symbol = "."

                symbols.append(symbol)

            print(" ".join(symbols))

        print()
