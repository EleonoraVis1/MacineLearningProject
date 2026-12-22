
from src.maze_env import MazeEnv


def inspect_maze(seed=123):
    env = MazeEnv(
        maze_size=9,
        max_steps=300,
        reward_mode="progress",
    )

    env.reset(seed=seed)

    shortest_path = env._shortest_path(
        env.start,
        env.exit,
    )

    path_set = set(shortest_path)

    print("\nMAZE")
    print("S = Start | E = Exit | # = Wall | * = Shortest path")

    for r in range(env.maze_size):
        row = ""

        for c in range(env.maze_size):
            pos = (r, c)

            if pos == env.start:
                char = "S"
            elif pos == env.exit:
                char = "E"
            elif env.walls[pos]:
                char = "#"
            elif pos in path_set:
                char = "*"
            else:
                char = "."

            row += char + " "

        print(row)

    action_names = {
        MazeEnv.UP: "UP",
        MazeEnv.DOWN: "DOWN",
        MazeEnv.LEFT: "LEFT",
        MazeEnv.RIGHT: "RIGHT",
    }

    actions = []

    for current, nxt in zip(shortest_path, shortest_path[1:]):
        delta = (
            nxt[0] - current[0],
            nxt[1] - current[1],
        )

        action = next(
            action
            for action, direction in env.DELTAS.items()
            if direction == delta
        )

        actions.append(action_names[action])

    print("\nSTART:", env.start)
    print("EXIT:", env.exit)
    print("SHORTEST PATH LENGTH:", len(shortest_path) - 1)
    print("\nOPTIMAL ACTION SEQUENCE:")
    print(" -> ".join(actions))

    print("\nPATH COORDINATES:")
    print(shortest_path)

    env.close()


if __name__ == "__main__":
    inspect_maze()
