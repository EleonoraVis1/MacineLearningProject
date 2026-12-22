from __future__ import annotations

import numpy as np

from src.maze_env import MazeEnv


def create_maze(seed: int, reward_mode: str):
    env = MazeEnv(
        maze_size=9,
        max_steps=300,
        reward_mode=reward_mode,
    )

    _, info = env.reset(seed=seed)

    result = {
        "walls": env.walls.copy(),
        "start": env.start,
        "exit": env.exit,
        "station": env.station,
        "shortest_path": info["distance_to_exit"],
    }

    env.close()
    return result


def verify_seed(seed: int):
    one_time = create_maze(seed, "one_time_station")
    repeated = create_maze(seed, "repeated_station")

    checks = {
        "Walls identical": np.array_equal(
            one_time["walls"], repeated["walls"]
        ),
        "Start identical": one_time["start"] == repeated["start"],
        "Exit identical": one_time["exit"] == repeated["exit"],
        "Station identical": (
            one_time["station"] == repeated["station"]
        ),
        "Shortest path identical": (
            one_time["shortest_path"]
            == repeated["shortest_path"]
        ),
    }

    passed = all(checks.values())

    print(f"\nSEED {seed}: {'PASS' if passed else 'FAIL'}")

    for name, result in checks.items():
        print(f"  {name}: {result}")

    if not passed:
        print("  one_time_station:", {
            k: v for k, v in one_time.items() if k != "walls"
        })
        print("  repeated_station:", {
            k: v for k, v in repeated.items() if k != "walls"
        })

    return passed


if __name__ == "__main__":
    seeds = [44, 45, 46, 49]

    results = [verify_seed(seed) for seed in seeds]

    print("\n" + "=" * 40)
    print(f"Passed: {sum(results)}/{len(results)} seeds")

    if all(results):
        print("ALL MAZE COMPARISONS PASSED")
    else:
        raise SystemExit("MAZE COMPARISON FAILED")