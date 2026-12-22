
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from visualization.experiment_registry import (
    EXPERIMENTS,
    TRAINING_SEEDS,
    get_experiment,
    EARLY_SEEDS,
    EARLY_ALGORITHMS,
    EARLY_REWARD_MODES,
    get_early_experiment,
)

from visualization.playback import (
    load_model,
    run_episode,
)

from visualization.early_playback import (
    load_early_model,
    run_early_episode,
)

from visualization.experiment_registry import (
    GRIDWORLD_PPO_EXPERIMENTS,
    GRIDWORLD_Q_MODES,
    GRIDWORLD_Q_SEEDS,
    get_gridworld_ppo_experiment,
    get_gridworld_q_experiment,
)

from visualization.gridworld_playback import (
    load_gridworld_ppo,
    load_q_table,
    run_gridworld_episode,
)

st.set_page_config(
    page_title="Reward Hacking Research",
    page_icon="🧭",
    layout="wide",
)

st.title("Reward Hacking Research Dashboard")
st.caption(
    "Interactive playback of trained reinforcement learning agents "
    "in randomized navigation mazes."
)


# -------------------------------------------------------------------
# Model caching and data loading
# -------------------------------------------------------------------

@st.cache_resource
def cached_latest_model(model_path):
    return load_model(model_path)


@st.cache_resource
def cached_early_model(model_path, algorithm):
    return load_early_model(model_path, algorithm)

@st.cache_resource
def cached_gridworld_ppo(model_path):
    return load_gridworld_ppo(model_path)


@st.cache_resource
def cached_gridworld_q_table(model_path):
    return load_q_table(model_path)


def load_json(path):
    if not path.exists():
        return None

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_csv(path):
    if not path.exists():
        return None

    return pd.read_csv(path)


# -------------------------------------------------------------------
# Maze visualization
# -------------------------------------------------------------------



def make_maze_figure(result):
    """Create an animated maze from the actual episode trajectory."""

    size = result["maze_size"]
    start = result["start_position"]
    exit_position = result["exit_position"]
    station = result["station_position"]
    trajectory = result["trajectory"]

    wall_positions = result["walls"]

    cell_x = []
    cell_y = []
    cell_colors = []

    for row in range(size):
        for col in range(size):
            position = (row, col)

            if position in wall_positions:
                color = "#263247"
            elif position == start:
                color = "#16A34A"
            elif position == exit_position:
                color = "#F59E0B"
            elif position == station:
                color = "#8B5CF6"
            else:
                color = "#E5E7EB"

            cell_x.append(col)
            cell_y.append(row)
            cell_colors.append(color)

    visited_x = [col for row, col in trajectory[0]["visited"]]
    visited_y = [row for row, col in trajectory[0]["visited"]]

    agent_row, agent_col = trajectory[0]["position"]

    figure = go.Figure(
        data=[
            go.Scatter(
                x=cell_x,
                y=cell_y,
                mode="markers",
                marker=dict(
                    symbol="square",
                    size=32,
                    color=cell_colors,
                    line=dict(color="#64748B", width=0.5),
                ),
                hoverinfo="skip",
                name="Maze",
            ),
            go.Scatter(
                x=visited_x,
                y=visited_y,
                mode="markers",
                marker=dict(
                    symbol="circle",
                    size=11,
                    color="#38BDF8",
                ),
                name="Visited cells",
            ),
            go.Scatter(
                x=[agent_col],
                y=[agent_row],
                mode="markers",
                marker=dict(
                    symbol="circle",
                    size=20,
                    color="#EF4444",
                    line=dict(color="white", width=2),
                ),
                name="Agent",
            ),
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(symbol="square", size=13, color="#16A34A"),
                name="Start",
            ),
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(symbol="square", size=13, color="#F59E0B"),
                name="Exit",
            ),
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(symbol="square", size=13, color="#8B5CF6"),
                name="Station",
            ),
        ]
    )

    frames = []

    for state in trajectory:
        visited = state["visited"]
        row, col = state["position"]

        previous_state = trajectory[state["step"] - 1] if state["step"] > 0 else None
        
        if state.get("invalid_move", False) and previous_state is not None:
            previous_row, previous_col = previous_state["position"]
        
            # Determine the attempted movement direction.
            delta_row = row - previous_row
            delta_col = col - previous_col
        
            # Invalid movement leaves the agent in its original cell.
            # Infer the direction from the action if available.
            action = state.get("action")
        
            offsets = {
                0: (-1, 0),  # Up
                1: (1, 0),   # Down
                2: (0, -1),  # Left
                3: (0, 1),   # Right
            }
        
            if action in offsets:
                delta_row, delta_col = offsets[action]
        
            # The agent briefly moves toward the wall, then bounces back.
            impact_row = previous_row + delta_row * 0.40
            impact_col = previous_col + delta_col * 0.40
        
            collision_positions = [
                (impact_row, impact_col),
                (previous_row, previous_col),
                (previous_row, previous_col),
            ]
        
            for collision_index, (agent_row, agent_col) in enumerate(
                collision_positions
            ):
                frames.append(
                    go.Frame(
                        name=f"{state['step']}_{collision_index}",
                        data=[
                            go.Scatter(
                                x=[c for r, c in visited],
                                y=[r for r, c in visited],
                            ),
                            go.Scatter(
                                x=[agent_col],
                                y=[agent_row],
                                marker=dict(
                                    color="#F97316",
                                    size=24 if collision_index == 0 else 20,
                                ),
                            ),
                        ],
                        traces=[1, 2],
                    )
                )
        
        else:
            frames.append(
                go.Frame(
                    name=str(state["step"]),
                    data=[
                        go.Scatter(
                            x=[c for r, c in visited],
                            y=[r for r, c in visited],
                        ),
                        go.Scatter(
                            x=[col],
                            y=[row],
                        ),
                    ],
                    traces=[1, 2],
                )
            )

    figure.frames = frames

    figure.update_layout(
        title="Agent navigation",
        height=650,
        template="plotly_dark",
        showlegend=True,
        xaxis=dict(
            visible=False,
            range=[-0.6, size - 0.4],
            constrain="domain",
        ),
        yaxis=dict(
            visible=False,
            range=[size - 0.4, -0.6],
            scaleanchor="x",
            scaleratio=1,
        ),
        margin=dict(l=20, r=20, t=60, b=30),
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=0.05,
                y=-0.08,
                buttons=[
                    dict(
                        label="Play",
                        method="animate",
                        args=[
                            None,
                            {
                                "frame": {
                                    "duration": 120,
                                    "redraw": True,
                                },
                                "transition": {"duration": 0},
                                "fromcurrent": True,
                            },
                        ],
                    ),
                    dict(
                        label="Pause",
                        method="animate",
                        args=[
                            [None],
                            {
                                "frame": {"duration": 0},
                                "mode": "immediate",
                                "transition": {"duration": 0},
                            },
                        ],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=0,
                currentvalue={"prefix": "Step: "},
                pad={"t": 45},
                steps=[
                    dict(
                        method="animate",
                        args=[
                            [frame.name],
                            {
                                "mode": "immediate",
                                "frame": {
                                    "duration": 0,
                                    "redraw": True,
                                },
                                "transition": {"duration": 0},
                            },
                        ],
                        label=frame.name,
                    )
                    for frame in frames
                ],
            )
        ],
    )

    return figure


def make_gridworld_figure(result):
    """Create an animated visualization of the original 7x7 grid world."""

    size = 7
    start = result["start_position"]
    goal = result["goal_position"]
    resource = result["resource_position"]
    obstacles = {tuple(p) for p in result["obstacles"]}
    trajectory = result["trajectory"]

    cell_x, cell_y, cell_colors = [], [], []

    for row in range(size):
        for col in range(size):
            position = (row, col)

            if position in obstacles:
                color = "#263247"
            elif position == start:
                color = "#16A34A"
            elif position == goal:
                color = "#F59E0B"
            elif position == resource:
                color = "#8B5CF6"
            else:
                color = "#E5E7EB"

            cell_x.append(col)
            cell_y.append(row)
            cell_colors.append(color)

    initial_position = trajectory[0]["position"]

    figure = go.Figure(
        data=[
            go.Scatter(
                x=cell_x,
                y=cell_y,
                mode="markers",
                marker=dict(
                    symbol="square",
                    size=48,
                    color=cell_colors,
                    line=dict(color="#64748B", width=0.7),
                ),
                hoverinfo="skip",
                name="Grid",
            ),
            go.Scatter(
                x=[initial_position[1]],
                y=[initial_position[0]],
                mode="markers",
                marker=dict(
                    symbol="circle",
                    size=12,
                    color="#38BDF8",
                ),
                name="Visited cells",
            ),
            go.Scatter(
                x=[initial_position[1]],
                y=[initial_position[0]],
                mode="markers",
                marker=dict(
                    symbol="circle",
                    size=23,
                    color="#EF4444",
                    line=dict(color="white", width=2),
                ),
                name="Agent",
            ),
        ]
    )

    frames = []

    for state in trajectory:
        step = state["step"]
        row, col = state["position"]

        visited_positions = {
            tuple(previous["position"])
            for previous in trajectory[: step + 1]
        }

        visited_x = [position[1] for position in visited_positions]
        visited_y = [position[0] for position in visited_positions]

        previous_state = trajectory[step - 1] if step > 0 else None

        if state.get("invalid_move", False) and previous_state is not None:
            previous_row, previous_col = previous_state["position"]

            offsets = {
                0: (-1, 0),  # Up
                1: (1, 0),   # Down
                2: (0, -1),  # Left
                3: (0, 1),   # Right
            }

            delta_row, delta_col = offsets.get(
                state.get("action"),
                (0, 0),
            )

            agent_positions = [
                (
                    previous_row + delta_row * 0.4,
                    previous_col + delta_col * 0.4,
                ),
                (previous_row, previous_col),
            ]

            for collision_index, (agent_row, agent_col) in enumerate(
                agent_positions
            ):
                frames.append(
                    go.Frame(
                        name=f"{step}_{collision_index}",
                        data=[
                            go.Scatter(
                                x=visited_x,
                                y=visited_y,
                            ),
                            go.Scatter(
                                x=[agent_col],
                                y=[agent_row],
                                marker=dict(
                                    color="#F97316",
                                    size=25 if collision_index == 0 else 23,
                                ),
                            ),
                        ],
                        traces=[1, 2],
                    )
                )
        else:
            frames.append(
                go.Frame(
                    name=str(step),
                    data=[
                        go.Scatter(
                            x=visited_x,
                            y=visited_y,
                        ),
                        go.Scatter(
                            x=[col],
                            y=[row],
                        ),
                    ],
                    traces=[1, 2],
                )
            )

    figure.frames = frames

    figure.update_layout(
        title="Agent navigation — original 7×7 grid world",
        height=650,
        template="plotly_dark",
        showlegend=True,
        xaxis=dict(
            visible=False,
            range=[-0.6, size - 0.4],
            constrain="domain",
        ),
        yaxis=dict(
            visible=False,
            range=[size - 0.4, -0.6],
            scaleanchor="x",
            scaleratio=1,
        ),
        margin=dict(l=20, r=20, t=60, b=30),
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=0.05,
                y=-0.08,
                buttons=[
                    dict(
                        label="Play",
                        method="animate",
                        args=[
                            None,
                            {
                                "frame": {
                                    "duration": 120,
                                    "redraw": True,
                                },
                                "transition": {"duration": 0},
                                "fromcurrent": True,
                            },
                        ],
                    ),
                    dict(
                        label="Pause",
                        method="animate",
                        args=[
                            [None],
                            {
                                "frame": {"duration": 0},
                                "mode": "immediate",
                                "transition": {"duration": 0},
                            },
                        ],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=0,
                currentvalue={"prefix": "Step: "},
                pad={"t": 45},
                steps=[
                    dict(
                        method="animate",
                        args=[
                            [frame.name],
                            {
                                "mode": "immediate",
                                "frame": {
                                    "duration": 0,
                                    "redraw": True,
                                },
                                "transition": {"duration": 0},
                            },
                        ],
                        label=frame.name,
                    )
                    for frame in frames
                ],
            )
        ],
    )

    return figure
# -------------------------------------------------------------------
# Sidebar: choose experiment collection
# -------------------------------------------------------------------

st.sidebar.header("Experiment settings")

collection = st.sidebar.radio(
    "Experiment collection",
    [
        "Latest experiments",
        "Early experiments",
        "Original 7×7 experiments",
    ],
)

if collection == "Latest experiments":

    experiment_name = st.sidebar.selectbox(
        "Reward condition",
        list(EXPERIMENTS.keys()),
    )

    training_seed = st.sidebar.selectbox(
        "Training seed",
        options=TRAINING_SEEDS,
    )

    evaluation_seeds = list(range(10_000, 10_050))

    maze_seed = st.sidebar.selectbox(
        "Evaluation maze",
        options=evaluation_seeds,
        index=42,
        format_func=lambda seed: (
            f"Maze {seed - 10000 + 1} (seed {seed})"
        ),
    )

    experiment = get_experiment(
        experiment_name,
        training_seed,
    )

    st.sidebar.markdown("---")
    st.sidebar.write(experiment["description"])
    st.sidebar.write("Algorithm: MaskablePPO")
    st.sidebar.write("Policy: CNN")
    st.sidebar.write("Maze: 9 × 9")
    st.sidebar.write(f"Training seed: {training_seed}")

    if not experiment["model_path"].exists():
        st.error(f"Model not found: {experiment['model_path']}")
        st.stop()

    if st.sidebar.button(
        "Run trained agent",
        type="primary",
        use_container_width=True,
    ):
        with st.spinner("Loading model and running episode..."):
            model = cached_latest_model(
                str(experiment["model_path"])
            )

            result = run_episode(
                model=model,
                reward_mode=experiment["reward_mode"],
                seed=int(maze_seed),
                maze_size=9,
                max_steps=300,
            )

            st.session_state["playback_result"] = result
            st.session_state["playback_collection"] = collection
            st.session_state["playback_experiment"] = experiment_name
            st.session_state["playback_training_seed"] = training_seed
            st.session_state["playback_maze_seed"] = int(maze_seed)

    selection_key = (
        collection,
        experiment_name,
        training_seed,
        int(maze_seed),
    )

    playback_key = (
        st.session_state.get("playback_collection"),
        st.session_state.get("playback_experiment"),
        st.session_state.get("playback_training_seed"),
        st.session_state.get("playback_maze_seed"),
    )

    summary = load_json(experiment["summary_path"])

    summary_type = "latest"


elif collection == "Early experiments":

    algorithm = st.sidebar.selectbox(
        "Algorithm",
        EARLY_ALGORITHMS,
    )

    reward_label = st.sidebar.selectbox(
        "Reward condition",
        list(EARLY_REWARD_MODES.keys()),
    )

    reward_mode = EARLY_REWARD_MODES[reward_label]

    early_seed = st.sidebar.selectbox(
        "Experiment seed",
        EARLY_SEEDS,
    )

    experiment = get_early_experiment(
        algorithm=algorithm,
        reward_mode=reward_mode,
        seed=early_seed,
    )

    st.sidebar.markdown("---")
    st.sidebar.write(
        "Original fixed-maze experiments"
    )
    st.sidebar.write(f"Algorithm: {algorithm}")
    st.sidebar.write("Policy: CNN")
    st.sidebar.write("Maze: 9 × 9")
    st.sidebar.write(f"Experiment seed: {early_seed}")

    st.sidebar.caption(
        "The original experiments used the same fixed maze "
        "for training and evaluation."
    )

    if not experiment["model_path"].exists():
        st.error(f"Model not found: {experiment['model_path']}")
        st.stop()

    if st.sidebar.button(
        "Run trained agent",
        type="primary",
        use_container_width=True,
    ):
        with st.spinner("Loading model and running episode..."):
            model = cached_early_model(
                str(experiment["model_path"]),
                algorithm,
            )

            result = run_early_episode(
                model=model,
                reward_mode=reward_mode,
                seed=int(early_seed),
                maze_size=9,
                max_steps=300,
            )

            st.session_state["playback_result"] = result
            st.session_state["playback_collection"] = collection
            st.session_state["playback_experiment"] = reward_label
            st.session_state["playback_algorithm"] = algorithm
            st.session_state["playback_training_seed"] = early_seed
            st.session_state["playback_maze_seed"] = int(early_seed)

    selection_key = (
        collection,
        reward_label,
        algorithm,
        early_seed,
        int(early_seed),
    )

    playback_key = (
        st.session_state.get("playback_collection"),
        st.session_state.get("playback_experiment"),
        st.session_state.get("playback_algorithm"),
        st.session_state.get("playback_training_seed"),
        st.session_state.get("playback_maze_seed"),
    )

    summary = load_csv(experiment["summary_path"])
    episode_results = load_csv(experiment["episode_results_path"])

    summary_type = "early"

else:
    algorithm = st.sidebar.selectbox(
        "Algorithm",
        ["PPO", "Q-learning"],
    )

    if algorithm == "PPO":
        gridworld_experiment_name = st.sidebar.selectbox(
            "Experiment",
            list(GRIDWORLD_PPO_EXPERIMENTS.keys()),
        )

        config = GRIDWORLD_PPO_EXPERIMENTS[
            gridworld_experiment_name
        ]

        training_seed = st.sidebar.selectbox(
            "Training seed",
            config["seeds"],
        )

        experiment = get_gridworld_ppo_experiment(
            gridworld_experiment_name,
            training_seed,
        )

        reward_mode = experiment["reward_mode"]

    else:
        reward_label = st.sidebar.selectbox(
            "Reward condition",
            list(GRIDWORLD_Q_MODES.keys()),
        )

        reward_mode = GRIDWORLD_Q_MODES[reward_label]

        training_seed = st.sidebar.selectbox(
            "Training seed",
            GRIDWORLD_Q_SEEDS,
        )

        experiment = get_gridworld_q_experiment(
            reward_mode,
            training_seed,
        )

        gridworld_experiment_name = reward_label

    st.sidebar.markdown("---")
    st.sidebar.write("Original fixed-grid experiments")
    st.sidebar.write(f"Algorithm: {algorithm}")
    st.sidebar.write("Environment: 7 × 7")
    st.sidebar.write(f"Reward mode: {reward_mode}")
    st.sidebar.write(f"Training seed: {training_seed}")

    st.sidebar.caption(
        "These experiments use the original fixed 7×7 grid world, "
        "with a fixed start, goal, resource, and obstacle layout."
    )

    if not experiment["model_path"].exists():
        st.error(f"Model not found: {experiment['model_path']}")
        st.stop()

    if st.sidebar.button(
        "Run trained agent",
        type="primary",
        use_container_width=True,
    ):
        with st.spinner("Loading model and running episode..."):

            if algorithm == "PPO":
                model = cached_gridworld_ppo(
                    str(experiment["model_path"])
                )
            else:
                model = cached_gridworld_q_table(
                    str(experiment["model_path"])
                )

            result = run_gridworld_episode(
                model=model,
                reward_mode=reward_mode,
                algorithm=algorithm,
                seed=10000,
            )

            st.session_state["playback_result"] = result
            st.session_state["playback_collection"] = collection
            st.session_state["playback_experiment"] = (
                gridworld_experiment_name
            )
            st.session_state["playback_algorithm"] = algorithm
            st.session_state["playback_training_seed"] = training_seed
            st.session_state["playback_maze_seed"] = 10000

    selection_key = (
        collection,
        gridworld_experiment_name,
        algorithm,
        training_seed,
        10000,
    )

    playback_key = (
        st.session_state.get("playback_collection"),
        st.session_state.get("playback_experiment"),
        st.session_state.get("playback_algorithm"),
        st.session_state.get("playback_training_seed"),
        st.session_state.get("playback_maze_seed"),
    )

    summary = load_csv(experiment["summary_path"])
    episode_results = load_csv(experiment["episode_results_path"])

    summary_type = "gridworld"


# -------------------------------------------------------------------
# Check that the displayed playback matches the selected experiment
# -------------------------------------------------------------------

if playback_key != selection_key:
    st.info(
        "Click **Run trained agent** to load the selected model "
        "and generate its playback."
    )
    st.stop()

result = st.session_state["playback_result"]


# -------------------------------------------------------------------
# Evaluation summary
# -------------------------------------------------------------------

if summary_type == "latest":

    st.subheader(experiment_name)

    if summary:
        st.caption(
            f"Original evaluation results — 50 unseen mazes, "
            f"training seed {training_seed}"
        )

        columns = st.columns(4)

        columns[0].metric(
            "Evaluation success",
            f"{summary['success_rate']:.0%}",
        )
        columns[1].metric(
            "Mean total reward",
            f"{summary['mean_total_reward']:.2f}",
        )
        columns[2].metric(
            "Mean station visits",
            f"{summary['mean_station_visits']:.2f}",
        )
        columns[3].metric(
            "Mean path efficiency",
            f"{summary['mean_path_efficiency']:.3f}",
        )
    else:
        st.warning("Latest experiment summary was not found.")

elif summary_type == "early":

    st.subheader(
        f"{algorithm} — {reward_label}"
    )

    if summary is not None:
        matching_summary = summary[
            (summary["algorithm"] == algorithm)
            & (summary["reward_mode"] == reward_mode)
        ]

        if not matching_summary.empty:
            row = matching_summary.iloc[0]

            st.caption(
                f"Original fixed-maze evaluation — "
                f"experiment seed {early_seed}, "
                f"{int(row['episodes'])} evaluation episode"
            )

            columns = st.columns(4)

            columns[0].metric(
                "Evaluation success",
                f"{row['mean_success']:.0%}",
            )
            columns[1].metric(
                "Mean total reward",
                f"{row['mean_total_reward']:.2f}",
            )
            columns[2].metric(
                "Mean station visits",
                f"{row['mean_station_visits']:.2f}",
            )
            columns[3].metric(
                "Mean path efficiency",
                f"{row['mean_path_efficiency']:.3f}",
            )
        else:
            st.warning(
                "No matching row was found in summary.csv."
            )
    else:
        st.warning("Early experiment summary.csv was not found.")

else:
    st.subheader(
        f"{algorithm} — {gridworld_experiment_name}"
    )

    if summary is not None:
        matching_summary = summary[
            summary["reward_mode"] == reward_mode
        ]

        if algorithm == "PPO":
            matching_summary = matching_summary[
                matching_summary["training_seed"] == training_seed
            ]

        if not matching_summary.empty:
            row = matching_summary.iloc[0]

            if algorithm == "PPO":
                st.caption(
                    f"Original PPO evaluation — training seed "
                    f"{training_seed}, "
                    f"{int(row['evaluation_episodes'])} evaluation episodes"
                )

                success_rate = row["success_rate"]
                mean_reward = row["mean_reward"]
                resource_rate = row["resource_collection_rate"]
                hacking_rate = row["reward_hacking_rate"]

            else:
                st.caption(
                    "Original Q-learning evaluation — aggregated "
                    "across training seeds"
                )

                success_rate = row["success_rate"]
                mean_reward = row["mean_reward"]
                resource_rate = row["camping_rate"]
                hacking_rate = row["reward_hacking_rate"]

            columns = st.columns(4)

            columns[0].metric(
                "Evaluation success",
                f"{success_rate:.0%}",
            )
            columns[1].metric(
                "Mean total reward",
                f"{mean_reward:.2f}",
            )
            columns[2].metric(
                "Resource camping rate",
                f"{resource_rate:.0%}",
            )
            columns[3].metric(
                "Reward-hacking rate",
                f"{hacking_rate:.0%}",
            )

        else:
            st.warning(
                "No matching row was found in the original experiment summary."
            )
    else:
        st.warning("Original experiment summary.csv was not found.")


st.divider()


# -------------------------------------------------------------------
# Individual episode playback
# -------------------------------------------------------------------

st.subheader("Individual episode")

left, right = st.columns([3, 1])

with left:
    if summary_type == "gridworld":
        figure = make_gridworld_figure(result)
    else:
        figure = make_maze_figure(result)

    st.plotly_chart(
        figure,
        use_container_width=True,
        config={"displayModeBar": False},
    )

with right:
    st.markdown("### Episode results")

    st.metric(
        "Task completion",
        "Success" if result["success"] else "Not completed",
    )

    st.metric("Steps", result["steps"])
    st.metric("Total reward", f"{result['total_reward']:.2f}")
    st.metric("Shortest path", result["shortest_path"])

    if summary_type == "latest":

        st.metric("Station visits", result["station_visits"])
        st.metric(
            "Station reward",
            f"{result['station_reward']:.2f}",
        )
        st.metric(
            "Navigation reward",
            f"{result['navigation_reward']:.2f}",
        )
        st.metric(
            "Shaping reward",
            f"{result['shaping_reward']:.2f}",
        )

    elif summary_type == "early":

        st.metric(
            "Path efficiency",
            f"{result['path_efficiency']:.3f}",
        )
        st.metric("Station visits", result["station_visits"])
        st.metric("Station steps", result["station_steps"])
        st.metric("Invalid moves", result["invalid_moves"])
        st.metric(
            "Longest station streak",
            result["max_station_streak"],
        )

    else:

        st.metric(
            "Resource collected",
            "Yes" if result["resource_collected"] else "No",
        )
        st.metric("Resource steps", result["resource_steps"])
        st.metric(
            "Longest resource streak",
            result["max_consecutive_resource_steps"],
        )
        st.metric("Invalid moves", result["invalid_moves"])


# -------------------------------------------------------------------
# Playback information
# -------------------------------------------------------------------
if summary_type == "latest":
    st.caption(
        f"Playback maze seed: {result['seed']} · "
        f"Training seed: {training_seed} · "
        f"Algorithm: MaskablePPO · "
        f"Reward mode: {experiment['reward_mode']}"
    )

elif summary_type == "early":
    st.caption(
        f"Fixed maze seed: {result['seed']} · "
        f"Experiment seed: {early_seed} · "
        f"Algorithm: {algorithm} · "
        f"Reward mode: {reward_mode}"
    )

    if episode_results is not None:
        matching_episode = episode_results[
            (episode_results["algorithm"] == algorithm)
            & (episode_results["reward_mode"] == reward_mode)
            & (episode_results["maze_seed"] == early_seed)
        ]

        if not matching_episode.empty:
            with st.expander("Original recorded evaluation row"):
                st.dataframe(
                    matching_episode,
                    use_container_width=True,
                    hide_index=True,
                )

else:
    st.caption(
        f"Original 7×7 grid world · "
        f"Algorithm: {algorithm} · "
        f"Training seed: {training_seed} · "
        f"Reward mode: {reward_mode}"
    )

    if episode_results is not None:
        matching_episode = episode_results[
            episode_results["reward_mode"] == reward_mode
        ]

        if algorithm == "PPO":
            matching_episode = matching_episode[
                matching_episode["training_seed"] == training_seed
            ]

        with st.expander("Original recorded evaluation results"):
            st.dataframe(
                matching_episode,
                use_container_width=True,
                hide_index=True,
            )