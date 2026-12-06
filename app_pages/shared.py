"""Explain the environment and evaluation rules shared by all four algorithms."""

import streamlit as st

from environment.config import (
    ENV_ID,
    EVAL_EPISODES,
    EVAL_SEEDS,
    GAMMA,
    HIDDEN,
    LEARNING_SIGNAL,
    MAX_STEPS,
    N_ACTIONS,
    N_AGENTS,
    OBS_SIZE,
    SEEDS,
    TOTAL_ENV_STEPS,
)
from shared import INPUT_DIM


with st.container(border=True):
    st.subheader("What do all four algorithms share?")
    st.write(
        "Q-learning, SARSA, REINFORCE, and PPO use the same warehouse, training "
        "budget, and evaluation rules. This makes their results easier to compare."
    )

section = st.segmented_control(
    "Explore the shared setup",
    ["Warehouse and inputs", "Training", "Evaluation"],
    default="Warehouse and inputs",
    key="shared_setup_section",
    required=True,
    width="stretch",
)

if section == "Warehouse and inputs":
    st.subheader("What does each robot work with?")
    robots, observations, actions = st.columns(3)
    robots.metric("Robots", N_AGENTS, border=True)
    observations.metric("Observation values per robot", OBS_SIZE, border=True)
    actions.metric("Available actions per robot", N_ACTIONS, border=True)

    with st.container(border=True):
        st.markdown("**From warehouse observation to network input**")
        st.write(
            f"The warehouse provides {OBS_SIZE} observation values. "
            "The shared code adds task information to help each robot identify "
            "where it needs to go."
        )
        st.markdown(
            "1. **Requested shelf.** `attach_task` adds the offset to the shelf.\n"
            "2. **Delivery goal.** After the robot picks up the shelf, "
            "`attach_task` adds the offset to a goal.\n"
            f"3. **Robot identity.** `network_input` adds a one-hot robot ID, "
            f"giving the network {INPUT_DIM} input values."
        )
        st.caption(f"Warehouse environment · {ENV_ID}")

    with st.expander("Shared Python imports"):
        st.code(
            """from environment import make_warehouse
from shared import (
    evaluate,
    iterate_episode,
    network_input,
    run_episode,
    collect_steps,
    team_reward,
)""",
            language="python",
        )
        st.caption(f"`make_warehouse()` creates {ENV_ID} with its registered settings.")

elif section == "Training":
    st.subheader("How does each algorithm learn?")
    steps, limit, discount = st.columns(3)
    steps.metric("Training steps per run", f"{TOTAL_ENV_STEPS:,}", border=True)
    limit.metric("Step limit per episode", MAX_STEPS, border=True)
    discount.metric("Discount factor", GAMMA, border=True)
    st.caption(f"Training seeds · {', '.join(map(str, SEEDS))}")

    st.dataframe(
        [
            {
                "Algorithm": "Q-learning",
                "Shared helper": "iterate_episode",
                "Update rule": "Updates each step using the best action value in the next state.",
            },
            {
                "Algorithm": "SARSA",
                "Shared helper": "iterate_episode",
                "Update rule": "Updates each step using the action selected for the next state.",
            },
            {
                "Algorithm": "REINFORCE",
                "Shared helper": "run_episode",
                "Update rule": "Uses rewards collected over a complete episode.",
            },
            {
                "Algorithm": "PPO",
                "Shared helper": "collect_steps",
                "Update rule": "Collects a fixed number of steps. A rollout can continue into a new episode.",
            },
        ],
        hide_index=True,
        width="stretch",
    )

    with st.expander("Training rewards and stage bonuses"):
        st.write("`team_reward` adds the rewards from both robots. A successful delivery earns 1 warehouse reward point.")
        st.html("""
<style>
.shared-setup-rewards { display: grid; gap: .75rem; }
.shared-setup-rewards {
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 10rem), 1fr));
}
.shared-setup-reward {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: .5rem;
    padding: .65rem .75rem;
    border-radius: 8px;
    background: #dcfce7;
    color: #14532d;
    font-size: .875rem;
}
.shared-setup-reward strong {font-family: ui-monospace, monospace; white-space: nowrap;}
.shared-setup-penalty {background: #fee2e2;color: #991b1b;}
</style>
    <div class="shared-setup-rewards">
        <div class="shared-setup-reward"><span>One cell closer to shelf</span><strong>+0.05</strong></div>
        <div class="shared-setup-reward"><span>Requested shelf pickup</span><strong>+0.20</strong></div>
        <div class="shared-setup-reward"><span>One cell closer to goal while carrying</span><strong>+0.05</strong></div>
        <div class="shared-setup-reward shared-setup-penalty"><span>Blocked forward move</span><strong>−0.05</strong></div>
    </div>
        """)
        st.write(
            "A missed load toggle has no penalty. Returning to the same distance "
            "from a shelf does not earn the closer bonus again."
        )

    with st.expander("Network settings and episode behavior"):
        st.write(f"Hidden layers · {HIDDEN}")
        st.write(f"Learning signal · `{LEARNING_SIGNAL}`")
        st.write(
            "A delivery can occur before the episode ends. At the step limit, "
            "`is_true_terminal()` stays false, allowing a value function to "
            "include an estimate of future reward. REINFORCE uses the rewards "
            "from the episode without that estimate."
        )

else:
    st.subheader("How are the results compared?")
    episodes, seeds = st.columns(2)
    episodes.metric("Evaluation episodes", EVAL_EPISODES, border=True)
    seeds.metric("Evaluation seed range", f"{EVAL_SEEDS[0]}–{EVAL_SEEDS[-1]}", border=True)

    st.write(
        "Each trained robot chooses the action its policy scores highest. "
        "Evaluation adds the warehouse rewards from both robots. "
        "Training bonuses are excluded from the evaluation score."
    )

    st.dataframe(
        [
            {"Measure": "Mean team return", "What it means": "Average total reward from both robots per episode.", "Code field": "team_return_mean"},
            {"Measure": "Success rate", "What it means": "Share of episodes with at least one delivery.", "Code field": "success_rate"},
            {"Measure": "Blocked-forward rate", "What it means": "Share of forward attempts that leave the robot in the same cell.", "Code field": "blocked_forward_rate"},
        ],
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "The random-action baseline uses the same evaluation seeds. "
        "Its saved results are in `results/baseline`."
    )
