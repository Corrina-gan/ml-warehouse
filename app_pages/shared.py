"""Explain the environment and evaluation rules shared by all four algorithms."""

import streamlit as st

from environment.config import (
    ENV_ID,
    EVAL_EPISODES,
    EVAL_SEEDS,
    EXTENDED_ENV_STEPS,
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
from shared.task_features import TASK_EXTRA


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
            f"`attach_task` adds {TASK_EXTRA} task numbers, and `network_input` "
            f"adds a one-hot robot ID. The network sees {INPUT_DIM} values."
        )
        st.markdown(
            "1. **Assigned target.** While the robot is empty, the first two numbers are the offset "
            "to the shelf assigned to that robot. The closer empty robot keeps the nearest free shelf, "
            "and the other empty robot is sent to the other request. While it carries a shelf nobody "
            "requested, those two numbers point at the nearest free storage cell.\n"
            "2. **Delivery goal.** After the assigned pickup, the next two numbers are the offset "
            "to the nearest goal. They stay zero before the pickup.\n"
            "3. **Carried request.** One number is 1 only while the carried shelf is still requested.\n"
            "4. **Open path.** The last two task numbers are the first step of a shortest path "
            "around standing shelves and the other robot.\n"
            f"5. **Robot identity.** `network_input` appends the one-hot ID, "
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
    st.caption(
        f"A comparison run continues to {EXTENDED_ENV_STEPS:,} steps when the delivery mean "
        f"is still higher at {TOTAL_ENV_STEPS:,} than at the previous check. "
        f"The comparison score stays the {TOTAL_ENV_STEPS:,}-step score."
    )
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
        st.write(
            "Each robot trains on its own warehouse reward plus its own stage bonus. "
            "`team_reward` is the sum of the two warehouse rewards, without the bonus. "
            "A successful delivery earns 1 warehouse reward point for the robot on the goal."
        )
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
        <div class="shared-setup-reward shared-setup-penalty"><span>One cell farther from shelf</span><strong>−0.05</strong></div>
        <div class="shared-setup-reward"><span>Requested shelf pickup</span><strong>+0.20</strong></div>
        <div class="shared-setup-reward"><span>One cell closer to goal while carrying</span><strong>+0.05</strong></div>
        <div class="shared-setup-reward shared-setup-penalty"><span>One cell farther from goal while carrying</span><strong>−0.05</strong></div>
        <div class="shared-setup-reward shared-setup-penalty"><span>Blocked forward move</span><strong>−0.05</strong></div>
        <div class="shared-setup-reward"><span>One cell closer to free storage</span><strong>+0.05</strong></div>
        <div class="shared-setup-reward"><span>Stores an unwanted shelf</span><strong>+0.20</strong></div>
        <div class="shared-setup-reward shared-setup-penalty"><span>Repeated ineffective movement</span><strong>−0.05</strong></div>
        <div class="shared-setup-reward"><span>Successful delivery</span><strong>+1.00</strong></div>
    </div>
        """)
        st.write(
            "A missed load toggle has no penalty. A turn that stays at the same "
            "distance pays nothing. Moving farther costs 0.05 per cell only when a "
            "neighbouring cell would have been closer and was open. A step around a "
            "shelf, a wall, or the other robot is not charged, and walking back over "
            "those cells does not pay, so a detour cannot be farmed. The next cell "
            "that is actually closer still pays 0.05. The pickup bonus stays 0.20, "
            "and putting an unwanted shelf into storage pays 0.20. A second action "
            "that stays on the same cell, or a step back onto the cell just left, "
            "pays −0.05. A pickup, a store, and a delivery are left out of that "
            "charge. A successful delivery stays the warehouse reward of 1.00, "
            "paid to the robot on the goal, and the bonus does not add another 1. "
            "These additional rewards guide the robots towards completing delivery tasks "
            "and returning unwanted shelves to storage. They are used during training only. "
            "Model evaluation uses the original environment reward to measure actual "
            "delivery performance."
        )

    with st.expander("Network settings and episode behavior"):
        st.write(f"Hidden layers · {HIDDEN}")
        st.write(
            f"Learning signal · `{LEARNING_SIGNAL}`. "
            "Each robot trains on its own warehouse reward plus its own stage bonus. "
            "The logged team reward and the evaluation score use the warehouse sum only."
        )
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
