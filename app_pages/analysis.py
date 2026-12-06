import altair as alt
import streamlit as st

from app_pages.data import action_outcomes, load_csv, results_ready, summary


# Explain the warehouse task and why this page is useful.
with st.container(border=True):
    st.subheader("Start here: What are the robots trying to do?")
    st.write(
        "Two robots share a warehouse. Their goal is to pick up requested shelves "
        "and bring them to a delivery dock."
    )
    st.write(
        "Explore what the robots can see, what actions they can take, and how "
        "often they deliver a shelf when they choose actions at random."
    )
    st.page_link(
        "app_pages/warehouse.py",
        label="Watch the warehouse simulation",
        icon=":material/warehouse:",
    )


# Show how to generate the data if the analysis files are missing.
if not results_ready():
    st.warning("The analysis files are missing from `results/eda`.")
    st.caption("Run this command from the project folder to generate them.")
    st.code("python -m eda.warehouse_eda", language="bash")
    st.stop()


section = st.segmented_control(
    "What would you like to explore?",
    ["Overview", "Observations", "Actions"],
    default="Overview",
    key="analysis_section",
    required=True,
    width="stretch",
)


if section == "Overview":
    st.subheader("How often did the robots deliver a shelf by chance?")

    baseline = load_csv("random_baseline.csv")
    total_runs = len(baseline)

    if total_runs == 0:
        st.warning("The random baseline file contains no runs.")
        st.stop()

    # A positive team reward indicates at least one delivery in this baseline.
    delivered_runs = int(baseline["reward"].gt(0).sum())
    no_delivery_runs = total_runs - delivered_runs
    success_rate = delivered_runs / total_runs

    st.info(
        f"**{delivered_runs} out of {total_runs} runs had at least one delivery "
        f"({success_rate:.0%}).**"
    )
    st.caption(
        "One run is one complete warehouse simulation involving both robots. "
        "The robots chose their actions at random in every run."
    )

    # Group the runs so visitors can compare both outcomes directly.
    delivery_labels = ["At least one delivery", "No delivery"]
    delivery_data = alt.Data(
        values=[
            {"outcome": delivery_labels[0], "runs": delivered_runs},
            {"outcome": delivery_labels[1], "runs": no_delivery_runs},
        ]
    )

    delivery_chart = alt.Chart(delivery_data).encode(
        y=alt.Y("outcome:N", title=None, sort=delivery_labels),
        x=alt.X(
            "runs:Q",
            title="Number of runs",
            scale=alt.Scale(domain=[0, total_runs * 1.12], nice=False),
            axis=alt.Axis(format="d", tickMinStep=1),
        ),
    )

    bars = delivery_chart.mark_bar(size=26).encode(
        color=alt.Color(
            "outcome:N",
            scale=alt.Scale(
                domain=delivery_labels,
                range=["#167D72", "#B4BDC9"],
            ),
            legend=None,
        ),
        tooltip=[
            alt.Tooltip("outcome:N", title="Result"),
            alt.Tooltip("runs:Q", title="Number of runs", format=",d"),
        ],
    )

    # Print the exact count at the end of each bar.
    bar_labels = delivery_chart.mark_text(
        align="left",
        dx=6,
        fontWeight="bold",
    ).encode(text=alt.Text("runs:Q", format=",d"))

    st.altair_chart((bars + bar_labels).properties(height=120), width="stretch")
    st.caption(
        "Each run is counted once. The delivery group includes every run "
        "where either robot successfully delivered one or more shelves."
    )

    st.markdown(
        "**Why this matters:** This is the random baseline. It gives you a "
        "starting point for comparing trained robots under the same test conditions."
    )

    # Show the combined reward of both robots in each individual run.
    with st.expander("See both robots' combined reward in each run"):
        st.caption(
            "Each bar shows the points Robot 1 and Robot 2 earned together "
            "in one run. Hover over a bar to see each robot's points separately. "
            "Runs with zero points have no visible bar."
        )

        returns = (
            alt.Chart(baseline)
            .mark_bar(color="#167D72")
            .encode(
                x=alt.X("episode:Q", title="Run number"),
                y=alt.Y("reward:Q", title="Combined reward"),
                tooltip=[
                    alt.Tooltip("episode:Q", title="Run number"),
                    alt.Tooltip("seed:Q", title="Seed"),
                    alt.Tooltip("reward:Q", title="Combined reward"),
                    alt.Tooltip("robot_1_reward:Q", title="Robot 1 reward"),
                    alt.Tooltip("robot_2_reward:Q", title="Robot 2 reward"),
                ],
            )
            .properties(height=240)
        )
        st.altair_chart(returns, width="stretch")

    with st.expander("See reward rules and detailed statistics"):
        stats = summary()

        # Compare the average reward of each robot across all runs.
        st.markdown("**Average reward per run by robot**")
        st.caption(
            "Each bar shows one robot's average points across all random runs, "
            "including runs where it earned zero."
        )

        robot_1_average = float(stats["mean_robot_1_reward"])
        robot_2_average = float(stats["mean_robot_2_reward"])
        robot_rewards = alt.Data(
            values=[
                {"robot": "Robot 1", "reward": robot_1_average},
                {"robot": "Robot 2", "reward": robot_2_average},
            ]
        )

        # Leave room above the tallest bar for its value label.
        chart_top = max(robot_1_average, robot_2_average, 0.01) * 1.25
        reward_chart = alt.Chart(robot_rewards).encode(
            x=alt.X("robot:N", title=None, sort=["Robot 1", "Robot 2"]),
            y=alt.Y(
                "reward:Q",
                title="Average points per run",
                scale=alt.Scale(domain=[0, chart_top], nice=False),
            ),
        )

        reward_bars = reward_chart.mark_bar(size=55, color="#167D72").encode(
            tooltip=[
                alt.Tooltip("robot:N", title="Robot"),
                alt.Tooltip("reward:Q", title="Average points per run", format=".3f"),
            ]
        )

        reward_labels = reward_chart.mark_text(
            dy=-8,
            fontWeight="bold",
        ).encode(text=alt.Text("reward:Q", format=".3f"))

        st.altair_chart(
            (reward_bars + reward_labels).properties(height=200),
            width="stretch",
        )

        # Keep the reward rules and written statistics below the chart.
        st.markdown("**How rewards work**")
        st.write(
            "A successful delivery gives one reward point to the robot "
            "that made it. The run continues after a delivery."
        )

        st.markdown("**Detailed statistics**")
        st.write(f"Average team reward per run: **{stats['mean_reward']:.2f}**")
        st.write(f"Median team reward: **{stats['median_reward']:.0f}**")
        st.write(
            f"Sample standard deviation of team reward: "
            f"**{stats['std_reward_sample']:.3f}**"
        )
        st.write(
            f"Average reward per run for Robot 1: **{robot_1_average:.3f}**. "
            f"For Robot 2: **{robot_2_average:.3f}**."
        )
        st.write(f"Average steps per run: **{stats['mean_episode_length']:.0f}**")
        st.write(
            f"Steps that earned a positive reward: "
            f"**{stats['positive_reward_steps']:,.0f} out of "
            f"{stats['total_steps']:,.0f}**."
        )
        st.caption(
            "Environment: rware-tiny-2ag-v2 with its original reward rules. "
            "At step 500, it reports `terminated=True` and `truncated=False`."
        )


elif section == "Observations":
    st.subheader("What information does each robot receive?")
    st.write(
        "Before choosing an action, each robot receives 71 values about itself "
        "and its surroundings. These include its position, the direction it "
        "faces, and whether nearby shelves are requested."
    )

    components = load_csv("observation_components.csv")
    self_features = components.loc[
        components["group"] == "self", ["index", "component", "meaning"]
    ]

    st.markdown("**Information about the robot itself**")
    st.dataframe(
        self_features.rename(
            columns={"index": "Index", "component": "Field", "meaning": "Meaning"}
        ),
        hide_index=True,
        width="stretch",
    )

    with st.expander("See the sensor details and observed value ranges"):
        ranges = load_csv("observation_ranges.csv")
        self_ranges = ranges.loc[ranges["index"] <= 7].copy()
        self_ranges["component"] = self_features["component"].to_numpy()

        st.dataframe(
            self_ranges.rename(
                columns={
                    "index": "Index",
                    "component": "Field",
                    "observed_min": "Observed minimum",
                    "observed_max": "Observed maximum",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Indexes 8 to 70 describe a 3 × 3 sensor area. Each cell uses "
            "7 values for robot presence, four direction flags, shelf presence, "
            "and whether the shelf is requested. Empty cells still encode "
            "the facing-up direction. The values are integers stored as "
            "`float32`. The declared bounds are infinite."
        )


elif section == "Actions":
    st.subheader("What can the robots do?")
    st.write(
        "Each robot can choose one of five actions. Turning changes its direction "
        "while it stays in the same cell. A blocked forward move also leaves "
        "the robot in place and earns zero reward."
    )

    actions = load_csv("action_descriptions.csv")
    st.dataframe(
        actions.rename(columns={"action_id": "ID", "name": "Action", "effect": "Effect"}),
        hide_index=True,
        width="stretch",
    )

    st.markdown("**How often did each action outcome happen?**")
    st.caption(
        "Read this chart from top to bottom, starting with the most common outcome. "
        "The bars count outcomes from individual robot actions."
    )

    outcomes = action_outcomes()
    chart = (
        alt.Chart(outcomes)
        .mark_bar(color="#167D72")
        .encode(
            y=alt.Y("label:N", sort="-x", title="Outcome"),
            x=alt.X(
                "count:Q",
                title="Number of robot actions",
                axis=alt.Axis(format=","),
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Outcome"),
                alt.Tooltip("count:Q", title="Number of robot actions", format=",d"),
            ],
        )
        .properties(height=360)
    )
    st.altair_chart(chart, width="stretch")