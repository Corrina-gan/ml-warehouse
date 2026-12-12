"""Random-policy baseline: what each action does, and how often each outcome occurred.

The summary and the outcome chart read saved tables in results/eda. This page
does not re-run those episodes.
"""
import altair as alt
import streamlit as st

from app_pages.data import action_outcomes, load_csv, results_ready, summary


ACTION_EFFECTS = {
    "NOOP": "Remain in the current position",
    "FORWARD": "Move one cell forward in the direction the robot is facing",
    "BACKWARD": "Move one cell opposite the direction the robot is facing",
    "LEFT": "Rotate 90 degrees to the left",
    "RIGHT": "Rotate 90 degrees to the right",
    "TOGGLE_LOAD": "Pick up or drop a shelf, depending on the robot’s current status",
}


# Explain the warehouse task and why this page is useful.
with st.container(key="dashboard_panel_warehouse", border=True):
    st.subheader("The warehouse task")
    st.write(
        "Two robots share a warehouse. They must repeatedly collect requested shelves, "
        "transport them to a workstation, and return the shelves to storage."
    )
    st.write(
        "Each robot chooses one of six actions, including a step backward. "
        "This page shows what those actions do, and how often each outcome "
        "happened when the robots acted at random on the current warehouse."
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


facts = summary()
st.subheader("Random-policy baseline")
episodes, deliveries, success = st.columns(3)
episodes.metric("Random episodes", f"{int(facts['episodes'])}", border=True)
deliveries.metric("Average deliveries", f"{float(facts['mean_deliveries']):.2f}", border=True)
success.metric("Episodes with a delivery", f"{float(facts['delivery_success_rate']):.0%}", border=True)
st.caption(
    f"Seeds {int(facts['first_seed'])} to {int(facts['last_seed'])}. "
    f"Every episode runs for {int(facts['mean_episode_length'])} steps. "
    "A delivery is the only warehouse reward, so the team return equals the delivery count. "
    "Extra rewards guide the robots towards completing a delivery and returning an unwanted "
    "shelf to storage. They are used during training only. Model evaluation uses the original "
    "environment reward to measure actual delivery performance."
)

with st.container(key="dashboard_panel_actions", border=True):
    st.subheader("Robot actions")
    st.caption("Turning changes direction in place. Blocked moves leave the robot in the same cell.")
    actions = load_csv("action_descriptions.csv")
    st.dataframe(
        actions.assign(
            action_id=actions["action_id"].astype("string"),
            effect=actions["name"].map(ACTION_EFFECTS).fillna(actions["effect"]),
        ).rename(
            columns={"action_id": "ID", "name": "Action", "effect": "Effect"}
        ),
        hide_index=True,
        width="stretch",
        column_config={"ID": st.column_config.TextColumn(width="small")},
    )

outcomes = action_outcomes()
chart = (
    alt.Chart(outcomes)
    .mark_bar(color="#3D81B4")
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
with st.container(key="dashboard_panel_outcomes", border=True):
    st.subheader("Action outcomes")
    st.caption("Counts are taken from individual robot actions across the random-policy episodes.")
    st.altair_chart(chart, width="stretch")
