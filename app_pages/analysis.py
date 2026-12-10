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


st.subheader("What can the robots do?")
st.write(
    "Each robot can choose one of six actions. Turning changes its direction "
    "while it stays in the same cell. A blocked forward or backward move also leaves "
    "the robot in place and earns zero warehouse reward."
)

facts = summary()
episodes, deliveries, success = st.columns(3)
episodes.metric("Random episodes", f"{int(facts['episodes'])}", border=True)
deliveries.metric("Average deliveries", f"{float(facts['mean_deliveries']):.2f}", border=True)
success.metric("Episodes with a delivery", f"{float(facts['delivery_success_rate']):.0%}", border=True)
st.caption(
    f"Seeds {int(facts['first_seed'])} to {int(facts['last_seed'])}. "
    f"Every episode runs for {int(facts['mean_episode_length'])} steps. "
    "A delivery is the only warehouse reward, so the team return equals the delivery count."
)

actions = load_csv("action_descriptions.csv")
st.dataframe(
    actions.assign(action_id=actions["action_id"].astype("string")).rename(
        columns={"action_id": "ID", "name": "Action", "effect": "Effect"}
    ),
    hide_index=True,
    width="stretch",
    column_config={"ID": st.column_config.TextColumn(width="small")},
)

st.markdown("**How often did each action outcome happen?**")
st.caption(
    "Read this chart from top to bottom, starting with the most common outcome. "
    "The bars count outcomes from individual robot actions."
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
st.altair_chart(chart, width="stretch")
