"""Show bootstrap intervals, other layouts, bias, adaptation, and the bounded loop.

The page reads files written by the analysis commands. It does not train.
"""

import pandas as pd
import streamlit as st

from analysis.auto_refine import MAX_ROUNDS, load_reports
from analysis.behaviour import load_report as load_behaviour
from analysis.bootstrap import EPISODES, REPLICATES, load_report as load_bootstrap
from analysis.conditions import RETRAIN_STEPS, load_report as load_conditions


@st.cache_data(show_spinner="Reading the reliability files", ttl=15, max_entries=4)
def _bootstrap():
    return load_bootstrap()


@st.cache_data(show_spinner="Reading the reliability files", ttl=15, max_entries=4)
def _conditions():
    return load_conditions()


@st.cache_data(show_spinner="Reading the reliability files", ttl=15, max_entries=4)
def _behaviour():
    return load_behaviour()


@st.cache_data(show_spinner="Reading the reliability files", ttl=15, max_entries=4)
def _loops():
    return load_reports()


def _missing(command):
    st.info("This check has not been saved yet.")
    st.caption("Run this from the project folder. The page reads the file it writes.")
    st.code(command, language="bash")


def _show_bootstrap(report):
    st.subheader("How stable is the average delivery count?")
    st.write(
        f"Each saved policy plays {report['episodes']} episodes. Those delivery "
        f"counts are redrawn with replacement {report['replicates']:,} times. "
        "The interval is the middle 95% of the redrawn averages."
    )
    with st.container(horizontal=True):
        for row in report["algorithms"]:
            st.metric(
                row["algorithm"],
                f"{row['mean']:.2f}",
                border=True,
                help=f"95% interval {row['low']:.2f} to {row['high']:.2f}",
            )
    frame = pd.DataFrame(
        [
            {
                "Algorithm": row["algorithm"],
                "Average deliveries": row["mean"],
                "Lower bound": row["low"],
                "Upper bound": row["high"],
                "Episodes": row["episodes"],
            }
            for row in report["algorithms"]
        ]
    )
    st.dataframe(frame, hide_index=True, width="stretch")
    with st.expander("What the interval is saying"):
        for row in report["algorithms"]:
            st.write(row["remark"])
        st.caption(report["method"])


def _show_conditions(report):
    st.subheader("Do the policies still work on a different warehouse?")
    st.write(
        "Transfer keeps the weights trained on the tiny warehouse. "
        "Retrain starts a new table on that layout and does not read those weights."
    )
    for note in report["remarks"]:
        st.write(note)
    st.markdown("**Transfer**")
    _condition_table(report["transfer"])
    st.markdown("**Retrain**")
    st.caption(
        f"Q-learning and SARSA are trained from scratch for {RETRAIN_STEPS:,} steps, "
        "using the step size and exploration from the selected trial. "
        "REINFORCE and PPO stay in the transfer test only. Their networks were built "
        "for two robots, so a wider network would be a different model."
    )
    _condition_table(report["retrain"])
    with st.expander("Why each row was scored or skipped"):
        for row in report["transfer"] + report["retrain"]:
            label = f"{row['experiment'].title()} · {row['algorithm']} · {row['env_id']}"
            st.markdown(f"**{label}**")
            st.write(row["reason"])


def _condition_table(rows):
    if not rows:
        st.caption("No rows saved for this experiment.")
        return
    shown = pd.DataFrame(
        [
            {
                "Algorithm": row["algorithm"],
                "Warehouse": row["env_id"],
                "Scored": "Yes" if row.get("scored") else "No",
                "Average deliveries": None if not row.get("scored") else row["deliveries_mean"],
                "Episodes with a delivery": None if not row.get("scored") else row["success_rate"],
            }
            for row in rows
        ]
    )
    st.dataframe(
        shown,
        hide_index=True,
        width="stretch",
        column_config={
            "Average deliveries": st.column_config.NumberColumn(format="%.2f"),
            "Episodes with a delivery": st.column_config.NumberColumn(format="percent"),
        },
    )


def _show_bias(report):
    st.subheader("Does one robot or one part of the warehouse do worse?")
    choice = st.selectbox(
        "Algorithm",
        [row["algorithm"] for row in report["algorithms"]],
        key="reliability_bias_algorithm",
    )
    row = next(item for item in report["algorithms"] if item["algorithm"] == choice)
    st.caption(
        f"These figures use the {report['episodes']} evaluation episodes "
        f"of trial {row['trial']}, training seed {row['run_seed']}."
    )
    with st.container(horizontal=True):
        for robot in row["robots"]:
            st.metric(robot["robot"], f"{robot['average_deliveries']:.2f}", help="Average deliveries", border=True)
        st.metric("Failed pickups", f"{row['failed_pickups']}", border=True)
        st.metric("Wasted toggles", f"{row['wasted_toggles']}", border=True)
    left, right = st.columns(2)
    with left:
        st.markdown("**Deliveries by shelf region**")
        st.dataframe(pd.DataFrame(row["regions"]), hide_index=True, width="stretch")
    with right:
        st.markdown("**Deliveries by requested shelf**")
        st.dataframe(pd.DataFrame(row["shelves"]), hide_index=True, width="stretch")
    for note in row["remarks"]:
        if "Toggle was used" in note or "average deliveries were" in note or "delivered more" in note or "No robot" in note or "same amount" in note:
            st.write(note)


def _show_adaptation(report):
    st.subheader("What happens after the request changes?")
    st.write(
        "A new request is issued only when a delivery replaces a shelf. "
        "Steps from that change to the next delivery are the adaptation time. "
        "Each row is that algorithm's best tuned checkpoint."
    )
    frame = pd.DataFrame(
        [
            {
                "Algorithm": row["algorithm"],
                "Deliveries before the change": row["adaptation"]["deliveries_before_change_mean"],
                "Deliveries after the change": row["adaptation"]["deliveries_after_change_mean"],
                "Queue changes": row["adaptation"]["changes"],
                "Steps to the next delivery": row["adaptation"]["mean_steps_to_next_delivery"],
            }
            for row in report["algorithms"]
        ]
    )
    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        column_config={
            "Deliveries before the change": st.column_config.NumberColumn(format="%.2f"),
            "Deliveries after the change": st.column_config.NumberColumn(format="%.2f"),
            "Steps to the next delivery": st.column_config.NumberColumn(format="%.1f"),
        },
    )
    with st.expander("How to read a row with no queue change"):
        for row in report["algorithms"]:
            for note in row["remarks"]:
                if "queue" in note.lower() or "steps from a change" in note.lower():
                    st.write(f"**{row['algorithm']}.** {note}")


_PROBLEM_LABEL = {
    "no_delivery": "No delivery",
    "blocked_forward": "Blocked forwards",
}


def _show_loop(reports):
    st.subheader("Can training, scoring, and a settings change run as one loop?")
    st.write(
        f"The loop trains at most {MAX_ROUNDS} times. The first round uses the "
        "selected tuned settings. It stops earlier when a new round does not "
        "raise the validation mean. The best round is the one that is kept."
    )
    for report in reports:
        with st.container(border=True):
            st.markdown(f"**{report['algorithm']}**")
            st.write(report["remark"])
            frame = pd.DataFrame(
                [
                    {
                        "Round": row["round"],
                        "Trial": row["trial"],
                        "Validation reward": row["team_return_mean"],
                        "Average deliveries": row["deliveries_mean"],
                        "Blocked forward rate": row["blocked_forward_rate"],
                        "Problems": ", ".join(_PROBLEM_LABEL.get(name, name) for name in row["problems"]) or "None",
                    }
                    for row in report["rounds"]
                ]
            )
            st.dataframe(
                frame,
                hide_index=True,
                width="stretch",
                column_config={
                    "Validation reward": st.column_config.NumberColumn(format="%.2f"),
                    "Average deliveries": st.column_config.NumberColumn(format="%.2f"),
                    "Blocked forward rate": st.column_config.NumberColumn(format="percent"),
                },
            )


with st.container(border=True):
    st.markdown("**Check reliability beyond the single held-out average**")
    st.write(
        "These checks use each algorithm's best tuned checkpoint: the training "
        "seed with the highest validation return inside the selected trial. "
        "They add a confidence interval, other warehouse layouts, "
        "a robot and shelf comparison, a request-change timer, and a training "
        "loop that starts from those tuned settings and is not allowed to "
        "run without a limit."
    )

section = st.segmented_control(
    "Which check?",
    ["Bootstrap", "Other warehouses", "Bias", "Adaptation", "Automated loop"],
    default="Bootstrap",
    key="reliability_section",
    required=True,
    width="stretch",
)

if section == "Bootstrap":
    report = _bootstrap()
    if report is None:
        _missing("python -m analysis.bootstrap")
    else:
        _show_bootstrap(report)
elif section == "Other warehouses":
    report = _conditions()
    if report is None:
        _missing("python -m analysis.conditions")
    else:
        _show_conditions(report)
elif section == "Bias":
    report = _behaviour()
    if report is None:
        _missing("python -m analysis.behaviour")
    else:
        _show_bias(report)
elif section == "Adaptation":
    report = _behaviour()
    if report is None:
        _missing("python -m analysis.behaviour")
    else:
        _show_adaptation(report)
else:
    reports = _loops()
    if not reports:
        _missing("python -m analysis.auto_refine --algorithm qlearning")
    else:
        _show_loop(reports)

with st.expander("Where the episode seeds come from"):
    st.write(
        f"Bootstrap uses {EPISODES} episodes starting at seed 3,000,000, "
        f"redrawn {REPLICATES:,} times. Each algorithm plays its tuned checkpoint."
    )
    st.write(
        "Bias and adaptation use the evaluation seeds starting at 10,000,000, "
        "played by those same tuned checkpoints."
    )
    st.write(
        "Transfer episodes start at 6,000,000 and use the tuned weights. "
        "A retrained table uses the tuned step size and exploration, trains from "
        "seed 4,000,000, and is scored from seed 5,000,000. The automated loop "
        "starts from the selected trial and that trial's best training seed, "
        "then scores the validation seeds starting at 2,000,000."
    )
