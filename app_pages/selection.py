"""Present the model shortlist and the evidence from saved warehouse runs."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from analysis.selection import build_selection


ENSEMBLE = Path(__file__).resolve().parents[1] / "results" / "ensemble"


@st.cache_data(show_spinner="Reading the saved runs", max_entries=2)
def _selection():
    return build_selection()


def _show_shortlist(report):
    names = report["shortlist"]
    overview = report["summary"]

    st.subheader("Which algorithms should be refined next?")
    if names:
        with st.container(border=True):
            st.markdown("**Recommended order for refinement**")
            for rank, name in enumerate(names, start=1):
                st.write(f"{rank}. **{name}**")
    elif overview.empty:
        st.info("The shortlist will appear when there are saved runs to compare.")
    else:
        st.info("No algorithm met the shortlist criteria in the saved runs.")

    if not overview.empty:
        best = float(overview["Greedy team return"].max())
        if best > 0:
            st.write(
                f"The highest average team reward on the test runs was **{best:.2f}**. "
                "Algorithms are ranked by their test score first."
            )
        else:
            st.write(
                "None of the saved policies earned a positive average test reward. "
                "The shortlist uses training evidence to decide which algorithms to improve next."
            )

    with st.expander("Why these algorithms were selected"):
        st.markdown(
            "The main score is **greedy team return**. It means the average total "
            "reward from both robots on separate test runs, where they use "
            "their learned action choices."
        )
        st.markdown(
            "With a positive top score, algorithms are ordered by test reward, "
            "then by training deliveries, then by whether their action values can be read. "
            "With no positive top score, an algorithm qualifies only if it found a delivery "
            "in every available training run. Those candidates are ordered by "
            "training deliveries, with readable action values used to break ties."
        )
        for remark in report["remarks"]:
            st.write(remark)


def _show_evidence(report):
    st.subheader("How did the algorithms perform across training runs?")
    overview = report["summary"]
    if overview.empty:
        st.info("There are no saved runs to compare yet.")
    else:
        shown = overview[
            [
                "Algorithm", "Greedy team return", "Training deliveries",
                "Seeds with a training delivery", "Mean blocked forward rate",
                "Blocked forward spread",
            ]
        ].copy()
        shown = shown.rename(columns={
            "Greedy team return": "Average test reward",
            "Seeds with a training delivery": "Training runs with a delivery",
            "Mean blocked forward rate": "Blocked forward moves",
            "Blocked forward spread": "Blocked rate spread",
        })
        shown["Average test reward"] = shown["Average test reward"].map("{:.2f}".format)
        for column in ["Blocked forward moves", "Blocked rate spread"]:
            shown[column] = shown[column].map("{:.0%}".format)

        st.caption(
            "Average test reward is the main score. Training deliveries count "
            "episodes or rollouts that earned a team reward during exploration."
        )
        st.dataframe(shown, hide_index=True, width="stretch")

        with st.expander("See scores for each training seed"):
            st.caption(
                "A training seed identifies a separate run. Blocked rate spread "
                "is the gap between the highest and lowest blocked-forward rates across seeds."
            )
            detail = report["per_seed"][
                [
                    "Algorithm", "Run seed", "Training deliveries", "Training reward sum",
                    "Greedy team return", "Blocked forward rate", "Final entropy", "Final epsilon",
                ]
            ]
            st.dataframe(detail, hide_index=True, width="stretch")

    with st.expander("What problems appeared in the saved runs?"):
        errors = report["errors"]
        if errors.empty:
            st.info("The saved files did not match any of the listed problems.")
        else:
            st.caption(
                "These checks use the saved training and test logs. A blocked "
                "forward move earns zero reward, so checking the action logs "
                "helps explain results that have similar reward scores."
            )
            st.dataframe(errors, hide_index=True, width="stretch")

    with st.expander("How do the four algorithms learn?"):
        st.caption(
            "Q-learning and SARSA learn action values in a table. "
            "REINFORCE learns an action policy from episode rewards. "
            "PPO learns an action policy and estimates the value of its observations."
        )
        st.dataframe(report["approaches"], hide_index=True, width="stretch")


def _show_combined_policy():
    st.subheader("How well did the voting policy perform?")
    st.write(
        "The saved policies each suggest an action for a robot. "
        "The combined policy follows the majority. If all three choices differ, "
        "it uses the action with the lowest ID."
    )

    comparison = ENSEMBLE / "comparison.csv"
    summary_path = ENSEMBLE / "summary.json"
    if not comparison.is_file() or not summary_path.is_file():
        st.info("No saved evaluation for the combined policy is available yet.")
        st.caption("To generate it, run this command from the project folder.")
        st.code("python -m analysis.ensemble", language="bash")
        return

    scores = pd.read_csv(comparison)
    metadata = json.loads(summary_path.read_text(encoding="utf-8"))
    if scores.empty:
        st.info("The saved combined-policy evaluation contains no runs.")
        return

    mean_return = float(scores["team_return_mean"].mean())
    mean_success = float(scores["success_rate"].mean())
    mean_disagreement = float(scores["disagreement_rate"].mean())
    majority_rate = float(scores["majority_rate"].mean())
    split_rate = float(scores["split_rate"].mean())

    reward, delivery = st.columns(2)
    reward.metric("Average team reward", f"{mean_return:.2f}", border=True)
    delivery.metric("Test runs with a delivery", f"{mean_success:.0%}", border=True)

    st.caption(
        f"The saved policies disagreed on {mean_disagreement:.0%} of robot decisions. "
        f"Two policies agreed against one on {majority_rate:.0%}, "
        f"and all three chose different actions on {split_rate:.0%}."
    )

    with st.expander("See voting results for each seed"):
        st.caption(metadata["combination"])
        columns = {
            "seed": "Run seed",
            "team_return_mean": "Team return",
            "success_rate": "Success rate",
            "blocked_forward_rate": "Blocked forward rate",
            "disagreement_rate": "Disagreement",
            "majority_rate": "2–1 majority",
            "split_rate": "Three-way split",
        }
        shown = scores[list(columns)].rename(columns=columns)
        for label in list(columns.values())[2:]:
            shown[label] = shown[label].map("{:.0%}".format)
        st.dataframe(
            shown,
            hide_index=True,
            width="stretch",
            column_config={
                "Team return": st.column_config.NumberColumn(format="%.2f"),
            },
        )


with st.container(border=True):
    st.markdown("**Choose which warehouse algorithms to improve next**")
    st.write(
        "This page explains which algorithms made the shortlist and why. "
        "It uses saved training and test results from the same 100,000-step "
        "training budget per run."
    )
    st.page_link(
        "app_pages/results.py",
        label="View the performance charts in Results and comparison",
        icon=":material/leaderboard:",
    )

report = _selection()
section = st.segmented_control(
    "What would you like to see?",
    ["Shortlist", "Supporting evidence", "Combined policy"],
    default="Shortlist",
    required=True,
    key="selection_view",
    width="stretch",
)

if section == "Shortlist":
    _show_shortlist(report)
elif section == "Supporting evidence":
    _show_evidence(report)
else:
    _show_combined_policy()

with st.expander("Which saved runs does this page use?"):
    st.caption(
        "This page compares Q-learning, SARSA, REINFORCE and PPO in the same "
        "warehouse. Where a finished retrain is available, its saved results "
        "replace the corresponding original run. The page reads those results "
        "when opened. The combined policy uses the same held-out evaluation seeds."
    )
