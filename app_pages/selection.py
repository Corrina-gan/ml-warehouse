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
                f"The highest average team reward on the default test runs was **{best:.2f}**. "
                "The two names above are the recommended order for further refinement. "
                "The saved hyperparameter search already covers all four algorithms."
            )
        else:
            st.write(
                "None of the saved policies earned a positive average test reward. "
                "The two names above still follow the full shortlist ranking. "
                "The saved hyperparameter search already covers all four algorithms."
            )

    with st.expander("Why these algorithms were selected"):
        st.markdown(
            "The shortlist keeps the **top two** baselines. "
            "They are ranked on team return, success rate, and deliveries, "
            "on how much those returns vary across seeds, on the greedy return "
            "between 20,000 and 50,000 steps, on whether the algorithm stores a "
            "Q-table, and on deliveries when the saved policy is played on "
            "another warehouse layout."
        )
        st.markdown(
            "The default tuning command searches Q-learning, SARSA, REINFORCE, and PPO. "
            "Passing `shortlist` searches only these two. "
            "Naming one algorithm tunes only that algorithm."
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


CURRENT_VOTE = ("Q-learning", "SARSA", "REINFORCE", "PPO")


def _show_combined_policy():
    st.subheader("How well did the voting policy perform?")
    st.write(
        "Q-learning, SARSA, REINFORCE, and PPO each suggest an action. "
        "The combined policy follows the action with the most votes. "
        "A tie uses the lowest action id. "
        "The vote reads the 100,000-step policies in `results/official` and "
        "scores them on the same held-out episodes as the default runs. "
        "It does not train, and it does not use the tuned checkpoints."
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

    members = tuple(metadata.get("members") or ())
    if members != CURRENT_VOTE:
        detail = metadata.get("combination") or "The saved file is an older vote."
        st.warning(
            "This saved score is not the current four-policy vote. "
            f"{detail} Run the command below from the project folder to replace it."
        )
        st.code("python -m analysis.ensemble", language="bash")

    mean_return = float(scores["team_return_mean"].mean())
    mean_success = float(scores["success_rate"].mean())
    mean_disagreement = float(scores["disagreement_rate"].mean())
    majority_rate = float(scores["majority_rate"].mean())
    split_rate = float(scores["split_rate"].mean())

    with st.container(horizontal=True):
        st.metric("Average team reward", f"{mean_return:.2f}", border=True)
        st.metric("Test runs with a delivery", f"{mean_success:.0%}", border=True)

    st.caption(
        f"The policies in this vote disagreed on {mean_disagreement:.0%} of robot decisions. "
        f"At least two agreed, but not every policy, on {majority_rate:.0%}. "
        f"No two policies chose the same action on {split_rate:.0%}."
    )

    with st.expander("See voting results for each seed"):
        st.caption(metadata["combination"])
        columns = {
            "seed": "Run seed",
            "team_return_mean": "Team return",
            "success_rate": "Success rate",
            "blocked_forward_rate": "Blocked forward rate",
            "disagreement_rate": "Disagreement",
            "majority_rate": "Partial agreement",
            "split_rate": "No shared action",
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
        "This page ranks the default 100,000-step runs and explains the shortlist. "
        "The hyperparameter search trained all four algorithms on that same budget. "
        "The warehouse simulation plays each algorithm's best tuned checkpoint."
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
        "This page compares the default 100,000-step runs in results/official. "
        "The combined policy votes those four policies on the held-out evaluation seeds. "
        "The warehouse simulation plays the best tuned checkpoint for each algorithm "
        "from results/tuning."
    )
