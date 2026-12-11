"""Show validation trials and held-out scores for saved tuning runs."""




from math import isfinite

import altair as alt
import pandas as pd
import streamlit as st




from analysis.tune import FINAL_EVAL_SEEDS, PROJECT_ROOT, VALIDATION_SEEDS, load_tuning, tuned_winner
from app_pages.validation_data import load_validation_comparison
from environment.config import SEEDS, TUNE_ENV_STEPS




RESULTS_FOLDER = "results/tuning"
ALGORITHM_ORDER = ("qlearning", "sarsa", "reinforce", "ppo")
TRIAL_LABELS = {
    "trial": "Trial",
    "team_return_mean": "Average validation reward",
    "reward_change": "Reward change vs. trial 0",
    "team_return_std": "Validation SD across seed means",
    "success_rate": "Success rate",
    "deliveries_mean": "Average deliveries",
    "blocked_forward_rate": "Blocked forward rate",
}
DETAIL_LABELS = {
    **TRIAL_LABELS,
    "seed_0": "Seed 0",
    "seed_1": "Seed 1",
    "seed_2": "Seed 2",
    "training_reward_sum": "Total training reward",
    "training_deliveries": "Training log entries with a delivery",
    "alpha": "Step size",
    "gamma": "Discount",
    "epsilon_start": "Starting epsilon",
    "epsilon_min": "Epsilon floor",
    "epsilon_schedule": "Epsilon schedule",
    "learning_rate": "Learning rate",
    "entropy_coef_start": "Starting entropy coefficient",
    "entropy_coef_end": "Final entropy coefficient",
    "hidden": "Network size",
    "baseline_rate": "Baseline rate",
    "rollout_steps": "Rollout steps",
    "minibatch_size": "Minibatch size",
    "epochs": "Epochs",
    "clip_eps": "Clip range",
    "forward_bias": "Forward bias",
}
PERCENT_COLUMNS = ("Success rate", "Blocked forward rate")
SCORE_COLUMNS = (
    "Average validation reward", "Reward change vs. trial 0", "Validation SD across seed means",
    "Average deliveries", "Total training reward", "Mean held-out reward", "Test SD across seed means",
)








@st.cache_data(show_spinner="Reading the tuning logs", ttl=15, max_entries=2)
def _tuning(folder):
    return load_tuning(PROJECT_ROOT / folder)








def _table(frame, highlight=None):
    display = frame
    if highlight is not None:
        display = frame.style.apply(
            lambda row: ["background-color: #DCF2E1; color: #174D36" if highlight.loc[row.name] else ""] * len(row),
            axis=1,
        )
    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        column_config={
            **{
                column: st.column_config.NumberColumn(column, format="percent")
                for column in PERCENT_COLUMNS if column in frame
            },
            **{
                column: st.column_config.NumberColumn(column, format="%.3f")
                for column in SCORE_COLUMNS if column in frame
            },
        },
    )








def _trial_table(frame, labels):
    columns = [column for column in labels if column in frame]
    return frame[["Selected", *columns]].rename(columns=labels)




def _trial_chart(frame, settings_labels, algorithm_key):
    required = ["trial", "team_return_mean"]
    if not set(required).issubset(frame):
        st.info("Trial numbers and validation rewards are needed to draw the chart.")
        return


    scored = frame.dropna(subset=required).sort_values("trial")
    if scored.empty:
        st.info("No trials have a saved validation reward to plot.")
        return


    scored = scored.assign(
        Highlight=scored["Selected"].map({True: "Selected trial", False: "Other trial"})
    )
    if not scored["Selected"].any():
        highest = scored["team_return_mean"].idxmax()
        scored.loc[highest, "Highlight"] = "Highest available reward"


    base = alt.Chart(scored).encode(
        x=alt.X("trial:O", title="Trial", sort="ascending", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("team_return_mean:Q", title="Average validation reward"),
        tooltip=[
            alt.Tooltip("trial:O", title="Trial"),
            alt.Tooltip("team_return_mean:Q", title="Average validation reward", format=".4f"),
            alt.Tooltip("Highlight:N", title="Result"),
            *[alt.Tooltip(column, type="nominal", title=label) for column, label in settings_labels.items()],
        ],
    )
    statuses = ["Selected trial", "Highest available reward", "Other trial"]
    pick = alt.selection_point(name="trial_pick", fields=["trial"], toggle=False)
    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.Color(
            "Highlight:N",
            scale=alt.Scale(domain=statuses, range=["#6FBD62", "#6FBD62", "#FADB36"]),
            legend=alt.Legend(title=None, orient="top", values=[
                status for status in statuses if status in set(scored["Highlight"])
            ]),
        )
    ).add_params(pick)
    labels = base.mark_text(dy=-8, fontSize=13).encode(text=alt.Text("team_return_mean:Q", format=".3~f"))
    baseline = (
        alt.Chart(scored.loc[scored["trial"].eq(0)])
        .mark_rule(color="#866B24", strokeDash=[4, 4])
        .encode(y="team_return_mean:Q")
    )
    event = st.altair_chart(
        (bars + baseline + labels).properties(height=310),
        width="stretch",
        key=f"tuning_chart_{algorithm_key}",
        on_select="rerun",
        selection_mode="trial_pick",
    )
    selected = event.selection.get("trial_pick", [])
    return selected[0].get("trial") if selected else None








def _before_after_chart(report):
    default_label = "Trial 0 configuration"
    tuned_label = "Tuned configuration"
    configurations = [default_label, tuned_label]
    comparisons = []
    missing = []
    for item in report:
        baseline = next(
            (
                trial for trial in item["trials"]
                if pd.to_numeric(trial.get("trial"), errors="coerce") == 0
            ),
            {},
        )
        default = pd.to_numeric(baseline.get("team_return_mean"), errors="coerce")
        tuned = pd.to_numeric((item["best"] or {}).get("team_return_mean"), errors="coerce")
        if isfinite(default) and isfinite(tuned):
            comparisons.append({"Algorithm": item["name"], default_label: default, tuned_label: tuned})
        else:
            missing.append(item["name"])

    if not comparisons:
        st.info("The chart needs saved validation rewards for Trial 0 and a selected configuration.")
        return

    scores = pd.DataFrame(comparisons)
    chart_data = scores.melt(
        id_vars="Algorithm", var_name="Configuration", value_name="Reward"
    )
    base = alt.Chart(chart_data).encode(
        x=alt.X(
            "Algorithm:N", title="Reinforcement learning algorithm",
            sort=scores["Algorithm"].tolist(), axis=alt.Axis(labelAngle=0),
        ),
        xOffset=alt.XOffset("Configuration:N", sort=configurations),
        y=alt.Y("Reward:Q", title="Average validation reward", scale=alt.Scale(zero=True)),
        tooltip=[
            "Algorithm:N",
            "Configuration:N",
            alt.Tooltip("Reward:Q", title="Average validation reward", format=".2f"),
        ],
    )
    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.Color(
            "Configuration:N",
            scale=alt.Scale(domain=configurations, range=["#E0F2F4", "#BAD6DA"]),
            legend=alt.Legend(title=None, orient="top", symbolType="circle"),
        )
    )
    labels = base.mark_text(baseline="bottom", dy=-5).encode(
        text=alt.Text("Reward:Q", format=".2f"),
    )
    st.caption("Trial 0 and the selected configuration are compared on the same validation episodes.")
    st.altair_chart((bars + labels).properties(height=340), width="stretch")

    changes = scores[tuned_label] - scores[default_label]
    improvement, improved = st.columns(2, border=True)
    largest_gain = changes.max()
    if largest_gain > 0:
        leaders = scores.loc[changes.eq(largest_gain), "Algorithm"]
        improvement.metric(
            "Largest improvement",
            ", ".join(leaders),
            delta=f"{largest_gain:+.2f} average validation reward",
        )
    else:
        improvement.metric("Largest improvement", "No improvement")
    improved.metric("Algorithms improved", f"{changes.gt(0).sum()} of {len(scores)}")
    if missing:
        st.caption("Missing a saved default or selected validation reward for " + ", ".join(missing) + ".")


def _command(item, stage, folder):
    return f"python -m analysis.tune --algorithm {item['key']} --stage {stage} --output {folder}"








def _default_vs_tuned():
    st.subheader("Default baseline vs. selected tuned configuration")
    st.caption(
        f"Mean deliveries per episode on the same {len(VALIDATION_SEEDS)} validation episodes "
        f"per training seed, averaged across {len(SEEDS)} seeds. Change is Tuned minus Default."
    )
    rows = load_validation_comparison()
    if not rows:
        st.info("No matching default and tuned validation scores are available.")
        return
    st.dataframe(
        pd.DataFrame(rows, columns=["Algorithm", "Default", "Tuned", "Change"]),
        hide_index=True,
        width="stretch",
        column_config={
            "Default": st.column_config.NumberColumn(format="%.2f"),
            "Tuned": st.column_config.NumberColumn(format="%.2f"),
            "Change": st.column_config.NumberColumn(format="%+.2f"),
        },
    )


def _trials(report, folder):
    st.markdown("**Compare training settings**")
    st.caption(
        f"Each trial uses {len(SEEDS)} training seeds, with up to {TUNE_ENV_STEPS:,} training steps per seed "
        f"and the same {len(VALIDATION_SEEDS)} validation episodes per seed. "
        "Trial 0 is the search reference configuration."
    )
    choice = st.selectbox("Algorithm", [item["name"] for item in report], key="tuning_algorithm_choice")
    item = next(entry for entry in report if entry["name"] == choice)
    frame = pd.DataFrame(item["trials"])
    for column in DETAIL_LABELS.keys() & frame.columns:
        if column not in {"hidden", "epsilon_schedule"}:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").replace(
                [float("inf"), float("-inf")], float("nan")
            )
    best = item["best"]
    best_trial = pd.to_numeric(best.get("trial"), errors="coerce") if best else None
    frame["Selected"] = (
        frame["trial"].eq(best_trial) if pd.notna(best_trial) and "trial" in frame else False
    )
    if {"trial", "team_return_mean"}.issubset(frame.columns):
        baseline = frame.loc[frame["trial"].eq(0), "team_return_mean"].dropna()
        if not baseline.empty:
            frame["reward_change"] = frame["team_return_mean"] - baseline.iloc[0]
    if pd.notna(best_trial):
        with st.container(key="dashboard_panel_selected_trial", border=True):
            st.subheader(f"{choice} · Selected trial {best_trial:g}")
            selected_rows = frame.loc[frame["Selected"]]
            trial = selected_rows.iloc[0] if not selected_rows.empty else {}
            delta = trial.get("reward_change")
            if pd.notna(delta):
                st.caption(f"{delta:+.3f} average validation reward compared with Trial 0.")
            if "team_return_mean" in frame and frame["team_return_mean"].count() > 1:
                if frame["team_return_mean"].nunique() == 1:
                    st.caption("All scored trials tied on mean validation reward. The trial shown is the saved selection.")
        fields = ("team_return_mean", "success_rate", "deliveries_mean", "blocked_forward_rate")
        for column, field in zip(st.columns(len(fields)), fields):
            value = pd.to_numeric(best.get(field), errors="coerce")
            if pd.isna(value):
                value = trial.get(field)
            label = TRIAL_LABELS[field]
            number_format = ".2%" if label in PERCENT_COLUMNS else ".3f"
            column.metric(label, format(value, number_format) if pd.notna(value) else "—", border=True)
    elif not frame.empty:
        st.info("Trials are available. A selected configuration has yet to be saved.")
    if frame.empty:
        if best and best.get("tuned"):
            st.markdown("**Selected settings**")
            _table(pd.DataFrame([{DETAIL_LABELS.get(key, key): value for key, value in best["tuned"].items()}]))
        st.info(f"No trial rows were found for {choice} in {folder}.")
        with st.expander("How to run this search"):
            st.caption("Run this from the folder that contains app.py.")
            st.code(_command(item, "search", folder), language="bash")
        return


    settings_labels = {
        column: DETAIL_LABELS.get(column, column)
        for column in frame
        if not column.startswith("seed_")
        and column not in TRIAL_LABELS
        and column not in {"Selected", "training_reward_sum", "training_deliveries"}
    }
    seed_labels = {
        column: DETAIL_LABELS.get(column, column)
        for column in frame if column.startswith("seed_")
    }
    chart_column, detail_column = st.columns([3, 2], border=True)
    with chart_column:
        st.markdown("**Validation reward by trial**")
        st.caption("Click a bar to inspect its settings. The dashed line marks Trial 0.")
        with st.container(key="dashboard_panel_tuning_chart", border=True):
            picked_trial = _trial_chart(frame, settings_labels, item["key"])
    with detail_column:
        if "trial" not in frame or frame["trial"].dropna().empty:
            st.info("No numbered trials are available to inspect.")
        else:
            rows = frame.dropna(subset=["trial"])
            active_trial = picked_trial if picked_trial in rows["trial"].values else best_trial
            match = rows.loc[rows["trial"].eq(active_trial)]
            detail = match.iloc[0] if not match.empty else rows.iloc[0]
            st.markdown(f"**Trial {detail['trial']:g} · Settings and seed scores**")
            if settings_labels:
                st.dataframe(pd.DataFrame({
                    "Setting": list(settings_labels.values()),
                    "Value": [str(detail[field]) if pd.notna(detail[field]) else "—" for field in settings_labels],
                }), hide_index=True, width="stretch", height="content")
            if seed_labels:
                st.caption("Validation reward by training seed")
                _table(pd.DataFrame([{label: detail[field] for field, label in seed_labels.items()}]))

    st.subheader("Compare all trials")
    validation_tab, settings_tab, seeds_tab = st.tabs(["Validation metrics", "Settings tested", "Seed scores"])
    with validation_tab:
        _table(_trial_table(frame, TRIAL_LABELS), highlight=frame["Selected"])
    with settings_tab:
        if settings_labels:
            _table(_trial_table(frame, {"trial": "Trial", **settings_labels}), highlight=frame["Selected"])
        else:
            st.caption("No hyperparameter values were recorded for the trial rows.")
    with seeds_tab:
        _table(_trial_table(frame, {
            "trial": "Trial",
            **seed_labels,
            "training_reward_sum": DETAIL_LABELS["training_reward_sum"],
            "training_deliveries": DETAIL_LABELS["training_deliveries"],
        }), highlight=frame["Selected"])








def _final_evaluation(report, folder):
    st.subheader("Test the selected settings on separate episodes")
    st.caption(
        f"The final test evaluates each selected checkpoint on {len(FINAL_EVAL_SEEDS)} held-out episodes per "
        f"training seed ({len(FINAL_EVAL_SEEDS) * len(SEEDS)} evaluations per algorithm). "
        "The test uses the saved weights, and its episode seeds are separate from validation."
    )
    finished = [item for item in report if item["final"]]
    st.write(f"**Final tests saved · {len(finished)} of {len(report)} algorithms**")
    if finished:
        st.caption(
            "A score of 0.00 is a saved test result. Check Success rate in the seed table "
            "to see whether any test episodes had a delivery."
        )
        winner = tuned_winner(report)
        scores = pd.DataFrame([
            {
                "Algorithm": item["name"],
                "Selected trial": int(item["final"]["trial"]),
                "Mean held-out reward": float(item["final"]["team_return_mean"]),
                "Test SD across seed means": float(item["final"]["team_return_std"]),
            }
            for item in finished
        ])
        scores["Result"] = scores["Mean held-out reward"].rank(method="min", ascending=False).map(
            lambda rank: f"Reward rank {int(rank)}"
        )
        best_rows = scores["Algorithm"].eq(winner["name"]) if winner is not None else None
        if best_rows is not None:
            scores.loc[best_rows, "Result"] = "Best"
        with st.container(key="dashboard_panel_final_rank", border=True):
            _table(scores, highlight=best_rows)
        if winner is None:
            st.caption("The best tuned algorithm is chosen after all four held-out scores are saved.")
        else:
            final = winner["final"]
            st.caption(
                f"{winner['name']} has the highest mean held-out reward at "
                f"{float(final['team_return_mean']):.2f} deliveries per episode."
            )
        for item in finished:
            final = item["final"]
            with st.expander(f"{item['name']} · Scores by training seed"):
                rows = pd.DataFrame([
                    {
                        "Training seed": int(row["seed"]),
                        "Team reward": float(row["team_return_mean"]),
                        "Success rate": row["success_rate"],
                        "Average deliveries": row["deliveries_mean"],
                        "Blocked forward rate": float(row["blocked_forward_rate"]),
                    }
                    for row in final["per_seed"]
                ])
                if rows.empty:
                    st.caption("No individual training-seed scores were saved.")
                else:
                    best_seeds = rows["Team reward"].eq(rows["Team reward"].max())
                    rows["Result"] = best_seeds.map({True: "Best seed", False: "Evaluated"})
                    _table(rows, highlight=best_seeds)
                st.markdown("**Settings used in this evaluation**")
                st.json(final["tuned"])




    pending = [item for item in report if not item["final"]]
    if pending:
        st.info("No saved final test report for " + ", ".join(item["name"] for item in pending) + ".")
        st.caption("You can still compare the saved validation scores under Tuning results.")
        with st.expander("How to save final test results"):
            st.write("Run the final stage from the project folder to score the saved checkpoints without retraining.")
            if len(pending) == len(report) and all(item["best"] for item in pending):
                st.code(_command({"key": "all"}, "final", folder), language="bash")
            else:
                for item in pending:
                    st.markdown(f"**{item['name']}**")
                    if not item["best"]:
                        st.caption("Save a selected configuration before running its final test.")
                        st.code(_command(item, "search", folder), language="bash")
                    st.code(_command(item, "final", folder), language="bash")
            st.caption(f"The final stage writes a final.json report under {folder} for each algorithm.")








section = st.segmented_control(
    "Results view",
    ["Tuning results", "Final test"],
    default="Tuning results",
    key="tuning_results_view",
    required=True,
    width="stretch",
)




report = sorted(
    _tuning(RESULTS_FOLDER),
    key=lambda item: ALGORITHM_ORDER.index(item["key"]) if item["key"] in ALGORITHM_ORDER else len(ALGORITHM_ORDER),
)
if not report:
    st.info("No algorithms are configured for tuning.")
elif section == "Tuning results":
    comparison_panel = st.expander(
        "Model Performance Before and After Tuning",
        key="tuning_before_after",
        on_change="rerun",
    )
    if comparison_panel.open:
        with comparison_panel:
            _before_after_chart(report)
            _default_vs_tuned()
    _trials(report, RESULTS_FOLDER)
else:
    _final_evaluation(report, RESULTS_FOLDER)
