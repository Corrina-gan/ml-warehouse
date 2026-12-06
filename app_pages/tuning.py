"""Show validation trials and held-out scores for saved tuning runs."""


import pandas as pd
import streamlit as st


from analysis.tune import FINAL_EVAL_SEEDS, PROJECT_ROOT, VALIDATION_SEEDS, load_tuning
from environment.config import SEEDS, TOTAL_ENV_STEPS


FOLDERS = ("results/tuning", "results/tuning_multiseed")
TRIAL_LABELS = {
    "trial": "Trial",
    "team_return_mean": "Average validation reward",
    "team_return_std": "Reward standard deviation",
    "success_rate": "Success rate",
    "deliveries_mean": "Average deliveries",
    "blocked_forward_rate": "Blocked forward rate",
}
DETAIL_LABELS = {
    **TRIAL_LABELS,
    "seed_0": "Seed 0",
    "seed_1": "Seed 1",
    "seed_2": "Seed 2",
    "training_reward_sum": "Training reward",
    "training_deliveries": "Training deliveries",
    "alpha": "Step size",
    "gamma": "Discount",
    "epsilon_start": "Starting epsilon",
    "epsilon_min": "Epsilon floor",
    "epsilon_schedule": "Epsilon schedule",
    "learning_rate": "Learning rate",
    "entropy_coef_end": "Final entropy coefficient",
    "hidden": "Network size",
    "baseline_rate": "Baseline rate",
    "rollout_steps": "Rollout steps",
    "minibatch_size": "Minibatch size",
    "epochs": "Epochs",
    "clip_eps": "Clip range",
}
PERCENT_COLUMNS = ("Success rate", "Blocked forward rate")




@st.cache_data(show_spinner="Reading the tuning logs", ttl=15, max_entries=2)
def _tuning(folder):
    return load_tuning(PROJECT_ROOT / folder)




def _table(frame):
    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        column_config={
            column: st.column_config.NumberColumn(column, format="percent")
            for column in PERCENT_COLUMNS if column in frame
        },
    )




def _trial_table(frame, labels):
    columns = [column for column in labels if column in frame]
    return frame[["Selected", *columns]].rename(columns=labels)




def _command(item, stage, folder):
    return f"python -m analysis.tune --algorithm {item['key']} --stage {stage} --output {folder}"




def _workflow(report):
    st.subheader("Which results are ready to view?")
    trials, selected, evaluated = st.columns(3)
    trials.metric("Algorithms with saved trials", sum(bool(item["trials"]) for item in report), border=True)
    selected.metric("Selected configurations", sum(bool(item["best"]) for item in report), border=True)
    evaluated.metric("Final evaluations", f"{sum(bool(item['final']) for item in report)}/{len(report)}", border=True)
    st.markdown("**Progress by algorithm**")
    _table(pd.DataFrame([
        {
            "Algorithm": item["name"],
            "Saved trial rows": len(item["trials"]),
            "Selected trial": int(item["best"]["trial"]) if item["best"] else None,
            "Final evaluation": "Available" if item["final"] else "Not available",
        }
        for item in report
    ]))
    with st.expander("How settings are selected"):
        st.markdown(
            "1. **Train a baseline.** Start with the algorithm's default settings.\n"
            "2. **Try new settings.** Train each configuration on the same training seeds "
            "and compare its score on validation episodes.\n"
            "3. **Select a configuration.** Prefer higher average validation reward. "
            "Use lower reward variation to break ties, then prefer the earlier trial.\n"
            "4. **Test the selected policies.** Evaluate the saved policies on a separate "
            "set of episodes."
        )
    with st.expander("Training and evaluation seeds"):
        st.write(f"Initial training budget: {TOTAL_ENV_STEPS:,} environment steps.")
        st.write(f"Training seeds: {', '.join(map(str, SEEDS))}.")
        st.write(
            f"The default search uses five validation episode seeds, starting at "
            f"{VALIDATION_SEEDS[0]}. Final evaluation uses episode seeds "
            f"{FINAL_EVAL_SEEDS[0]} to {FINAL_EVAL_SEEDS[-1]}."
        )
        st.caption("Trial 0 uses the default settings. Later trials change one setting at a time.")




def _trials(report, folder):
    st.subheader("Which settings performed best on validation?")
    choice = st.selectbox("Algorithm", [item["name"] for item in report], key="tuning_algorithm_choice")
    item = next(entry for entry in report if entry["name"] == choice)
    if not item["trials"]:
        st.info(f"No trial rows were found for {choice} in {folder}.")
        with st.expander("How to run this search"):
            st.caption("Run this from the folder that contains app.py.")
            st.code(_command(item, "search", folder), language="bash")
        return


    frame = pd.DataFrame(item["trials"])
    for column in DETAIL_LABELS.keys() & frame.columns:
        if column not in {"hidden", "epsilon_schedule"}:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    best = item["best"]
    frame["Selected"] = frame["trial"].eq(int(best["trial"])) if best else False
    if best:
        with st.container(border=True):
            st.markdown(f"**Selected trial {int(best['trial'])}**")
            st.write(f"Average validation reward: **{float(best['team_return_mean']):.2f}**")
            seeds = best.get("run_seeds") or [
                row["seed"] for row in (best.get("per_seed") or []) if "seed" in row
            ]
            if not seeds and best.get("run_seed") is not None:
                seeds = [best["run_seed"]]
            if seeds:
                st.caption(f"Training seeds used: {', '.join(map(str, seeds))}.")
            if best.get("steps") is not None:
                st.caption(f"Training steps per seed: {int(best['steps']):,}.")
            with st.expander("Selected settings"):
                st.json(best["tuned"])
    else:
        st.info("Trials are available. A selected configuration has yet to be saved.")
    st.caption("Average validation reward is the total reward from both robots, averaged over validation runs.")
    _table(_trial_table(frame, TRIAL_LABELS))
    with st.expander("See all trial settings and seed scores"):
        _table(_trial_table(frame, DETAIL_LABELS))




def _final_evaluation(report, folder):
    st.subheader("How did the selected settings perform on new episodes?")
    st.caption(
        f"These evaluations use {len(FINAL_EVAL_SEEDS)} held-out episode seeds for "
        "each training seed. The search uses separate validation episodes."
    )
    finished = [item for item in report if item["final"]]
    if finished:
        st.caption(
            "A score of 0.00 is a saved test result. Check Success rate in the seed table "
            "to see whether any test episodes had a delivery."
        )
        scores = pd.DataFrame([
            {
                "Algorithm": item["name"],
                "Selected trial": int(item["final"]["trial"]),
                "Average test reward": float(item["final"]["team_return_mean"]),
                "Reward standard deviation": float(item["final"]["team_return_std"]),
            }
            for item in finished
        ])
        _table(scores)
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
                _table(rows)
                st.markdown("**Settings used in this evaluation**")
                st.json(final["tuned"])


    pending = [item for item in report if not item["final"]]
    if pending:
        st.info(
            "Final evaluation results are missing for "
            + ", ".join(item["name"] for item in pending)
            + " in the selected folder."
        )
        with st.expander("How to generate the missing results"):
            st.write("Run the commands below in the terminal from the folder that contains app.py.")
            for item in pending:
                st.markdown(f"**{item['name']}**")
                if not item["best"]:
                    st.caption("Run the search first to save a selected configuration and its trained policies.")
                    st.code(_command(item, "search", folder), language="bash")
                st.code(_command(item, "final", folder), language="bash")
                st.caption(f"Expected result file: {folder}/{item['key']}/final.json")




with st.container(border=True):
    st.markdown("**Find better training settings for the warehouse robots**")
    st.write(
        "A hyperparameter is a setting chosen before training, such as the learning rate. "
        "This page shows which settings were tried, which were selected, and how "
        "the selected policies performed on separate test episodes."
    )


folder_col, refresh_col = st.columns([4, 1], vertical_alignment="bottom")
with folder_col:
    folder = st.selectbox(
        "Results folder",
        FOLDERS,
        help="These folders store separate results. Select the folder used by your tuning command.",
        key="tuning_results_folder",
    )
with refresh_col:
    if st.button("Refresh results", width="stretch"):
        _tuning.clear()


report = _tuning(folder)
section = st.segmented_control(
    "What would you like to see?",
    ["Workflow", "Trials", "Final evaluation"],
    default="Workflow",
    key="tuning_section",
    required=True,
    width="stretch",
)


if not report:
    st.info("No algorithms are configured for tuning.")
elif section == "Workflow":
    _workflow(report)
elif section == "Trials":
    _trials(report, folder)
else:
    _final_evaluation(report, folder)



