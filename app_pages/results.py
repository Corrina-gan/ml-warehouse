"""Results and comparison for the shared 100,000-step warehouse protocol."""

import altair as alt
import pandas as pd
import streamlit as st

from app_pages.results_data import (
    ALGORITHMS,
    COMPARISON_METRICS,
    MOVING_AVERAGE,
    build_report,
    judgments,
    load_default_test_returns,
    load_held_out_comparison,
    load_official_comparisons,
    load_official_learning_curves,
    measure_action_counts,
    measure_untrained_deliveries,
)
from environment.config import ACTION_NAMES, ENV_ID, EVAL_SEEDS, SEEDS, TOTAL_ENV_STEPS

CHART_ORDER = ["Q-learning", "SARSA", "REINFORCE", "PPO", "Random"]
CHART_COLORS = {
    "Q-learning": "#F59E0B",
    "SARSA": "#3B82F6",
    "REINFORCE": "#EC4899",
    "PPO": "#10B981",
    "Random": "#64748B",
}

report = build_report()
official = [item for item in report["algorithms"] if item["status"] == "official"]
missing = [item["name"] for item in report["algorithms"] if item["status"] == "missing"]
findings = judgments({**report, "random": None})

st.html("""
<style>
.st-key-results_held_out_summary,
.st-key-results_validation_card_0 {
    border-top: 3px solid #3B82F6;
}
.st-key-results_validation_card_1 { border-top: 3px solid #10B981; }
.st-key-results_validation_card_2 { border-top: 3px solid #F59E0B; }
.st-key-results_validation_card_3 { border-top: 3px solid #EC4899; }
.st-key-dashboard_panel_results_held_out {
    box-shadow: 0 10px 30px -18px rgba(30, 64, 175, 0.28);
}
</style>
""")

_action_counts = st.cache_data(show_spinner="Measuring policy actions", max_entries=16)(
    measure_action_counts
)
_untrained_deliveries = st.cache_data(show_spinner="Evaluating the untrained policy", max_entries=16)(
    measure_untrained_deliveries
)


def _before_after_section(runs):
    """Validation comparison of deliveries before training and after the best tuned checkpoint."""
    if not runs:
        st.info("A saved tuned result is needed for this comparison.")
        return

    st.caption(
        "Average shelves delivered by both robots per validation episode. "
        "Each pair uses the same episode seeds. Before training samples the untrained policy. "
        "After training uses the saved greedy evaluation."
    )
    stages = ["Before training", "After training"]
    rows = []
    for run in runs:
        before = _untrained_deliveries(run["name"], run["run_seed"], tuple(run["eval_seeds"]))
        if before is None:
            st.caption(f"No comparable delivery count for {run['name']}.")
            continue
        for stage, deliveries in zip(stages, (before, run["mean_deliveries"])):
            rows.append({
                "Algorithm": run["name"],
                "Stage": stage,
                "Average deliveries": deliveries,
                "Episodes": run["episode_count"],
            })
    if not rows:
        return

    frame = pd.DataFrame(rows)
    top = max(1.0, frame["Average deliveries"].max()) * 1.16
    base = alt.Chart(frame).encode(
        x=alt.X("Algorithm:N", sort=CHART_ORDER, title=None, axis=alt.Axis(labelAngle=0, labelFontSize=13)),
        xOffset=alt.XOffset("Stage:N", sort=stages),
        y=alt.Y("Average deliveries:Q", title="Average shelves delivered", scale=alt.Scale(domain=[0, top])),
    )
    bars = base.mark_bar(cornerRadiusEnd=5).encode(
        color=alt.Color(
            "Stage:N",
            scale=alt.Scale(domain=stages, range=["#94A3B8", "#2563A6"]),
            legend=alt.Legend(orient="top", title=None, labelFontSize=13),
        ),
        tooltip=["Algorithm:N", "Stage:N", alt.Tooltip("Average deliveries:Q", format=".2f"), "Episodes:Q"],
    )
    labels = base.mark_text(dy=-10, fontSize=14, fontWeight="bold").encode(
        text=alt.Text("Average deliveries:Q", format=".1f"),
    )
    st.altair_chart((bars + labels).properties(height=380), width="stretch")


def _action_distribution():
    """Validation shares of greedy actions from the best tuned checkpoint, or the default in results/official."""
    from analysis.tune import VALIDATION_SEEDS
    from app_pages.warehouse_view import _checkpoint

    st.caption(
        f"Greedy actions selected by both robots across {len(VALIDATION_SEEDS)} shared validation "
        "episodes per policy. Counts include actions the simulator later blocks."
    )
    rows = []
    missing = []
    for algorithm in CHART_ORDER[:-1]:
        checkpoint = _checkpoint(algorithm)
        if checkpoint is None:
            missing.append(algorithm)
            continue
        _, path, note = checkpoint
        counts = _action_counts(algorithm, str(path), path.stat().st_mtime_ns, VALIDATION_SEEDS)
        total = sum(counts)
        for index, (action, count) in enumerate(zip(ACTION_NAMES, counts)):
            rows.append({
                "Algorithm": algorithm,
                "Action": action,
                "Count": count,
                "Share": count / total,
                "Order": index,
                "Checkpoint": note,
            })
    if not rows:
        st.info("Action counts are available once there is a saved policy to replay.")
        return
    if missing:
        st.caption(f"No saved policy for {', '.join(missing)}.")

    chart = alt.Chart(pd.DataFrame(rows)).mark_bar(size=34).encode(
        y=alt.Y(
            "Algorithm:N",
            sort=CHART_ORDER,
            title=None,
            axis=alt.Axis(labelOverlap=False, labelFontSize=15, labelPadding=10),
        ),
        x=alt.X(
            "Share:Q",
            stack="zero",
            scale=alt.Scale(domain=[0, 1]),
            axis=alt.Axis(format="%", values=[0, 0.2, 0.4, 0.6, 0.8, 1], labelFontSize=13, titleFontSize=14),
            title="Share of actions",
        ),
        color=alt.Color(
            "Action:N",
            sort=list(ACTION_NAMES),
            scale=alt.Scale(
                domain=list(ACTION_NAMES),
                range=["#9CA3AF", "#4C78A8", "#72B7B2", "#F58518", "#E45756", "#54A24B"],
            ),
            legend=alt.Legend(orient="bottom", title=None, columns=3, labelFontSize=13, symbolSize=130),
        ),
        order=alt.Order("Order:Q"),
        tooltip=[
            "Algorithm:N", "Action:N", alt.Tooltip("Count:Q", format=","),
            alt.Tooltip("Share:Q", format=".1%"), "Checkpoint:N",
        ],
    ).properties(height=360)
    st.altair_chart(chart, width="stretch")


def _training_section(runs):
    """Training curves for the best tuned checkpoints, plus default held-out learning curves."""
    with st.expander("Held-out evaluation learning curves"):
        _official_learning_curves()
    curves = [item for item in runs if item["training"] is not None and len(item["training"])]
    st.subheader("How did reward change during training?")
    st.caption(
        "Read from left to right as training progresses. "
        "The lines smooth out short-term changes so you can see the trend."
    )
    if not curves:
        st.info(
            "No tuned checkpoint has a training log yet. Reward and training signals appear "
            "here when a 100,000-step log is saved.",
            icon=":material/info:",
        )
        return

    frame = _average_seeds(pd.concat([item["training"] for item in curves], ignore_index=True))
    if "team_reward_sum" in frame.columns:
        reward = frame.rename(
            columns={
                "algorithm": "Algorithm",
                "env_steps": "Environment steps",
                "team_reward_sum": "Team reward",
                "moving_average": "Moving average",
            }
        )
        spread = reward.groupby("Algorithm")["Team reward"].transform(
            lambda series: series.rolling(MOVING_AVERAGE, min_periods=1).std(ddof=0)
        )
        reward["Lower reward"] = reward["Moving average"] - spread
        reward["Upper reward"] = reward["Moving average"] + spread
        present = [name for name in CHART_ORDER if name in set(reward["Algorithm"])]
        color = alt.Color(
            "Algorithm:N",
            sort=present,
            scale=_color_scale(present),
            legend=None if len(present) == 1 else alt.Legend(title=None, symbolType="stroke"),
        )
        base = alt.Chart(reward).encode(x="Environment steps:Q", color=color)
        band = base.mark_area(opacity=0.18).encode(
            y=alt.Y("Lower reward:Q", title="Mean team reward per rollout", stack=None),
            y2="Upper reward:Q",
        )
        average = base.mark_line(strokeWidth=2, point="transparent").encode(
            y=alt.Y("Moving average:Q", title="Mean team reward per rollout"),
            tooltip=[
                "Algorithm:N",
                alt.Tooltip("Environment steps:Q", format=","),
                alt.Tooltip("Team reward:Q", title="Mean team reward", format=".2f"),
                alt.Tooltip("Moving average:Q", title=f"{MOVING_AVERAGE}-rollout average", format=".2f"),
            ],
        )
        st.altair_chart((band + average).properties(height=280), width="stretch")
        st.caption(
            "The chart uses the training log for each algorithm's best tuned checkpoint. "
            f"Each line shows a {MOVING_AVERAGE}-rollout moving average. The shaded band extends "
            "one standard deviation above and below that average, using the same rollouts. "
            + _reward_caption(curves)
        )

    with st.expander("Technical details: training signals"):
        st.subheader("Training signals over time")
        st.caption("Each point is a logged training value at a 10,000-step milestone in the best tuned run.")
        panels = [
            ("mean_abs_td", "Mean absolute TD error", ["Q-learning", "SARSA"], ["#142958", "#42B4E1"]),
            ("policy_loss", "Policy loss", ["REINFORCE", "PPO"], ["#661842", "#F09B40"]),
        ]
        for column, (field, title, algorithms, colors) in zip(st.columns(2), panels):
            with column:
                st.markdown(f"**{' and '.join(algorithms)}**")
                chart = _training_signal_chart(frame, field, title, algorithms, colors)
                if chart is None:
                    st.info(f"No {title.lower()} values were logged at these milestones.")
                else:
                    st.altair_chart(chart, width="stretch")
        st.caption(
            "These signals show how learning updates change over time. "
            "Use evaluated deliveries and success rate to judge how well the robots perform."
        )


def _official_learning_curves():
    """Held-out learning curves for the default runs in results/official."""
    frame = load_official_learning_curves()
    if frame.empty:
        st.info("No evaluation logs for the default configurations are available.")
        return
    st.caption(
        "Runs with default configurations, evaluated during training. Each point averages the saved evaluations at that "
        "step across available training seeds. Hover to see how many seeds contributed."
    )
    chart = alt.Chart(frame).mark_line(point=True).encode(
        x=alt.X("env_steps:Q", title="Environment steps", axis=alt.Axis(format="~s")),
        y=alt.Y("Mean team reward:Q", title="Mean held-out reward"),
        color=alt.Color("Algorithm:N", scale=_color_scale(CHART_ORDER[:-1]), legend=alt.Legend(title=None)),
        tooltip=[
            "Algorithm:N", alt.Tooltip("env_steps:Q", title="Environment steps", format=","),
            alt.Tooltip("Mean team reward:Q", format=".2f"), "Training seeds:Q",
        ],
    ).properties(height=320)
    st.altair_chart(chart, width="stretch")


def _comparison_table(scores):
    rows = []
    for name, frame in scores.items():
        metrics = frame.reindex(columns=COMPARISON_METRICS).apply(pd.to_numeric, errors="coerce").mean()
        rows.append({"Algorithm": name, **metrics.rename(index=COMPARISON_METRICS).to_dict()})
    return pd.DataFrame(rows)


def _show_saved_comparison(frame):
    """Held-out table of the default runs, Random, and the ensemble, ranked by mean team reward."""
    reward = "Mean team reward"
    ranks = frame[reward].rank(method="min", ascending=False)
    results = ranks.map(lambda rank: "Highest reward" if rank == 1 else f"Rank {int(rank)}", na_action="ignore")
    frame = frame.assign(Result=results.fillna("No saved reward"))
    if frame[reward].notna().any():
        peak = frame[reward].max()
        leaders = frame.loc[frame[reward].eq(peak), "Algorithm"].tolist()
        st.write(f"**Highest mean reward** · {', '.join(leaders)} ({peak:.2f})")
    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        column_config={
            column: st.column_config.NumberColumn(
                format="percent" if column in {"Success rate", "Blocked-forward rate"} else "%.3f"
            )
            for column in COMPARISON_METRICS.values()
        },
    )


def _default_comparison_section():
    """Held-out scores for results/official, the random baseline, and the ensemble."""
    scores, random, ensemble = load_official_comparisons()
    with st.expander("Default configurations, Random, and Ensemble"):
        st.caption(
            "Held-out scores for the default configurations. Random uses its saved baseline evaluation. "
            "The ensemble votes using the default policies."
        )
        trained = {**scores, "Ensemble": ensemble}
        matched = (
            set.intersection(*(set(frame["seed"].dropna()) for frame in trained.values()))
            if all("seed" in frame for frame in trained.values())
            else set()
        )
        if matched:
            scores = {name: frame.loc[frame["seed"].isin(matched)] for name, frame in trained.items()}
            st.caption("Matched training seeds " + ", ".join(map(str, sorted(matched))) + ".")
        else:
            st.info("The ensemble needs saved scores for the same training seeds as the individual algorithms.")
        frame = _comparison_table({**scores, "Random": random})
        _show_saved_comparison(frame)
        chart = alt.Chart(frame.dropna(subset=["Mean team reward"])).mark_bar().encode(
            y=alt.Y("Algorithm:N", sort="-x", title=None),
            x=alt.X("Mean team reward:Q"),
            color=alt.condition(alt.datum.Algorithm == "Ensemble", alt.value("#D97706"), alt.value("#21867A")),
            tooltip=["Algorithm:N", alt.Tooltip("Mean team reward:Q", format=".3f")],
        ).properties(height=250)
        st.altair_chart(chart, width="stretch")


def _metrics_section(runs):
    """Validation charts of mean team return and success rate for the best tuned checkpoints."""
    scored = _scored_frame(runs, None)
    if scored.empty:
        st.info("No evaluation results are available yet.")
        return

    reward_top = max(1.0, float(scored["Mean team return"].max()))

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("**Average reward per run**")
            st.caption("Points earned by both robots together, averaged across validation episodes.")
            st.altair_chart(
                _bar(scored, "Mean team return", "Average team reward", reward_top, ".2f"),
                width="stretch",
            )

    with right:
        with st.container(border=True):
            st.markdown("**Runs with a delivery**")
            st.caption("Percentage of validation episodes with at least one delivery.")
            st.altair_chart(
                _bar(scored, "Success rate", "Success rate", 1.0, ".0%", axis_format="%"),
                width="stretch",
            )


def _more_metrics(runs, random_floor):
    """Validation charts of training time and reward spread for the best tuned checkpoints."""
    scored = _scored_frame(runs, random_floor)
    if scored.empty:
        st.info("No evaluation results are available yet.")
        return

    with st.container(border=True):
        st.markdown("**Training time by algorithm**")
        st.caption("Lower training time means less computational time is required.")
        timed = scored.dropna(subset=["Training minutes"])
        if timed.empty:
            st.info(
                "None of the tuned result files record wall-clock training time, "
                "so this chart has no bars.",
                icon=":material/schedule:",
            )
        else:
            st.altair_chart(_time_chart(timed), width="stretch")
            finding = _time_finding(runs)
            if finding:
                st.markdown(f"**Key finding:** {finding}")

    spread = _spread_frame(runs)
    with st.container(border=True):
        st.markdown("**Reward distribution**")
        st.caption(
            "Each bar is the average team reward of the best checkpoint. "
            "The whiskers show one standard deviation above and below that average."
        )
        if spread.empty:
            st.info("No evaluation episodes are saved yet.", icon=":material/info:")
        else:
            st.altair_chart(_spread_chart(spread), width="stretch")


def _seed_section(runs):
    """Validation scores for every training seed in the selected trial, marking the checkpoint used in the charts."""
    if not runs:
        st.info("No completed runs are available yet.")
        return
    st.markdown("**Selected checkpoints used in the charts**")
    st.caption(
        "Rows marked Yes in In the charts supply each algorithm's main results. "
        "The selected checkpoint has the highest average reward within its trial."
    )
    st.dataframe(pd.DataFrame([
        {
            "Algorithm": run["name"],
            "Selected trial": run["trial"],
            "Training seed used": run["run_seed"],
            "Average reward": f"{run['mean_return']:.2f}",
        }
        for run in runs
    ]), hide_index=True, width="stretch", height="content")
    training_seeds = sorted({
        int(row["Training seed"]) for run in runs for row in run["seed_rows"]
    })
    st.caption(f"Training seeds compared: {', '.join(map(str, training_seeds))}.")
    evaluation_sets = {tuple(run["eval_seeds"]) for run in runs}
    if len(evaluation_sets) == 1:
        seeds = next(iter(evaluation_sets))
        st.caption(f"Shared validation episode seeds: {', '.join(f'{seed:,}' for seed in seeds)}.")
    else:
        for run in runs:
            seeds = ", ".join(f"{seed:,}" for seed in run["eval_seeds"])
            st.caption(f"{run['name']} validation episode seeds: {seeds}.")
    st.markdown("**All training seeds**")
    rows = []
    for item in runs:
        for row in item.get("seed_rows") or []:
            rows.append(
                {
                    "Algorithm": row["Algorithm"],
                    "Training seed": int(row["Training seed"]),
                    "In the charts": "Yes" if row["Best checkpoint"] else "No",
                    "Average reward": f"{float(row['Mean team return']):.2f}",
                    "Success rate": f"{float(row['Success rate']):.0%}",
                    "Reward SD": f"{float(row['Reward std']):.2f}",
                    "Training time": _time_text(row["Training seconds"]),
                }
            )
    if not rows:
        st.info("No per-seed scores are saved yet.")
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height="content")


def _held_out_results(runs, random_floor):
    """Held-out test scores from results/tuning, with the random baseline when it is saved."""
    st.header("Final held-out test")
    training_seeds = ", ".join(map(str, SEEDS))
    st.caption(
        f"Training seeds **{training_seeds}** each used the same {len(EVAL_SEEDS)} test episode seeds "
        f"(**{EVAL_SEEDS[0]:,}–{EVAL_SEEDS[-1]:,}**). "
        "The random policy played each of those episodes once."
    )
    rows = load_held_out_comparison(runs)
    if not rows:
        st.info("No matching held-out test scores are available.")
        return
    if len(rows) == len(ALGORITHMS):
        top_score = rows[0]["Mean team return"]
        leaders = ", ".join(row["Algorithm"] for row in rows if row["Mean team return"] == top_score)
        with st.container(key="results_held_out_summary", border=True):
            winner, score, lead = st.columns(3)
            winner.metric("Held-out test leader", leaders)
            score.metric("Mean team return per episode", f"{top_score:.2f}")
            margin = top_score - rows[1]["Mean team return"]
            lead.metric("Lead margin per episode", f"{margin:+.2f}")
    else:
        st.info("Some selected configurations have no matching held-out score.")
    if random_floor is not None:
        rows.append({"Algorithm": random_floor["name"], "Mean team return": random_floor["mean_return"]})
    frame = pd.DataFrame(rows)
    with st.container(key="dashboard_panel_results_held_out", border=True):
        st.subheader("Held-out reward breakdown")
        chart = _bar(frame, "Mean team return", "Mean team return per episode", None, ".2f")
        st.altair_chart(chart.configure_view(stroke=None), width="stretch")
        st.dataframe(
            frame,
            hide_index=True,
            width="stretch",
            column_config={"Mean team return": st.column_config.NumberColumn(format="%.2f")},
        )
    with st.expander("Default vs. tuned configurations", expanded=True):
        _default_vs_tuned(frame)


def _default_vs_tuned(held_out):
    """Held-out comparison of default policies in results/official and the tuned final scores."""
    defaults = load_default_test_returns()
    paired = held_out.loc[held_out["Algorithm"].isin(defaults)].copy()
    if paired.empty:
        st.info("No matching default and tuned held-out scores are available.")
        return
    st.caption(
        "Mean team return per episode on the same held-out episodes and training seeds. "
        "Change is the tuned score minus the default score."
    )
    paired = paired.rename(columns={"Trial": "Tuned trial", "Mean team return": "Tuned"})
    paired["Default"] = paired["Algorithm"].map(defaults)
    paired["Change"] = paired["Tuned"] - paired["Default"]
    st.dataframe(
        paired[["Algorithm", "Tuned trial", "Default", "Tuned", "Change"]],
        hide_index=True,
        width="stretch",
        column_config={
            "Tuned trial": st.column_config.NumberColumn(format="%d"),
            "Default": st.column_config.NumberColumn(format="%.2f"),
            "Tuned": st.column_config.NumberColumn(format="%.2f"),
            "Change": st.column_config.NumberColumn(format="%+.2f"),
        },
    )


def _results_table(report):
    st.caption(
        "Each tuned checkpoint uses five shared validation episodes. A dash means the value is unavailable."
    )
    rows = [
        _evaluation_score_row(item) if item["status"] == "official" else _blank_score_row(item["name"])
        for item in report["algorithms"]
    ]
    if not rows:
        st.info("No evaluation results are available yet.")
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def _conclusion_section(findings):
    st.write(findings["conclusion"])


def _evaluation_section(findings):
    """Validation cards for return, success rate, training time, and reward variation."""
    st.subheader("What do the results show?")
    st.caption("Each card uses that algorithm's best training seed.")
    cards = [
        ("Highest validation return", findings["best_name"], findings["best_detail"]),
        ("Highest success rate", findings["success_name"], findings["success_detail"]),
        ("Fastest training", findings["fastest_name"], findings["fastest_detail"]),
        ("Lowest reward variation", findings["consistent_name"], findings["consistent_detail"]),
    ]
    for start in (0, 2):
        columns = st.columns(2)
        for index, (column, (label, value, detail)) in enumerate(zip(columns, cards[start : start + 2]), start):
            with column, st.container(key=f"results_validation_card_{index}", border=True):
                st.caption(label)
                st.markdown(f"## {value}")
                st.caption(detail)


def _scored_frame(runs, random_floor):
    """Validation rows of mean return, success rate, and training minutes for the charts."""
    rows = []
    for item in runs:
        rows.append(
            {
                "Algorithm": item["name"],
                "Mean team return": item["mean_return"],
                "Success rate": item["success_rate"],
                "Training minutes": None
                if item["train_seconds"] is None
                else item["train_seconds"] / 60,
            }
        )
    if random_floor is not None:
        rows.append(
            {
                "Algorithm": "Random",
                "Mean team return": random_floor["mean_return"],
                "Success rate": random_floor["success_rate"],
                "Training minutes": None,
            }
        )
    return pd.DataFrame(rows)


def _spread_frame(runs):
    """Validation mean team return and one standard deviation for each best tuned checkpoint."""
    rows = []
    for item in runs:
        mean = float(item["mean_return"])
        std = item.get("return_std")
        if std is None:
            rewards = pd.to_numeric(item["episodes"]["team_return"], errors="coerce").dropna()
            if rewards.empty:
                continue
            std = rewards.std(ddof=0)
        std = float(std)
        rows.append(
            {
                "Algorithm": item["name"],
                "Mean": mean,
                "Std": std,
                "Low": mean - std,
                "High": mean + std,
            }
        )
    return pd.DataFrame(rows)


def _spread_chart(frame):
    """Validation chart of mean team return with a one-standard-deviation whisker."""
    present = [name for name in CHART_ORDER if name in set(frame["Algorithm"])]
    peak = max(float(frame["High"].max()), float(frame["Mean"].max()), 1.0)
    y_scale = alt.Scale(domain=[0, peak * 1.22], nice=False)
    x = alt.X("Algorithm:N", sort=present, title=None)
    bars = (
        alt.Chart(frame)
        .mark_bar(size=52)
        .encode(
            x=x,
            y=alt.Y("Mean:Q", title=None, scale=y_scale),
            color=alt.Color(
                "Algorithm:N",
                sort=present,
                scale=_color_scale(present),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Algorithm:N", title="Algorithm"),
                alt.Tooltip("Mean:Q", title="Average reward", format=".2f"),
                alt.Tooltip("Std:Q", title="Standard deviation", format=".2f"),
            ],
        )
    )
    rules = (
        alt.Chart(frame)
        .mark_rule(color="#2B2B2B", strokeWidth=2)
        .encode(
            x=x,
            y=alt.Y("Low:Q", title=None, scale=y_scale),
            y2="High:Q",
        )
    )
    caps = (
        alt.Chart(frame)
        .transform_fold(["Low", "High"], as_=["End", "Value"])
        .mark_tick(color="#2B2B2B", thickness=2, size=18, orient="horizontal")
        .encode(
            x=x,
            y=alt.Y("Value:Q", title=None, scale=y_scale),
        )
    )
    labels = (
        alt.Chart(frame)
        .mark_text(dy=-14, fontWeight="bold", fontSize=13, clip=False)
        .encode(
            x=x,
            y=alt.Y("High:Q", title=None, scale=y_scale),
            text=alt.Text("Mean:Q", format=".2f"),
            color=alt.value("#1A1A1A"),
        )
    )
    return alt.layer(bars, rules, caps, labels).properties(height=320)


def _time_chart(frame):
    """Validation chart of training minutes for the best tuned checkpoints."""
    present = [name for name in CHART_ORDER if name in set(frame["Algorithm"])]
    order = present
    peak = float(frame["Training minutes"].max())
    shown = frame.copy()
    shown["Track"] = peak
    shown["Start"] = 0.0
    shown["Label"] = shown["Training minutes"].map(lambda value: f"{value:.1f} min")
    y = alt.Y(
        "Algorithm:N",
        sort=order,
        title=None,
        axis=None,
        scale=alt.Scale(paddingInner=0.55, paddingOuter=0.45),
    )
    x_scale = alt.Scale(domain=[0, peak], nice=False)
    track = (
        alt.Chart(shown)
        .mark_bar(color="#E6E8EB", size=18, cornerRadiusEnd=6)
        .encode(y=y, x=alt.X("Track:Q", title=None, scale=x_scale, axis=None))
    )
    bars = (
        alt.Chart(shown)
        .mark_bar(size=18, cornerRadiusEnd=6)
        .encode(
            y=y,
            x=alt.X("Training minutes:Q", title=None, scale=x_scale, axis=None),
            color=alt.Color(
                "Algorithm:N",
                sort=present,
                scale=_color_scale(present),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Algorithm:N", title="Algorithm"),
                alt.Tooltip("Training minutes:Q", title="Training time (minutes)", format=".1f"),
            ],
        )
    )
    names = (
        alt.Chart(shown)
        .mark_text(align="left", baseline="bottom", dy=-10, fontSize=14, fontWeight="bold", clip=False)
        .encode(
            y=y,
            x=alt.X("Start:Q", title=None, scale=x_scale, axis=None),
            text="Algorithm:N",
            color=alt.value("#1A1A1A"),
        )
    )
    times = (
        alt.Chart(shown)
        .mark_text(align="right", baseline="bottom", dy=-10, fontSize=14, fontWeight="bold", clip=False)
        .encode(
            y=y,
            x=alt.X("Track:Q", title=None, scale=x_scale, axis=None),
            text="Label:N",
            color=alt.value("#1A1A1A"),
        )
    )
    return (
        alt.layer(track, bars, names, times)
        .properties(height=72 * max(len(present), 1))
    )


def _time_finding(runs):
    """Validation note on which tuned checkpoint trained fastest and whether its reward also leads."""
    timed = [item for item in runs if item["train_seconds"] is not None]
    if not timed:
        return None
    fastest_value = min(item["train_seconds"] for item in timed)
    fastest = [item["name"] for item in timed if item["train_seconds"] == fastest_value]
    best_value = max(item["mean_return"] for item in runs)
    best = [item["name"] for item in runs if item["mean_return"] == best_value]
    fast_verb = "requires" if len(fastest) == 1 else "require"
    if set(fastest) == set(best):
        return (
            f"{_names(fastest)} {fast_verb} the shortest training time "
            "and also has the highest average reward."
        )
    best_verb = "requires" if len(best) == 1 else "require"
    achieve = "achieves" if len(best) == 1 else "achieve"
    return (
        f"{_names(fastest)} {fast_verb} the shortest training time, while "
        f"{_names(best)} {best_verb} more training time but {achieve} better delivery performance."
    )


def _bar(frame, column, title, top, text_format, axis_format=None):
    """Bar chart shared by the held-out test and the validation reward and success charts."""
    present = [name for name in CHART_ORDER if name in set(frame["Algorithm"])]
    y_kwargs = {"title": title}
    if top is not None:
        y_kwargs["scale"] = alt.Scale(domain=[0, top])
    if axis_format:
        y_kwargs["axis"] = alt.Axis(format=axis_format)
    y_field = alt.Y(f"{column}:Q", **y_kwargs)
    encoding = dict(
        x=alt.X("Algorithm:N", sort=present, title=None),
        y=y_field,
        color=alt.Color("Algorithm:N", sort=present, scale=_color_scale(present), legend=None),
        tooltip=[
            alt.Tooltip("Algorithm:N", title="Algorithm"),
            alt.Tooltip(f"{column}:Q", title=title, format=text_format),
        ],
    )
    bars = alt.Chart(frame).mark_bar(cornerRadiusEnd=5).encode(**encoding)
    labels = (
        alt.Chart(frame)
        .mark_text(dy=-8, clip=False)
        .encode(text=alt.Text(f"{column}:Q", format=text_format), **encoding)
    )
    return (bars + labels).properties(height=280)


def _color_scale(present):
    return alt.Scale(domain=present, range=[CHART_COLORS[name] for name in present])


def _average_seeds(frame):
    """One row per algorithm and step, averaged over the run seeds."""
    metrics = [
        column
        for column in ("team_reward_sum", "mean_abs_td", "policy_loss")
        if column in frame.columns
    ]
    averaged = (
        frame.groupby(["algorithm", "env_steps"], as_index=False)[metrics]
        .mean()
        .sort_values(["algorithm", "env_steps"])
    )
    if "team_reward_sum" in averaged.columns:
        averaged["moving_average"] = averaged.groupby("algorithm")["team_reward_sum"].transform(
            lambda series: series.rolling(MOVING_AVERAGE, min_periods=1).mean()
        )
    return averaged


def _training_signal_chart(frame, field, title, algorithms, colors):
    """Training-curve chart of one logged update signal at 10,000-step milestones."""
    if field not in frame:
        return None
    milestones = range(10_000, TOTAL_ENV_STEPS + 1, 10_000)
    series = frame.loc[
        frame["algorithm"].isin(algorithms) & frame["env_steps"].isin(milestones),
        ["algorithm", "env_steps", field],
    ].dropna(subset=[field])
    if series.empty:
        return None

    present = [name for name in algorithms if name in set(series["algorithm"])]
    base = alt.Chart(series).encode(
        x=alt.X(
            "env_steps:Q", title="Environment steps",
            axis=alt.Axis(format="~s", values=[10_000, 30_000, 50_000, 70_000, TOTAL_ENV_STEPS]),
        ),
        y=alt.Y(f"{field}:Q", title=title, scale=alt.Scale(zero=False)),
        color=alt.Color(
            "algorithm:N",
            scale=alt.Scale(domain=algorithms, range=colors),
            legend=alt.Legend(title=None, orient="bottom", values=present, labelFontSize=13),
        ),
        tooltip=[
            alt.Tooltip("algorithm:N", title="Algorithm"),
            alt.Tooltip("env_steps:Q", title="Environment steps", format=","),
            alt.Tooltip(f"{field}:Q", title=title, format=".6g"),
        ],
    )
    lines = base.mark_line(strokeWidth=3).encode(
        strokeDash=alt.StrokeDash(
            "algorithm:N", scale=alt.Scale(domain=algorithms, range=[[1, 0], [7, 4]]), legend=None,
        ),
    )
    points = base.mark_point(filled=True, size=75, opacity=1).encode(
        shape=alt.Shape(
            "algorithm:N", scale=alt.Scale(domain=algorithms, range=["circle", "square"]), legend=None,
        ),
    )
    return (lines + points).properties(height=340)


def _reward_caption(runs):
    """Training-curve note of how many tuned-log rollouts had a team reward above zero."""
    parts = []
    for item in runs:
        counts = item["nonzero_rollouts"]
        if not counts:
            continue
        hits = [
            f"seed {seed} on {count} rollout{'s' if count != 1 else ''}"
            for seed, count in sorted(counts.items())
            if count
        ]
        quiet = [f"Seed {seed}" for seed, count in sorted(counts.items()) if not count]
        sentence = f"{item['name']}: "
        if hits:
            sentence += "team reward above zero for " + ", ".join(hits)
        else:
            sentence += "no rollout had a team reward above zero"
        if hits and quiet:
            sentence += ". " + ", ".join(quiet) + " had none"
        parts.append(sentence)
    if not parts:
        return "The training logs have no rollout reward column."
    return " ".join(part + "." for part in parts)


def _evaluation_score_row(item):
    length = pd.to_numeric(item.get("mean_episode_length"), errors="coerce")
    blocked = pd.to_numeric(item.get("blocked_forward_rate"), errors="coerce")
    return {
        "Algorithm": item["name"],
        "Mean team return": f"{item['mean_return']:.2f}",
        "Mean deliveries": f"{item['mean_deliveries']:.2f}",
        "Success rate": f"{item['success_rate']:.0%}",
        "Return standard deviation": f"{item['return_std']:.2f}",
        "Episode length (steps)": f"{length:,.1f}" if pd.notna(length) else "—",
        "Blocked forward rate": f"{blocked:.2%}" if pd.notna(blocked) else "—",
    }


def _blank_score_row(name):
    return {
        "Algorithm": name,
        "Mean team return": "—",
        "Mean deliveries": "—",
        "Success rate": "—",
        "Return standard deviation": "—",
        "Episode length (steps)": "—",
        "Blocked forward rate": "—",
    }


def _time_text(seconds, estimated=False):
    if seconds is None:
        return "—"
    text = f"{seconds / 60:.1f} min"
    if estimated:
        return f"{text} (estimated)"
    return text


def _names(names):
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return f"{', '.join(names[:-1])}, and {names[-1]}"


if missing:
    st.warning(
        f"{_names(missing)} {'has' if len(missing) == 1 else 'have'} no saved result on this "
        "protocol. The charts and the final evaluation use the completed runs. "
        "A score of zero is a finished run. A missing algorithm is left blank.",
        icon=":material/info:",
    )

if st.session_state.get("results_view") not in {"Overview", "Training progress"}:
    st.session_state["results_view"] = "Overview"

section = st.segmented_control(
    "Results view",
    ["Overview", "Training progress"],
    default="Overview",
    required=True,
    key="results_view",
    width="stretch",
)

if section == "Overview":
    _held_out_results(official, report["random"])
    st.header("Validation comparison")
    st.caption("These scores use the best training seed from each selected trial on five shared validation episodes.")
    _evaluation_section(findings)
    with st.expander("Full validation results table"):
        _results_table(report)
    with st.expander("Compare validation reward and success rate"):
        _metrics_section(official)
    before_after_panel = st.expander(
        "Before vs. after training", key="results_before_after", on_change="rerun",
    )
    if before_after_panel.open:
        with before_after_panel:
            _before_after_section(official)
    with st.expander("Training time and reward spread"):
        _more_metrics(official, None)
    action_panel = st.expander(
        "Action distribution", key="results_action_distribution", on_change="rerun",
    )
    if action_panel.open:
        with action_panel:
            _action_distribution()
    with st.expander("Performance across training seeds"):
        _seed_section(official)
    with st.expander("Validation findings"):
        _conclusion_section(findings)
    _default_comparison_section()
else:
    _training_section(official)

with st.expander("How the algorithms were compared"):
    st.write(
        f"The tuned comparisons use {ENV_ID} and {TOTAL_ENV_STEPS:,} training steps per seed. "
        "The held-out ranking averages all training seeds in each selected trial. "
        "The validation comparison uses the highest-scoring checkpoint from each trial."
    )
    if official:
        listed = ", ".join(
            f"{item['name']} trial {item['trial']} seed {item['run_seed']}" for item in official
        )
        seeds = official[0]["eval_seeds"]
        st.write(
            f"The checkpoints are {listed}. "
            f"Each one is scored on validation seeds {seeds[0]} to {seeds[-1]}. "
            "Team return adds both robots' warehouse reward within an episode."
        )
    st.caption(
        "The warehouse simulation plays the selected validation checkpoint for each algorithm. "
        "Default runs and the ensemble have their own comparison sections."
    )
