"""Results and comparison for the shared 100,000-step warehouse protocol."""

import altair as alt
import pandas as pd
import streamlit as st

from app_pages.results_data import (
    COMPARISON_METRICS,
    MOVING_AVERAGE,
    build_report,
    judgments,
    load_official_comparisons,
    load_official_learning_curves,
    measure_action_counts,
    measure_untrained_deliveries,
)
from environment.config import ACTION_NAMES, ENV_ID, TOTAL_ENV_STEPS

CHART_ORDER = ["Q-learning", "SARSA", "REINFORCE", "PPO", "Random"]
CHART_COLORS = {
    "Q-learning": "#E45756",
    "SARSA": "#4C78A8",
    "REINFORCE": "#54A24B",
    "PPO": "#F58518",
    "Random": "#9D9D9D",
}

report = build_report()
official = [item for item in report["algorithms"] if item["status"] == "official"]
missing = [item["name"] for item in report["algorithms"] if item["status"] == "missing"]
findings = judgments(report)

with st.container(border=True):
    st.markdown("**How well did the trained robots deliver shelves?**")
    st.write(
        "Start with the overview to see the full results for every algorithm, "
        "including deliveries, reward, success rate, and training time."
    )
    st.caption(
        f"Each score is that algorithm's best tuned checkpoint after {TOTAL_ENV_STEPS:,} training steps. "
        "All four use the same validation episodes."
    )


_action_counts = st.cache_data(show_spinner="Measuring policy actions", max_entries=16)(
    measure_action_counts
)
_untrained_deliveries = st.cache_data(show_spinner="Evaluating the untrained policy", max_entries=16)(
    measure_untrained_deliveries
)


def _before_after_section(runs):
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
    frame = load_official_learning_curves()
    if frame.empty:
        st.info("No official evaluation logs are available.")
        return
    st.caption(
        "Official runs evaluated during training. Each point averages the saved evaluations at that "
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


def _official_and_ensemble_sections():
    scores, random, ensemble = load_official_comparisons()
    with st.expander("Official algorithm performance comparison"):
        st.caption(
            "Official held-out scores. For trained algorithms, each metric averages the saved "
            "training-seed rows. Episode reward SD measures variation within evaluation episodes. "
            "Random uses its single saved baseline evaluation."
        )
        _show_saved_comparison(_comparison_table({**scores, "Random": random}))

    with st.expander("Ensemble vs. individual algorithms"):
        st.caption(
            "The saved ensemble uses majority voting over official policies. This comparison uses "
            "the currently saved official scores for training seeds present for every entry."
        )
        if ensemble.empty or any("seed" not in frame for frame in [*scores.values(), ensemble]):
            st.info("Saved ensemble and individual scores with training seed IDs are needed for this comparison.")
            return
        matched = set.intersection(*(set(frame["seed"].dropna()) for frame in [*scores.values(), ensemble]))
        if not matched:
            st.info("The saved scores have no training seed IDs in common.")
            return
        st.caption("Matched training seeds " + ", ".join(map(str, sorted(matched))) + ".")
        frame = _comparison_table({
            name: series.loc[series["seed"].isin(matched)]
            for name, series in {**scores, "Ensemble": ensemble}.items()
        })
        _show_saved_comparison(frame)
        chart = alt.Chart(frame.dropna(subset=["Mean team reward"])).mark_bar().encode(
            y=alt.Y("Algorithm:N", sort="-x", title=None),
            x=alt.X("Mean team reward:Q"),
            color=alt.condition(alt.datum.Algorithm == "Ensemble", alt.value("#D97706"), alt.value("#21867A")),
            tooltip=["Algorithm:N", alt.Tooltip("Mean team reward:Q", format=".3f")],
        ).properties(height=250)
        st.altair_chart(chart, width="stretch")


def _metrics_section(runs, random_floor):
    st.caption(
        "Higher is better in both charts. Random is the untrained policy on the held-out "
        "evaluation seeds. The trained bars use each algorithm's validation episodes."
    )

    scored = _scored_frame(runs, random_floor)
    if scored.empty:
        st.info("No evaluation results are available yet.")
        return

    reward_top = max(1.0, float(scored["Mean team return"].max()))

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("**Average reward per run**")
            st.caption("Points earned by both robots together, averaged across test runs.")
            st.altair_chart(
                _bar(scored, "Mean team return", "Average team reward", reward_top, ".2f"),
                width="stretch",
            )

    with right:
        with st.container(border=True):
            st.markdown("**Runs with a delivery**")
            st.caption("Percentage of test runs with at least one successful delivery.")
            st.altair_chart(
                _bar(scored, "Success rate", "Success rate", 1.0, ".0%", axis_format="%"),
                width="stretch",
            )


def _more_metrics(runs, random_floor):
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


def _results_table(report):
    st.caption(
        "Average deliveries and average environment reward are means over the validation "
        "episodes. Success rate is the share of those episodes with at least one delivery. "
        "Episode length counts environment steps. Blocked movement rate measures forward or "
        "backward attempts that leave a robot in the same cell. The saved evaluations do not "
        "distinguish robot collisions from other causes of blocked movement. "
        "Reward std is the standard deviation of each algorithm's training-seed averages. "
        "A dash means the value is unavailable."
    )
    rows = [
        _evaluation_score_row(item) if item["status"] == "official" else _blank_score_row(item["name"])
        for item in report["algorithms"]
    ]
    random_floor = report.get("random")
    if random_floor is not None:
        rows.append(_evaluation_score_row(random_floor))
    if not rows:
        st.info("No evaluation results are available yet.")
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def _conclusion_section(findings):
    st.write(findings["conclusion"])


def _evaluation_section(findings):
    st.subheader("What do the results show?")
    st.caption("Each card uses that algorithm's best training seed.")
    cards = [
        ("Best-performing model", findings["best_name"], findings["best_detail"]),
        ("Highest success rate", findings["success_name"], findings["success_detail"]),
        ("Fastest training", findings["fastest_name"], findings["fastest_detail"]),
        ("Lowest reward variation", findings["consistent_name"], findings["consistent_detail"]),
    ]
    for start in (0, 2):
        columns = st.columns(2, border=True)
        for column, (label, value, detail) in zip(columns, cards[start : start + 2]):
            with column:
                st.caption(label)
                st.markdown(f"## {value}")
                st.caption(detail)


def _scored_frame(runs, random_floor):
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
    bars = alt.Chart(frame).mark_bar().encode(**encoding)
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


def _seed_spread_text(item):
    means = [float(row["Mean team return"]) for row in item.get("seed_rows") or []]
    if len(means) < 2:
        return "—"
    return f"{float(pd.Series(means).std(ddof=1)):.2f}"


def _evaluation_score_row(item):
    length = pd.to_numeric(item.get("mean_episode_length"), errors="coerce")
    blocked = pd.to_numeric(item.get("blocked_forward_rate"), errors="coerce")
    return {
        "Algorithm": item["name"],
        "Average deliveries": f"{item['mean_deliveries']:.2f}",
        "Average environment reward": f"{item['mean_return']:.2f}",
        "Success rate": f"{item['success_rate']:.0%}",
        "Mean episode length (steps)": f"{length:,.1f}" if pd.notna(length) else "—",
        "Blocked movement rate": f"{blocked:.2%}" if pd.notna(blocked) else "—",
        "Reward std across seeds": _seed_spread_text(item),
        "Training time": _time_text(item.get("train_seconds"), item.get("train_time_estimated", False)),
    }


def _blank_score_row(name):
    return {
        "Algorithm": name,
        "Average deliveries": "—",
        "Average environment reward": "—",
        "Success rate": "—",
        "Mean episode length (steps)": "—",
        "Blocked movement rate": "—",
        "Reward std across seeds": "—",
        "Training time": "—",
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
    _evaluation_section(findings)
    with st.expander("Full results table"):
        _results_table(report)
    _official_and_ensemble_sections()
    with st.expander("Compare results after training"):
        _metrics_section(official, report["random"])
    before_after_panel = st.expander(
        "Before vs. after training", key="results_before_after", on_change="rerun",
    )
    if before_after_panel.open:
        with before_after_panel:
            _before_after_section(official)
    with st.expander("Training time and reward spread"):
        _more_metrics(official, report["random"])
    action_panel = st.expander(
        "Action distribution", key="results_action_distribution", on_change="rerun",
    )
    if action_panel.open:
        with action_panel:
            _action_distribution()
    with st.expander("Performance across training seeds"):
        _seed_section(official)
    with st.expander("Overall conclusion"):
        _conclusion_section(findings)
else:
    _training_section(official)

with st.expander("How the algorithms were compared"):
    st.write(
        f"All results use {ENV_ID}. Each algorithm shows its best tuned checkpoint, "
        f"trained for {TOTAL_ENV_STEPS:,} environment steps."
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
        "This is the same checkpoint the warehouse simulation plays for that algorithm. "
        "The default runs remain in results/official and are not shown in this comparison."
    )
