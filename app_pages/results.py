"""Results and comparison for the shared 100,000-step warehouse protocol."""

import altair as alt
import pandas as pd
import streamlit as st

from app_pages.results_data import MOVING_AVERAGE, build_report, judgments
from environment.config import ENV_ID, TOTAL_ENV_STEPS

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


def _training_section(runs):
    curves = [item for item in runs if item["training"] is not None and len(item["training"])]
    st.subheader("How did reward change during training?")
    st.caption(
        "Read from left to right as training progresses. "
        "The lines smooth out short-term changes so you can see the trend."
    )
    if not curves:
        st.info(
            "No tuned checkpoint has a training log yet. Reward, the moving average, and the "
            "policy and value losses appear here when a 100,000-step log is saved.",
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
        present = [name for name in CHART_ORDER if name in set(reward["Algorithm"])]
        color = alt.Color(
            "Algorithm:N",
            sort=present,
            scale=_color_scale(present),
            legend=None if len(present) == 1 else alt.Legend(title=None),
        )
        raw = (
            alt.Chart(reward)
            .mark_circle(size=28, opacity=0.45)
            .encode(
                x=alt.X("Environment steps:Q", title="Environment steps"),
                y=alt.Y("Team reward:Q", title="Mean team reward per rollout"),
                color=color,
                tooltip=[
                    alt.Tooltip("Algorithm:N", title="Algorithm"),
                    alt.Tooltip("Environment steps:Q", title="Environment steps", format=","),
                    alt.Tooltip("Team reward:Q", title="Mean team reward", format=".2f"),
                    alt.Tooltip("Moving average:Q", title=f"{MOVING_AVERAGE}-rollout average", format=".2f"),
                ],
            )
        )
        average = alt.Chart(reward).mark_line().encode(
            x="Environment steps:Q",
            y=alt.Y("Moving average:Q"),
            color=color,
        )
        st.altair_chart((raw + average).properties(height=280), width="stretch")
        st.caption(
            "Each point is the team reward of that algorithm's best tuned checkpoint. "
            f"The line is a {MOVING_AVERAGE}-rollout moving average. "
            + _reward_caption(curves)
        )

    loss_frame = _loss_frame(frame)
    if loss_frame is None:
        return
    loss_charts = [
        ("Policy loss", "Policy loss") if "Policy loss" in loss_frame.columns else None,
        ("Value loss", "Value loss") if "Value loss" in loss_frame.columns else None,
    ]
    loss_charts = [item for item in loss_charts if item is not None]
    if loss_charts:
        with st.expander("Technical details: policy and value loss"):
            columns = st.columns(len(loss_charts))
            for column, (title, field) in zip(columns, loss_charts):
                with column:
                    st.markdown(f"**{title}**")
                    series = loss_frame[["Environment steps", field, "Algorithm"]]
                    single = series["Algorithm"].nunique() == 1
                    st.line_chart(
                        series,
                        x="Environment steps",
                        y=field,
                        color=CHART_COLORS[series["Algorithm"].iloc[0]] if single else "Algorithm",
                        height=260,
                    )
            st.caption("Policy loss and value loss are from each algorithm's best tuned checkpoint.")


def _metrics_section(runs, random_floor):
    st.subheader("Compare results after training")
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
    st.subheader("Training time and reward spread")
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
    st.subheader("Performance across training seeds")
    if not runs:
        st.info("No completed runs are available yet.")
        return
    trials = ", ".join(f"{item['name']} trial {item['trial']}" for item in runs)
    st.caption(
        f"The selected trials are {trials}. "
        "Each trial was trained on seeds 0, 1, and 2. "
        "The charts use the seed with the highest average reward. "
        "The other seeds are listed so one strong run is not the only result on the page."
    )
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
    st.subheader("Full results table")
    st.caption(
        "Average deliveries and average environment reward are means over the validation "
        "episodes. Success rate is the share of those episodes with at least one delivery. "
        "Reward std is the standard deviation of each algorithm's training-seed averages. "
        "A dash means the value is unavailable."
    )
    rows = []
    for item in report["algorithms"]:
        if item["status"] == "official":
            rows.append(
                {
                    "Algorithm": item["name"],
                    "Average deliveries": f"{item['mean_deliveries']:.2f}",
                    "Average environment reward": f"{item['mean_return']:.2f}",
                    "Success rate": f"{item['success_rate']:.0%}",
                    "Reward std across seeds": _seed_spread_text(item),
                    "Training time": _time_text(
                        item["train_seconds"], item.get("train_time_estimated", False)
                    ),
                }
            )
        else:
            rows.append(_blank_score_row(item["name"]))
    random_floor = report.get("random")
    if random_floor is not None:
        rows.append(
            {
                "Algorithm": "Random",
                "Average deliveries": f"{random_floor['mean_deliveries']:.2f}",
                "Average environment reward": f"{random_floor['mean_return']:.2f}",
                "Success rate": f"{random_floor['success_rate']:.0%}",
                "Reward std across seeds": "—",
                "Training time": "—",
            }
        )
    if not rows:
        st.info("No evaluation results are available yet.")
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def _conclusion_section(findings):
    st.subheader("Overall conclusion")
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
        std = float(item["return_std"])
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
        for column in ("team_reward_sum", "policy_loss", "value_loss")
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


def _loss_frame(frame):
    if "policy_loss" not in frame.columns and "value_loss" not in frame.columns:
        return None
    renamed = frame.rename(
        columns={
            "algorithm": "Algorithm",
            "env_steps": "Environment steps",
            "policy_loss": "Policy loss",
            "value_loss": "Value loss",
        }
    )
    columns = ["Environment steps", "Algorithm"]
    if "Policy loss" in renamed.columns:
        columns.append("Policy loss")
    if "Value loss" in renamed.columns:
        columns.append("Value loss")
    return renamed[columns]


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


def _blank_score_row(name):
    return {
        "Algorithm": name,
        "Average deliveries": "—",
        "Average environment reward": "—",
        "Success rate": "—",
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
    _results_table(report)
    _metrics_section(official, report["random"])
    _more_metrics(official, report["random"])
    _seed_section(official)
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
