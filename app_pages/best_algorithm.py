"""Compare the held-out and validation rankings for saved tuned policies."""

from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from app_pages.results_data import ALGORITHMS, build_report, load_held_out_comparison
from environment.config import EVAL_SEEDS, SEEDS


REWARD_COLUMNS = {
    "team_return": "Total reward",
    "robot_1_return": "Robot 1 reward",
    "robot_2_return": "Robot 2 reward",
}
METRICS = list(REWARD_COLUMNS.values())

# Refined, high-contrast jewel-tone palette (replaces harsh primary/neon hex codes)
ALGORITHM_COLORS = {
    "Q-learning": "#F59E0B",  # Warm Amber
    "SARSA": "#3B82F6",       # Royal Cobalt
    "REINFORCE": "#EC4899",   # Vibrant Magenta-Rose
    "PPO": "#10B981",         # Emerald Mint
}
STANDINGS = {
    1: ("1st place", "#E2F5E8", "#237345", "#36A268"),
    2: ("2nd place", "#FFF5CB", "#765A09", "#E9C13D"),
    3: ("3rd place", "#FFE9D8", "#914510", "#EC9046"),
    4: ("4th place", "#FCE5E6", "#A12E38", "#DC5964"),
}


def _rank_policies(frame: pd.DataFrame) -> pd.DataFrame:
    ranked = frame.sort_values("Total reward", ascending=False, kind="stable")
    return ranked.assign(Rank=ranked["Total reward"].rank(method="min", ascending=False).astype(int))


def _inject_custom_css() -> None:
    """Page-local styles. Does not change numbers."""
    st.html("""
        <style>
        .st-key-held_out_summary {
            border-top: 3px solid #548DC2;
        }
        .st-key-best_algorithm_summary {
            border-top: 3px solid #42956B;
        }
        .st-key-held_out_summary [data-testid="stMetric"] {
            background: #EAF4FF;
            border-radius: 10px;
        }
        .st-key-held_out_summary [data-testid="stMetric"] :is(p, [data-testid="stMetricValue"]) {
            color: #25354A;
        }
        .st-key-best_algorithm_summary [data-testid="stHorizontalBlock"] > :nth-child(1) {
            --metric-background: #EAF8EF;
            --metric-accent: #42956B;
        }
        .st-key-best_algorithm_summary [data-testid="stHorizontalBlock"] > :nth-child(2) {
            --metric-background: #EAF4FF;
            --metric-accent: #548DC2;
        }
        .st-key-best_algorithm_summary [data-testid="stHorizontalBlock"] > :nth-child(3) {
            --metric-background: #FAEDF5;
            --metric-accent: #BE729D;
        }
        .st-key-best_algorithm_summary [data-testid="stHorizontalBlock"] > :nth-child(4) {
            --metric-background: #FFF5DE;
            --metric-accent: #C89639;
        }
        .st-key-best_algorithm_summary [data-testid="stMetric"] {
            background: var(--metric-background, #F5F8FA);
            border-top: 3px solid var(--metric-accent, #8194A3);
            border-radius: 10px;
        }
        .st-key-best_algorithm_summary [data-testid="stMetric"] :is(p, [data-testid="stMetricValue"]) {
            color: #25354A;
        }

        /* Chart & Table Card Containers */
        .st-key-dashboard_panel_best_algorithm_chart,
        .st-key-dashboard_panel_held_out_chart,
        .st-key-dashboard_panel_best_algorithm_table {
            box-shadow: 0 10px 30px -10px rgba(15, 23, 42, 0.08);
            margin-bottom: 1.25rem;
        }
        .st-key-dashboard_panel_best_algorithm_chart [data-testid="stSegmentedControl"] button {
            min-height: 44px;
            padding: 0.5rem 1rem;
        }
        .st-key-dashboard_panel_best_algorithm_chart [data-testid="stSegmentedControl"] button p {
            font-size: 1rem;
        }
        .best-leaderboard-scroll { overflow-x: auto; }
        .best-leaderboard { width: 100%; border-collapse: collapse; }
        .best-leaderboard :is(th, td) {
            padding: 0.65rem 0.75rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.24);
            text-align: left;
            white-space: nowrap;
        }
        .best-leaderboard .numeric { text-align: right; font-variant-numeric: tabular-nums; }
        .best-standing {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 6px;
            background: var(--rank-bg);
            color: var(--rank-text);
            font-weight: 600;
        }
        .best-reward-cell { display: flex; align-items: center; gap: 0.55rem; }
        .best-reward-track {
            display: block;
            flex: 1;
            min-width: 5rem;
            height: 0.4rem;
            border-radius: 999px;
            background: rgba(148, 163, 184, 0.20);
        }
        .best-reward-track > span { display: block; height: 100%; border-radius: inherit; }

        /* Selected Algorithm Drawer */
        .st-key-selected_algo_drawer {
            background: linear-gradient(90deg, rgba(16, 185, 129, 0.08), rgba(59, 130, 246, 0.06));
            border: 1px solid rgba(16, 185, 129, 0.28);
            border-radius: 14px;
            padding: 14px 18px;
            margin-top: 0.75rem;
        }
        </style>
    """)


def _leaderboard(frame: pd.DataFrame) -> str:
    """HTML table of validation rank, trial, training seed, team reward, and each robot's reward.

    Each row is one algorithm's best tuned checkpoint from results/tuning.
    """
    lower = min(0.0, float(frame["Total reward"].min()))
    upper = max(1.0, float(frame["Total reward"].max()))
    rows = []
    columns = ["Rank", "Algorithm", "Trial", "Training seed", *METRICS]
    for rank, algorithm, trial, seed, reward, robot_one, robot_two in frame[columns].itertuples(index=False, name=None):
        label, background, text, color = STANDINGS.get(
            rank, (f"Rank {rank}", "#EEF2F6", "#334155", "#8194A3")
        )
        width = 100 * (reward - lower) / (upper - lower)
        robot_one_text = f"{robot_one:,.2f}" if pd.notna(robot_one) else "—"
        robot_two_text = f"{robot_two:,.2f}" if pd.notna(robot_two) else "—"
        rows.append(f"""
            <tr style="--rank-bg:{background};--rank-text:{text}">
                <td class="numeric">#{rank}</td>
                <td><span class="best-standing">{label}</span></td>
                <td>{escape(algorithm)}</td><td class="numeric">{trial}</td><td class="numeric">{seed}</td>
                <td class="numeric"><div class="best-reward-cell">
                    <span class="best-reward-track" aria-hidden="true">
                        <span style="width:{width:.2f}%;background:{color}"></span>
                    </span>
                    <span>{reward:,.2f}</span>
                </div></td>
                <td class="numeric">{robot_one_text}</td><td class="numeric">{robot_two_text}</td>
            </tr>
        """)
    headers = ["Rank", "Standing", "Algorithm", "Trial", "Seed", "Total reward", "Robot 1", "Robot 2"]
    header = "".join(f'<th scope="col">{label}</th>' for label in headers)
    return (
        '<div class="best-leaderboard-scroll"><table class="best-leaderboard" aria-label="Validation leaderboard">'
        f'<thead><tr>{header}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


def _show_ranking(frame: pd.DataFrame, episode_count: int) -> None:
    """Validation comparison of total reward and each robot's reward.

    Each algorithm contributes the training seed with the highest validation
    return inside its selected trial in results/tuning.
    """
    leaders = frame.loc[frame["Rank"].eq(1), "Algorithm"].tolist()
    winner = frame.iloc[0]
    margin = (
        (winner["Total reward"] - frame.iloc[1]["Total reward"]) / episode_count
        if len(frame) > 1 else None
    )

    with st.container(key="best_algorithm_summary", border=True):
        st.caption("Highest validation reward" if len(leaders) == 1 else "Tied for highest validation reward")
        st.subheader(", ".join(leaders))
        reward_cards = st.columns(4)
        for card, metric in zip(reward_cards, METRICS):
            value = winner[metric]
            card.metric(metric, f"{value:,.2f}" if pd.notna(value) else "—", border=True)
        reward_cards[-1].metric(
            "Lead margin per episode",
            f"{margin:+,.2f}" if margin is not None else "—",
            border=True,
        )

    # 2. Interactive Comparison Chart
    algorithms = frame["Algorithm"].tolist()
    color_range = [ALGORITHM_COLORS.get(name, "#64748B") for name in algorithms]

    with st.container(key="dashboard_panel_best_algorithm_chart", border=True):
        heading, controls = st.columns([2, 3], vertical_alignment="center")
        with heading:
            st.subheader("Validation reward breakdown")
            st.caption("Select any bar to inspect individual robot contributions.")
        with controls:
            metric = controls.segmented_control(
                "Comparison metric",
                METRICS,
                default="Total reward",
                required=True,
                label_visibility="collapsed",
            )

        pick = alt.selection_point(name="algorithm_pick", fields=["Algorithm"], toggle=False)
        base = alt.Chart(frame).encode(
            x=alt.X(
                "Algorithm:N",
                title=None,
                sort=algorithms,
                axis=alt.Axis(labelAngle=0, labelFontSize=13, labelPadding=8),
                scale=alt.Scale(paddingInner=0.45, paddingOuter=0.25),
            ),
            y=alt.Y(
                f"{metric}:Q",
                title=metric,
                axis=alt.Axis(format="~g", tickCount=5, gridOpacity=0.35, labelFontSize=12),
                scale=alt.Scale(zero=True),
            ),
            tooltip=[
                alt.Tooltip("Rank:Q", title="Rank"),
                alt.Tooltip("Algorithm:N", title="Algorithm"),
                alt.Tooltip("Trial:Q", title="Trial"),
                alt.Tooltip("Total reward:Q", format=",.2f"),
                alt.Tooltip("Robot 1 reward:Q", format=",.2f"),
                alt.Tooltip("Robot 2 reward:Q", format=",.2f"),
            ],
        )

        bars = (
            base.mark_bar(cursor="pointer")
            .encode(
                color=alt.Color(
                    "Algorithm:N",
                    scale=alt.Scale(domain=algorithms, range=color_range),
                    legend=None,
                ),
                stroke=alt.condition(pick, alt.value("#26384A"), alt.value("transparent"), empty=False),
                strokeWidth=alt.value(2),
            )
            .add_params(pick)
        )

        labels = base.mark_text(dy=-12, fontSize=13, fontWeight="bold").encode(
            text=alt.Text(f"{metric}:Q", format=",.2f"),
        )

        event = st.altair_chart(
            (bars + labels).properties(height=290).configure_view(stroke=None),
            width="stretch",
            key="best_algorithm_comparison_chart",
            on_select="rerun",
            selection_mode="algorithm_pick",
        )

        selection = event.selection.get("algorithm_pick", [])
        chosen = selection[0].get("Algorithm") if selection else None
        if chosen in algorithms:
            selected = frame.loc[frame["Algorithm"].eq(chosen)].iloc[0]
            with st.container(key="selected_algo_drawer"):
                st.markdown(
                    f"**{chosen}** · Rank **#{selected['Rank']}** &nbsp;|&nbsp; "
                    f"Trial `{selected['Trial']}` · Seed `{selected['Training seed']}`"
                )
                cols = st.columns(len(METRICS))
                for column, field in zip(cols, METRICS):
                    value = selected[field]
                    column.metric(field, f"{value:,.2f}" if pd.notna(value) else "—")

    with st.container(key="dashboard_panel_best_algorithm_table", border=True):
        st.subheader("Validation leaderboard")
        st.html(_leaderboard(frame))

        with st.expander("Methodology & ranking criteria"):
            st.write(
                "Policies are ranked by cumulative team reward across identical validation episode seeds. "
                "Ties share the same rank, and individual robot columns break down each agent's contribution."
            )


def _show_held_out_ranking(runs) -> None:
    """Held-out test ranking for the selected tuning trials.

    Mean team return is read from each trial's final.json in results/tuning.
    That score is the mean on the shared test episodes across the trial's training seeds.
    """
    st.header("Final held-out test")
    st.caption(
        f"Mean team return per episode across {len(EVAL_SEEDS)} shared test episodes "
        f"for each of {len(SEEDS)} training seeds in the selected trial."
    )
    rows = load_held_out_comparison(runs)
    if not rows:
        st.info("No matching held-out test scores are available.")
        return

    winner = rows[0]["Mean team return"]
    leaders = [row["Algorithm"] for row in rows if row["Mean team return"] == winner]
    label = "Held-out test winner" if len(leaders) == 1 else "Tied held-out test winners"
    if len(rows) == len(ALGORITHMS):
        with st.container(key="held_out_summary", border=True):
            st.caption(label)
            st.subheader(", ".join(leaders))
            score, lead = st.columns(2)
            score.metric("Mean team return per episode", f"{winner:.2f}", border=True)
            margin = winner - rows[1]["Mean team return"]
            lead.metric("Lead margin per episode", f"+{margin:.2f}", border=True)
    else:
        st.info("The held-out leaderboard is partial. Some selected trials have no matching test scores.")

    frame = pd.DataFrame(rows)
    algorithms = frame["Algorithm"].tolist()
    bars = alt.Chart(frame).encode(
        y=alt.Y("Algorithm:N", sort=algorithms, title=None),
        x=alt.X("Mean team return:Q", title="Mean team return per episode"),
    )
    colored_bars = bars.mark_bar(cornerRadiusEnd=5).encode(
        color=alt.Color(
            "Algorithm:N",
            scale=alt.Scale(domain=algorithms, range=[ALGORITHM_COLORS[name] for name in algorithms]),
            legend=None,
        ),
        tooltip=["Algorithm:N", "Trial:Q", alt.Tooltip("Mean team return:Q", format=".2f")],
    )
    values = bars.mark_text(align="left", dx=7).encode(
        text=alt.Text("Mean team return:Q", format=".2f"),
    )
    with st.container(key="dashboard_panel_held_out_chart", border=True):
        st.subheader("Held-out reward breakdown")
        st.altair_chart(
            (colored_bars + values).properties(height=170, padding={"right": 42}).configure_view(stroke=None),
            width="stretch",
        )
    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        column_config={"Mean team return": st.column_config.NumberColumn(format="%.2f")},
    )


def _page() -> None:
    """Held-out test ranking, then the validation comparison of the tuned policies in results/tuning."""
    _inject_custom_css()
    report = build_report()
    runs = [item for item in report["algorithms"] if item["status"] == "official"]
    _show_held_out_ranking(runs)
    st.header("Validation comparison")
    if not runs:
        st.info("No saved tuned evaluations are available.")
        return

    seeds = tuple(runs[0]["eval_seeds"])
    if any(tuple(item["eval_seeds"]) != seeds for item in runs):
        st.info("A ranking needs the same validation episode seeds for every algorithm.")
        return

    excluded = [item["name"] for item in report["algorithms"] if item["status"] != "official"]
    if excluded:
        st.info("Saved evaluations are unavailable for " + ", ".join(excluded) + ".")

    st.caption(
        f"Total team reward for each selected checkpoint across **{len(seeds)}** shared validation episodes."
    )
    rows = []
    for item in runs:
        episodes = item["episodes"]
        rewards = episodes.reindex(columns=REWARD_COLUMNS).apply(pd.to_numeric, errors="coerce")
        totals = rewards.sum(min_count=len(episodes)).rename(index=REWARD_COLUMNS)
        rows.append({
            "Algorithm": item["name"],
            "Trial": item["trial"],
            "Training seed": item["run_seed"],
            **totals.to_dict(),
        })
    _show_ranking(_rank_policies(pd.DataFrame(rows)), len(seeds))


_page()
