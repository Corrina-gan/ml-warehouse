"""Compare delivery performance by robot and shelf location."""

from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from analysis.behaviour import PROJECT_ROOT, load_report as load_behaviour


@st.cache_data(show_spinner="Reading the reliability report", ttl=15)
def _behaviour():
    return load_behaviour() or load_behaviour(
        PROJECT_ROOT / "results" / "reliability_checks" / "behaviour"
    )


def _show_robots(robots):
    st.subheader("Compare the robots")
    st.caption("Average shelves delivered per evaluation episode.")
    if not robots:
        st.info("No robot-level results are available for this run.")
        return

    for column, robot in zip(st.columns(len(robots)), robots):
        column.metric(
            robot["robot"],
            f"{robot['average_deliveries']:.2f}",
            border=True,
        )

    if len(robots) == 2:
        first, second = sorted(robots, key=lambda robot: robot["average_deliveries"], reverse=True)
        gap = first["average_deliveries"] - second["average_deliveries"]
        if round(gap, 2) == 0:
            st.caption("Both robots have the same displayed average.")
        else:
            st.caption(
                f"{first['robot']} averaged {gap:.2f} more deliveries per episode "
                f"than {second['robot']} in this evaluation."
            )


def _show_regions(records):
    st.subheader("Compare warehouse regions")
    st.caption(
        "Rates are calculated as deliveries divided by requests. "
        "Read the counts alongside the rate, especially for regions with few requests."
    )
    regions = pd.DataFrame(records)
    if regions.empty:
        st.info("No region results are available for this run.")
        return

    rated = regions.loc[regions["requested"] > 0].copy()
    if rated.empty:
        st.info("There were no recorded requests to calculate regional delivery rates.")
    else:
        rated["rate"] = rated["delivered"] / rated["requested"]
        rated = rated.sort_values(["rate", "region"])
        lowest = rated["rate"].min()
        lowest_rows = rated.loc[rated["rate"] == lowest]
        if len(lowest_rows) == 1:
            region = lowest_rows.iloc[0]
            st.info(
                f"Lowest observed rate: **{region['region'].title()}** "
                f"({int(region['delivered'])} of {int(region['requested'])} requests delivered, "
                f"**{region['rate']:.0%}**)."
            )
        else:
            names = ", ".join(lowest_rows["region"].str.title())
            st.info(f"Lowest observed rate: **{lowest:.0%}**, shared by {names}.")

        _show_region_bars(rated, lowest)

    with st.expander("View exact counts by region"):
        st.dataframe(
            regions.rename(columns={"region": "Region", "requested": "Requested", "delivered": "Delivered"}),
            hide_index=True,
            width="stretch",
        )


def _show_region_bars(rated, lowest):
    scale = max(1.0, float(rated["rate"].max()))
    rows = []
    for region in rated.itertuples(index=False):
        name = escape(str(region.region).title())
        width = 100 * region.rate / scale
        color = "reliability-region-low" if region.rate == lowest else ""
        rows.append(
            '<li class="reliability-region-row">'
            f'<strong class="reliability-region-name">{name}</strong>'
            '<span class="reliability-region-track" aria-hidden="true">'
            f'<span class="reliability-region-fill {color}" style="width:{width:.2f}%"></span>'
            '</span>'
            '<span class="reliability-region-number">'
            f'<strong>{region.rate:.0%}</strong>'
            f'<small>{int(region.delivered):,} of {int(region.requested):,} delivered</small>'
            '</span></li>'
        )
    st.html("""
<style>
.reliability-region-chart {
    container-type: inline-size;
    border: 1px solid rgba(128,128,128,.27);
    border-radius: 12px;
    padding: .25rem 1.1rem;
}
.reliability-region-chart ul { margin: 0; padding: 0; list-style: none; }
.reliability-region-row {
    display: grid;
    grid-template-columns: minmax(7rem, 1fr) minmax(0, 4fr) minmax(8rem, 1fr);
    align-items: center;
    gap: 1rem;
    min-height: 4rem;
    padding: .65rem 0;
}
.reliability-region-row + .reliability-region-row {
    border-top: 1px solid rgba(128,128,128,.20);
}
.reliability-region-track {
    height: .85rem;
    border-radius: 999px;
    overflow: hidden;
    background: rgba(128,128,128,.20);
}
.reliability-region-fill {
    display: block;
    height: 100%;
    border-radius: inherit;
    background: #2563a6;
}
.reliability-region-low { background: #c56a18; }
.reliability-region-number {
    display: grid;
    text-align: right;
    font-variant-numeric: tabular-nums;
}
.reliability-region-number strong { font-size: 1.05rem; }
.reliability-region-number small { font-size: .8rem; }
@container (max-width: 440px) {
    .reliability-region-row { grid-template-columns: 1fr auto; gap: .4rem .75rem; }
    .reliability-region-track { grid-column: 1 / -1; grid-row: 2; }
    .reliability-region-number { grid-column: 2; grid-row: 1; }
}
</style>
""" + '<div class="reliability-region-chart"><ul aria-label="Delivery rates by region">'
        + "".join(rows) + "</ul></div>")


def _show_delivery_gap(report):
    rows = []
    for algorithm in report["algorithms"]:
        for region in algorithm["regions"]:
            requested = region["requested"]
            if requested == 0:
                continue
            undelivered = requested - region["delivered"]
            rows.append({
                "Algorithm": algorithm["algorithm"],
                "Region": region["region"].title(),
                "Requested": requested,
                "Undelivered": undelivered,
                "Gap": undelivered / requested,
            })

    with st.expander("Error:Undelivered requests by warehouse region"):
        st.caption(
            "Share of requests still undelivered when an evaluation episode ends. "
            "Lower is better. Hover to check the number of requests behind each bar."
        )
        if not rows:
            st.info("There are no recorded shelf requests to compare.")
            return
        chart = alt.Chart(pd.DataFrame(rows)).mark_bar().encode(
            x=alt.X("Region:N", title=None, axis=alt.Axis(labelAngle=0)),
            xOffset="Algorithm:N",
            y=alt.Y(
                "Gap:Q", title="Undelivered share",
                scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"),
            ),
            color=alt.Color("Algorithm:N", legend=alt.Legend(orient="bottom")),
            tooltip=[
                "Algorithm:N", "Region:N", "Requested:Q", "Undelivered:Q",
                alt.Tooltip("Gap:Q", title="Undelivered share", format=".1%"),
            ],
        ).properties(height=270)
        st.altair_chart(chart, width="stretch")


def _show_delivery_balance(report):
    choice = st.selectbox(
        "Choose an algorithm to inspect",
        [row["algorithm"] for row in report["algorithms"]],
        key="reliability_delivery_algorithm",
    )
    row = next(item for item in report["algorithms"] if item["algorithm"] == choice)
    st.caption(
        f"Evaluation shown · {report['episodes']} episodes · Trial {row['trial']} "
        f"· Training seed {row['run_seed']}"
    )

    _show_robots(row["robots"])
    _show_regions(row["regions"])

    with st.expander("View individual shelves"):
        shelves = pd.DataFrame(row["shelves"])
        if shelves.empty:
            st.info("No shelf-level results are available for this run.")
        else:
            st.dataframe(
                shelves.rename(columns={
                    "shelf": "Shelf", "region": "Region",
                    "requested": "Requested", "delivered": "Delivered",
                }),
                hide_index=True,
                width="stretch",
            )

    with st.expander("Check pickup and load actions"):
        pickups, toggles = st.columns(2)
        pickups.metric("Failed pickups", row["failed_pickups"], border=True)
        toggles.metric("Wasted toggles", row["wasted_toggles"], border=True)
        st.caption(
            "A failed pickup is a load action by an empty robot that picks up no shelf. "
            "A wasted toggle is a load action that leaves the robot's load unchanged. "
            "A failed pickup can count in both totals."
        )
        for note in row["remarks"]:
            if "Toggle was used" in note:
                st.write(note)


with st.container(border=True):
    st.subheader("Where does delivery performance vary?")
    st.write(
        "Choose an algorithm to see how its two robots performed, which warehouse "
        "regions had lower delivery rates, and whether pickup or load actions failed."
    )

report = _behaviour()
if report and report["algorithms"]:
    _show_delivery_balance(report)
    _show_delivery_gap(report)
else:
    st.info("No delivery balance report has been saved yet.")
    st.caption("Run this command from the project folder to generate the report.")
    st.code("python -m analysis.behaviour", language="bash")
