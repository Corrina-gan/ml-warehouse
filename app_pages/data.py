"""Load the saved warehouse analysis. Pages do not re-run the 100 episodes."""

from pathlib import Path

import pandas as pd
import streamlit as st

RESULTS = Path(__file__).resolve().parents[1] / "results" / "eda"

OUTCOME_LABELS = {
    "noop": "No-op",
    "left": "Turn left",
    "right": "Turn right",
    "forward_moved": "Forward, moved",
    "forward_boundary": "Forward, boundary",
    "forward_blocked_shelf": "Forward, shelf block",
    "forward_blocked_collision": "Forward, collision",
    "backward_moved": "Backward, moved",
    "backward_boundary": "Backward, boundary",
    "backward_blocked_shelf": "Backward, shelf block",
    "backward_blocked_collision": "Backward, collision",
    "toggle_pickup": "Toggle, pickup",
    "toggle_drop": "Toggle, drop",
    "toggle_empty": "Toggle, empty cell",
    "toggle_highway_kept": "Toggle, kept on highway",
}


def load_csv(name: str) -> pd.DataFrame:
    """One saved table from results/eda, cached until that file changes."""
    path = RESULTS / name
    return _read_csv(name, path.stat().st_mtime_ns)


@st.cache_data
def _read_csv(name: str, mtime_ns: int) -> pd.DataFrame:
    del mtime_ns
    return pd.read_csv(RESULTS / name)


def results_ready() -> bool:
    """True when results/eda has statistical_summary.csv and random_baseline.csv."""
    return (RESULTS / "statistical_summary.csv").exists() and (
        RESULTS / "random_baseline.csv"
    ).exists()


def summary() -> dict[str, float | str]:
    """Random-policy metrics from results/eda/statistical_summary.csv."""
    frame = load_csv("statistical_summary.csv")
    values: dict[str, float | str] = {}
    for row in frame.itertuples(index=False):
        text = str(row.value)
        try:
            values[str(row.metric)] = float(text)
        except ValueError:
            values[str(row.metric)] = text
    return values


def action_outcomes() -> pd.DataFrame:
    """Action-outcome counts from results/eda/blocked_movement_summary.csv.

    Rows are limited to the outcomes this page charts, with a short label added.
    """
    frame = load_csv("blocked_movement_summary.csv")
    frame = frame[frame["outcome"].isin(OUTCOME_LABELS)].copy()
    frame["label"] = frame["outcome"].map(OUTCOME_LABELS)
    return frame
