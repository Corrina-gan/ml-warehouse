"""Warehouse playback: before versus after training, a shelf request, or all four policies.

A saved policy is the best tuned checkpoint in results/tuning when that search
exists, and otherwise the default run in results/official.
"""
import streamlit as st

from app_pages.shelf_request import show_shelf_request
from app_pages.warehouse_view import show_all_four, show_warehouse

description, mode = st.columns([3, 2], vertical_alignment="center")
with mode:
    request_mode = st.segmented_control(
        "Request mode",
        ["Random", "Shelf ID", "All four"],
        default="Random",
        key="warehouse_request_mode",
        format_func={
            "Random": "Before vs. after",
            "Shelf ID": "Shelf request",
            "All four": "All four policies",
        }.__getitem__,
        help="Compare one policy, request shelves, or watch all four policies on the same episode.",
        width="stretch",
    )
with description:
    if request_mode == "Shelf ID":
        st.markdown("**Request shelves by ID**")
        st.caption(
            "Choose a robot, then click a shelf on the grid or pick its ID from the list. "
            "Press Play to watch that algorithm's saved policy."
        )
    elif request_mode == "All four":
        st.markdown("**Same episode, four policies**")
        st.caption(
            "Q-learning, SARSA, REINFORCE, and PPO start from the same layout. "
            "Press Play to watch which robots collect the requested shelves, "
            "take them to a workstation, and return them to storage."
        )
    else:
        st.markdown("**Compare before and after training**")
        st.caption(
            "The after-training panel plays that algorithm's best tuned policy: "
            "the selected trial, and the training seed with the highest validation return. "
            "Both panels use the tiny warehouse."
        )

if request_mode == "Shelf ID":
    show_shelf_request()
elif request_mode == "All four":
    show_all_four()
else:
    show_warehouse()
