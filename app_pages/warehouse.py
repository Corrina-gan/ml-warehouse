import streamlit as st

from app_pages.shelf_request import show_shelf_request
from app_pages.warehouse_view import show_warehouse

description, mode = st.columns([3, 2], vertical_alignment="center")
with mode:
    request_mode = st.segmented_control(
        "Request mode",
        ["Random", "Shelf ID"],
        default="Random",
        key="warehouse_request_mode",
        format_func={
            "Random": "Random (Before vs. After)",
            "Shelf ID": "Shelf request",
        }.__getitem__,
        help="Choose a training comparison or request shelves by ID.",
        width="stretch",
    )
with description:
    if request_mode == "Shelf ID":
        st.markdown("**Request shelves by ID**")
        st.caption(
            "The robots play that algorithm's best tuned policy. "
            "Choose No to let the warehouse pick the shelves, or Yes to choose the robot and the shelf IDs. Then press Play."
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
else:
    show_warehouse()
