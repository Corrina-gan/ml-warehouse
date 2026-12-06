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
            "Shelf ID": "Single Shelf (Shelf ID)",
        }.__getitem__,
        help="Choose a training comparison or follow one specific shelf.",
        width="stretch",
    )
with description:
    if request_mode == "Shelf ID":
        st.markdown("**Follow one shelf**")
        st.caption("Choose a shelf ID, request it, then press Play to watch the trained robots attempt the delivery.")
    else:
        st.markdown("**Compare before and after training**")
        st.caption("Choose an algorithm and press Play. Both teams start with the same robot positions and shelf requests.")

if request_mode == "Shelf ID":
    show_shelf_request()
else:
    show_warehouse()
