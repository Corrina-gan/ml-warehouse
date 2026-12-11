"""Clickable warehouse grid. A shelf click reports that shelf's ID."""

import streamlit as st

_SHELF_GRID = st.components.v2.component(
    "shelf_click_grid",
    html="<div id='grid'></div>",
    js="""
export default function (component) {
  const { data, parentElement, setTriggerValue } = component
  const root = parentElement.querySelector("#grid")
  if (!root) return
  root.innerHTML = (data && data.html) || ""
  root.querySelectorAll(".shelf[data-code]").forEach((shelf) => {
    shelf.style.cursor = "pointer"
    shelf.onclick = () => setTriggerValue("shelf", shelf.getAttribute("data-code") + "|" + Date.now())
  })
}
""",
)


def shelf_click_grid(html, *, key, on_shelf_change):
    """Show the warehouse HTML and report the shelf ID when one is clicked."""
    return _SHELF_GRID(
        data={"html": html},
        key=key,
        height="content",
        on_shelf_change=on_shelf_change,
    )
