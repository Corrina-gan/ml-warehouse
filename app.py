import streamlit as st

# Set the app title, icon, and layout. Open the sidebar on startup.
st.set_page_config(
    page_title="Warehouse robots",
    page_icon=":material/warehouse:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# List the pages in the order they appear in the sidebar.
page = st.navigation(
    [
        st.Page(
            "app_pages/analysis.py",
            title="Exploratory data analysis",
            icon=":material/query_stats:",
            default=True,
        ),
        st.Page(
            "app_pages/warehouse.py",
            title="Warehouse simulation",
            icon=":material/warehouse:",
        ),
        st.Page(
            "app_pages/results.py",
            title="Results and comparison",
            icon=":material/leaderboard:",
        ),
        st.Page(
            "app_pages/best_algorithm.py",
            title="Best Algorithm",
            icon=":material/trophy:",
        ),
        st.Page(
            "app_pages/reliability.py",
            title="Reliability checks",
            icon=":material/fact_check:",
        ),
        st.Page(
            "app_pages/tuning.py",
            title="Hyperparameter Tuning",
            icon=":material/tune:",
        ),
    ],
    position="sidebar",
)

st.html("""
<style>
/* Set the sidebar background to light gray. */
[data-testid="stSidebar"],
[data-testid="stSidebarContent"] {
    background-color: #F3F4F6;
}

/* Make each page tab taller, with larger text and more padding. */
[data-testid="stSidebarNav"] a {
    box-sizing: border-box;
    min-height: 48px;
    padding: 10px 14px;
    gap: 12px;
    margin-bottom: 4px;
    border-radius: 10px;
    color: #263241;
    font-size: 16px;
    font-weight: 500;
}

/* Use the tab's text size and color for its label. */
[data-testid="stSidebarNav"] a span {
    color: inherit;
    font-size: inherit;
}

/* Make Material icons easier to see. */
[data-testid="stSidebarNav"] a [data-testid="stIconMaterial"],
[data-testid="stSidebarNav"] a .material-symbols-rounded {
    font-size: 22px;
}

/* Give SVG icons the same size. */
[data-testid="stSidebarNav"] a svg {
    width: 22px;
    height: 22px;
    flex-shrink: 0;
}

/* Show a gray background when you point at another tab. */
[data-testid="stSidebarNav"] a:not([aria-current="page"]):hover,
[data-testid="stSidebarNav"] a:not([aria-current="page"]):focus-visible,
[data-testid="stSidebarNav"] a:not([aria-current="page"]):active {
    background-color: #E2E5E9 !important;
    color: #263241;
}

/* Style the selected tab like the Overview button. */
[data-testid="stSidebarNav"] a[aria-current="page"],
[data-testid="stSidebarNav"] a[aria-current="page"]:hover {
    background-color: #FFEBEB;
    box-shadow: inset 0 0 0 1px #FF4B4B;
    color: #FF4B4B;
    font-weight: 700;
}

/* Show a red outline when you navigate with the keyboard. */
[data-testid="stSidebarNav"] a:focus-visible {
    outline: 2px solid #FF4B4B;
    outline-offset: -2px;
}
</style>
""")

# Show the selected page's title and content.
st.title(page.title)
page.run()
