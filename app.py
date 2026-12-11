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
            title="Warehouse overview",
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

page_intros = {
    "Warehouse overview": ("#0F766E", "Explore what the robots can do and how often random actions lead to a delivery."),
    "Warehouse simulation": ("#B45309", "Watch robots before and after training, click shelves to request them, or play all four policies from the same starting layout."),
    "Results and comparison": ("#1D4ED8", "Compare tuned policies on shared held-out episodes and inspect their validation and training results."),
    "Best Algorithm": ("#4338CA", "See which policy leads on the held-out test and which checkpoint earned the highest validation reward."),
    "Reliability checks": ("#9D174D", "Compare delivery performance by robot and shelf region, and inspect pickup and load errors."),
    "Hyperparameter Tuning": ("#6D28D9", "Explore the six configurations per algorithm and check how the selected settings performed on held-out episodes."),
}

if page.title in page_intros:
    accent, description = page_intros[page.title]
    st.html(f"""
    <style>
    .st-key-page_intro {{
        background: linear-gradient(110deg, color-mix(in srgb, {accent} 9%, transparent), transparent 76%);
        border: 1px solid color-mix(in srgb, {accent} 24%, transparent);
        border-inline-start: 5px solid {accent};
        border-radius: 18px;
        padding: clamp(18px, 3vw, 34px);
        margin-bottom: 0.8rem;
    }}
    .st-key-page_intro h1 {{
        padding: 0;
        font-size: clamp(1.8rem, 3vw, 2.85rem);
        line-height: 1.12;
        letter-spacing: -0.035em;
    }}
    .st-key-page_intro p {{ max-width: 66ch; margin-bottom: 0; }}
    [class*="st-key-dashboard_panel_"] {{
        border-radius: 16px;
        padding: clamp(14px, 1.75vw, 24px);
        border-top: 2px solid color-mix(in srgb, {accent} 62%, transparent);
        margin-block: 0.35rem;
    }}
    [class*="st-key-dashboard_panel_"] :is(h2, h3) {{ padding-top: 0; }}
    </style>
    """)
    with st.container(key="page_intro"):
        st.title(page.title, anchor=False)
        st.write(description)
else:
    st.title(page.title)
page.run()
