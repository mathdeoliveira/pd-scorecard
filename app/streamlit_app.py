"""PD scorecard: web interface.

uv run streamlit run app/streamlit_app.py
"""

import streamlit as st

st.set_page_config(page_title="PD scorecard", page_icon=":material/insights:", layout="wide")

pages = [
    st.Page(
        "pages/model.py", title="Model", icon=":material/insights:", url_path="model", default=True
    ),
    st.Page(
        "pages/calibration.py",
        title="Calibration and price",
        icon=":material/straighten:",
        url_path="calibration",
    ),
    st.Page(
        "pages/portfolio.py",
        title="Portfolio and provisions",
        icon=":material/stacked_line_chart:",
        url_path="portfolio",
    ),
    st.Page(
        "pages/backtest.py",
        title="Backtest and outlook",
        icon=":material/compare_arrows:",
        url_path="backtest",
    ),
    st.Page(
        "pages/impact.py", title="Business impact", icon=":material/trending_up:", url_path="impact"
    ),
    st.Page(
        "pages/explain.py",
        title="Explain a decision",
        icon=":material/chat:",
        url_path="explain",
    ),
]
st.navigation(pages).run()
