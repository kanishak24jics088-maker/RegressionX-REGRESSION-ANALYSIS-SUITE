import streamlit as st
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

st.set_page_config(
    page_title="RegressionX · DataVerse",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:ital,wght@0,300;0,400;0,500;0,600;1,300&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

section[data-testid="stSidebar"] {
    background: #0f0f13;
    border-right: 1px solid #2a2a35;
}
section[data-testid="stSidebar"] * { color: #e0e0e8 !important; }
section[data-testid="stSidebar"] .stRadio label {
    font-family: 'Space Mono', monospace;
    font-size: 13px;
    letter-spacing: 0.03em;
    padding: 4px 0;
}
section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] {
    gap: 4px;
}

.main .block-container { padding: 2rem 2.5rem; max-width: 1200px; }
h1, h2, h3 { font-family: 'Space Mono', monospace; }

div[data-testid="metric-container"] {
    background: #1a1a24;
    border: 1px solid #2a2a35;
    border-radius: 12px;
    padding: 1rem 1.25rem;
}
div[data-testid="metric-container"] label {
    color: #888 !important;
    font-size: 11px;
    font-family: 'Space Mono', monospace;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
    color: #00e5a0 !important;
    font-family: 'Space Mono', monospace;
    font-size: 1.5rem;
}
div[data-testid="stSlider"] label {
    font-family: 'Space Mono', monospace;
    font-size: 12px;
    color: #aaa;
    letter-spacing: 0.04em;
}
.stButton > button {
    background: #00e5a0;
    color: #0f0f13;
    border: none;
    border-radius: 8px;
    font-family: 'Space Mono', monospace;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.05em;
    padding: 0.5rem 1.5rem;
    transition: all 0.2s;
}
.stButton > button:hover { background: #00c080; transform: translateY(-1px); }
.stTabs [data-baseweb="tab"] {
    font-family: 'Space Mono', monospace;
    font-size: 12px;
    letter-spacing: 0.05em;
}
.section-header {
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #00e5a0;
    margin-bottom: 1rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid #2a2a35;
}
.hero-title {
    font-family: 'Space Mono', monospace;
    font-size: 2.4rem;
    font-weight: 700;
    color: #ffffff;
    line-height: 1.1;
    margin-bottom: 0.4rem;
}
.hero-accent { color: #00e5a0; }
.hero-sub {
    font-size: 15px;
    color: #888;
    margin-bottom: 2rem;
    font-weight: 300;
}
.insight-box {
    background: #1a1a24;
    border: 1px solid #2a2a35;
    border-left: 3px solid #00e5a0;
    border-radius: 8px;
    padding: 0.9rem 1.1rem;
    margin: 0.5rem 0;
    font-size: 14px;
    color: #ccc;
    line-height: 1.6;
}
.insight-box b { color: #00e5a0; font-family: 'Space Mono', monospace; }

.theory-card {
    background: #1a1a24;
    border: 1px solid #2a2a35;
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1.2rem;
}
.theory-card h3 {
    font-family: 'Space Mono', monospace;
    font-size: 15px;
    color: #00e5a0;
    margin: 0 0 0.6rem 0;
}
.theory-card p {
    color: #bbb;
    font-size: 14px;
    line-height: 1.8;
    margin: 0 0 0.6rem 0;
}
.theory-card .formula {
    background: #0f0f13;
    border: 1px solid #2a2a35;
    border-radius: 6px;
    padding: 0.6rem 1rem;
    font-family: 'Space Mono', monospace;
    font-size: 12px;
    color: #ffe066;
    margin: 0.8rem 0;
    white-space: pre-wrap;
    line-height: 1.8;
}
.theory-tag {
    display: inline-block;
    background: #0f2a1e;
    color: #00e5a0;
    font-size: 11px;
    font-family: 'Space Mono', monospace;
    padding: 2px 10px;
    border-radius: 999px;
    margin: 2px 3px 8px 0;
    border: 1px solid #00e5a030;
}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("""
    <div style='padding:1.2rem 0 1.5rem; border-bottom:1px solid #2a2a35; margin-bottom:1.5rem;'>
        <div style='font-family:Space Mono,monospace; font-size:1.2rem; font-weight:700; color:#00e5a0;'>RegressionX</div>
        <div style='font-size:11px; color:#555; margin-top:3px; letter-spacing:0.08em;'>REGRESSION ANALYSIS SUITE</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigate",
        [
            "🏠  Home",
            "📈  Linear Regression",
            "🔢  Multiple Regression",
            "🔬  Outlier Detector",
            "📂  Upload Your Data",
            "📖  Theory Guide",
        ],
        label_visibility="collapsed"
    )

    st.markdown("""
    <div style='margin-top:2rem; padding-top:1rem; border-top:1px solid #1e1e2a;
                font-size:11px; color:#444; font-family:Space Mono,monospace;'>
        DataVerse · v2.0
    </div>
    """, unsafe_allow_html=True)

# ── Page routing ────────────────────────────────────────────
if "Home" in page:
    from modules import home
    home.show()
elif "Linear" in page:
    from modules import linear
    linear.show()
elif "Multiple" in page:
    from modules import multiple
    multiple.show()
elif "Outlier" in page:
    from modules import outlier
    outlier.show()
elif "Upload" in page:
    from modules import upload
    upload.show()
elif "Theory" in page:
    from modules import theory
    theory.show()
