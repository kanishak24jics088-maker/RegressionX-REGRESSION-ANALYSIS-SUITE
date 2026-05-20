import streamlit as st

def show():
    st.markdown("""
    <div class='hero-title'>Regression<span class='hero-accent'>X</span></div>
    <div class='hero-sub'>Understand your data. Predict the future. Interactively.</div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Models", "2", "Linear & Multiple")
    with col2:
        st.metric("Visualizations", "8+", "Charts & Plots")
    with col3:
        st.metric("Outlier Methods", "3", "Z-Score · IQR · Box")
    with col4:
        st.metric("Upload Formats", "CSV / Excel", "Any dataset")

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")

    with c1:
        st.markdown("<div class='section-header'>What You Can Do</div>", unsafe_allow_html=True)
        st.markdown("""
        <div class='insight-box'>📈 <b>Linear Regression</b> — fit a line to your data, see live slider predictions</div>
        <div class='insight-box'>🔢 <b>Multiple Regression</b> — analyze how multiple variables together predict an outcome</div>
        <div class='insight-box'>🔬 <b>Outlier Detector</b> — boxplot + z-score + IQR to find anomalies visually</div>
        <div class='insight-box'>📂 <b>Upload Your Data</b> — drop in your own CSV/Excel and run regression instantly</div>
        <div class='insight-box'>📖 <b>Theory Guide</b> — learn every concept used in this app, with formulas</div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("<div class='section-header'>How to Use</div>", unsafe_allow_html=True)
        st.markdown("""
        <div class='insight-box'><b>Step 1</b> — Pick a module from the left sidebar</div>
        <div class='insight-box'><b>Step 2</b> — Choose a built-in sample dataset from the dropdown</div>
        <div class='insight-box'><b>Step 3</b> — Move the sliders and watch predictions update live</div>
        <div class='insight-box'><b>Step 4</b> — Read auto-generated insights below every chart</div>
        <div class='insight-box'><b>Step 5</b> — Open Theory Guide anytime to understand the math</div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'>Quick Start</div>", unsafe_allow_html=True)
    st.info("👈 Pick **Linear Regression** in the sidebar to see a live demo with sliders and charts.")
