import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

PBG="#0f0f13"; PPP="#0f0f13"; GC="#1e1e2a"; TC="#aaaacc"; AC="#00e5a0"; LC="#ff6b6b"

def show():
    st.markdown("<div class='hero-title'>Upload Your <span class='hero-accent'>Data</span></div>", unsafe_allow_html=True)
    st.markdown("<div class='hero-sub'>Drop in your own CSV or Excel and run regression instantly.</div>", unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload CSV or Excel file", type=["csv","xlsx","xls"])

    if uploaded is None:
        st.markdown("""
        <div class='insight-box' style='margin-top:1rem;'>
            📂 <b>No file yet.</b> Upload a CSV or Excel file above to begin.
        </div>
        <div class='insight-box'>
            💡 Your file needs at least <b>2 numeric columns</b> — one for X (predictor), one for Y (outcome).
        </div>
        """, unsafe_allow_html=True)
        sample = pd.DataFrame({
            "SquareFootage": [800,1000,1200,1400,1600,1800,2000,2200,2400,2600],
            "Price_1000s":   [95,112,130,148,165,183,200,218,236,255]
        })
        st.download_button("⬇ Download Sample CSV", sample.to_csv(index=False).encode(), "sample_data.csv","text/csv")
        return

    try:
        df = pd.read_csv(uploaded) if uploaded.name.endswith(".csv") else pd.read_excel(uploaded)
    except Exception as e:
        st.error(f"Could not read file: {e}")
        return

    st.success(f"✅ Loaded **{uploaded.name}** — {df.shape[0]} rows × {df.shape[1]} columns")
    with st.expander("Preview data"):
        st.dataframe(df.head(20), use_container_width=True)

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) < 2:
        st.error("Need at least 2 numeric columns.")
        return

    c1,c2 = st.columns(2)
    with c1:
        x_col = st.selectbox("X — Predictor (independent variable)", num_cols, index=0)
    with c2:
        y_opts = [c for c in num_cols if c != x_col]
        y_col  = st.selectbox("Y — Outcome (dependent variable)", y_opts, index=0)

    sub = df[[x_col,y_col]].dropna()
    if len(sub) < 5:
        st.warning("Not enough rows (need at least 5). Check for missing values.")
        return

    x_arr = sub[x_col].values.astype(float)
    y_arr = sub[y_col].values.astype(float)
    model = LinearRegression().fit(x_arr.reshape(-1,1), y_arr)
    y_pred = model.predict(x_arr.reshape(-1,1))
    r2 = r2_score(y_arr, y_pred)
    rmse = np.sqrt(mean_squared_error(y_arr, y_pred))
    residuals = y_arr - y_pred

    m1,m2,m3,m4 = st.columns(4)
    m1.metric("R² Score",   f"{r2:.4f}")
    m2.metric("RMSE",       f"{rmse:.2f}")
    m3.metric("Slope (m)",  f"{model.coef_[0]:.4f}")
    m4.metric("Intercept",  f"{model.intercept_:.4f}")

    xmin,xmax = float(x_arr.min()), float(x_arr.max())
    ext = (xmax-xmin)*0.2
    step = max(round((xmax-xmin)/100, 2), 0.01)
    sv = st.slider(f"Adjust {x_col} for live prediction",
                   min_value=round(xmin-ext,2), max_value=round(xmax+ext,2),
                   value=round((xmin+xmax)/2,2), step=step)
    pred_y = model.predict([[sv]])[0]
    st.markdown(f"""<div class='insight-box'>⭐ At <b>{x_col} = {sv}</b> → predicted <b>{y_col} ≈ {pred_y:.4f}</b></div>""",
                unsafe_allow_html=True)

    tab1,tab2 = st.tabs(["📈 Scatter + Line","📉 Residuals"])
    with tab1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x_arr,y=y_arr,mode='markers',
            marker=dict(color=AC,size=8,opacity=0.7),name="Data",
            hovertemplate=f"<b>{x_col}</b>: %{{x}}<br><b>{y_col}</b>: %{{y}}<extra></extra>"))
        xl2 = np.linspace(xmin-ext, xmax+ext, 300)
        fig.add_trace(go.Scatter(x=xl2,y=model.predict(xl2.reshape(-1,1)),mode='lines',
            line=dict(color=LC,width=2.5),name="Regression line"))
        fig.add_trace(go.Scatter(x=[sv],y=[pred_y],mode='markers',
            marker=dict(color="#ffe066",size=14,symbol='star'),name="Prediction"))
        fig.add_vline(x=sv, line_dash="dot", line_color="#ffe066", opacity=0.35)
        fig.add_hline(y=pred_y, line_dash="dot", line_color="#ffe066", opacity=0.35)
        fig.update_layout(paper_bgcolor=PBG,plot_bgcolor=PPP,
            font=dict(color=TC),height=370,
            xaxis=dict(title=x_col,gridcolor=GC,zeroline=False),
            yaxis=dict(title=y_col,gridcolor=GC,zeroline=False),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
            margin=dict(l=20,r=20,t=20,b=20))
        st.plotly_chart(fig, use_container_width=True)
    with tab2:
        clrs=[AC if abs(r)<np.std(residuals) else LC for r in residuals]
        fig2=go.Figure()
        fig2.add_trace(go.Scatter(x=y_pred,y=residuals,mode='markers',
            marker=dict(color=clrs,size=8,opacity=0.8),
            hovertemplate="Fitted: %{x:.2f}<br>Residual: %{y:.2f}<extra></extra>"))
        fig2.add_hline(y=0,line_color="#555",line_dash="dash",line_width=1.5)
        fig2.update_layout(paper_bgcolor=PBG,plot_bgcolor=PPP,
            font=dict(color=TC),height=330,
            xaxis=dict(title="Fitted Values",gridcolor=GC,zeroline=False),
            yaxis=dict(title="Residuals",gridcolor=GC),
            showlegend=False,margin=dict(l=20,r=20,t=20,b=20))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("<div class='section-header'>Auto Insights</div>", unsafe_allow_html=True)
    direction="increases" if model.coef_[0]>0 else "decreases"
    fit="excellent" if r2>0.9 else ("good" if r2>0.7 else ("moderate" if r2>0.5 else "weak"))
    st.markdown(f"""
    <div class='insight-box'>📊 <b>R² = {r2:.4f}</b> — <b>{fit}</b> fit · {r2*100:.1f}% of variance explained</div>
    <div class='insight-box'>📐 Equation: <b>{y_col}</b> = {model.coef_[0]:.4f} × <b>{x_col}</b> + ({model.intercept_:.4f})</div>
    <div class='insight-box'>📈 1-unit increase in <b>{x_col}</b> → {y_col} {direction} by <b>{abs(model.coef_[0]):.4f}</b></div>
    """, unsafe_allow_html=True)
