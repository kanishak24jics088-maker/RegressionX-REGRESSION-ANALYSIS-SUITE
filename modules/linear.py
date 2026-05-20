import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

DATASETS = {
    "House Size vs Price": {
        "x_label": "House Size (sq ft)",
        "y_label": "Price ($1000s)",
        "x": [650,800,900,1050,1200,1350,1500,1700,1900,2100,2300,2600,2900,3200,3500],
        "y": [70,85,92,110,128,145,162,185,205,230,252,290,330,370,410],
    },
    "Study Hours vs Score": {
        "x_label": "Study Hours",
        "y_label": "Exam Score",
        "x": [1,2,2.5,3,3.5,4,4.5,5,5.5,6,7,8,9,10,11],
        "y": [40,48,52,58,63,68,72,76,80,83,88,91,94,96,98],
    },
    "Age vs Salary": {
        "x_label": "Age (years)",
        "y_label": "Salary ($1000s)",
        "x": [22,24,26,28,30,32,35,38,40,43,46,50,54,58,62],
        "y": [38,42,48,54,60,67,78,88,95,105,115,128,138,145,150],
    },
    "Ad Spend vs Revenue": {
        "x_label": "Ad Spend ($1000s)",
        "y_label": "Revenue ($1000s)",
        "x": [5,8,10,12,15,18,20,25,30,35,40,45,50,60,70],
        "y": [22,30,36,42,52,62,70,88,105,122,138,155,170,200,230],
    },
}

PBG = "#0f0f13"; PPP = "#0f0f13"; GC = "#1e1e2a"; TC = "#aaaacc"
AC = "#00e5a0"; LC = "#ff6b6b"

def show():
    st.markdown("<div class='hero-title'>Linear <span class='hero-accent'>Regression</span></div>", unsafe_allow_html=True)
    st.markdown("<div class='hero-sub'>One variable predicting another — with live slider predictions.</div>", unsafe_allow_html=True)

    col_opts, col_main = st.columns([1, 3], gap="large")

    with col_opts:
        st.markdown("<div class='section-header'>Dataset</div>", unsafe_allow_html=True)
        ds_name = st.selectbox("Dataset", list(DATASETS.keys()), label_visibility="collapsed")
        ds = DATASETS[ds_name]
        x_arr = np.array(ds["x"], dtype=float)
        y_arr = np.array(ds["y"], dtype=float)
        xl, yl = ds["x_label"], ds["y_label"]

        model = LinearRegression().fit(x_arr.reshape(-1,1), y_arr)
        y_pred = model.predict(x_arr.reshape(-1,1))
        r2 = r2_score(y_arr, y_pred)
        rmse = np.sqrt(mean_squared_error(y_arr, y_pred))
        residuals = y_arr - y_pred

        st.markdown("<div class='section-header' style='margin-top:1.2rem;'>Live Prediction</div>", unsafe_allow_html=True)
        xmin, xmax = float(x_arr.min()), float(x_arr.max())
        xrange = xmax - xmin
        step = max(round(xrange / 100, 1), 0.1)
        sv = st.slider(xl, min_value=round(xmin - xrange*0.1,1),
                       max_value=round(xmax + xrange*0.2,1),
                       value=round((xmin+xmax)/2, 1), step=step)
        pred_y = model.predict([[sv]])[0]

        st.markdown("<div class='section-header' style='margin-top:1.2rem;'>Metrics</div>", unsafe_allow_html=True)
        st.metric("R² Score", f"{r2:.4f}")
        st.metric("RMSE", f"{rmse:.2f}")
        st.metric("Slope (m)", f"{model.coef_[0]:.4f}")
        st.metric("Intercept (b)", f"{model.intercept_:.4f}")

    with col_main:
        # Scatter + line
        st.markdown("<div class='section-header'>Scatter Plot + Regression Line</div>", unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x_arr, y=y_arr, mode='markers',
            marker=dict(color=AC, size=9, opacity=0.85, line=dict(color="#007755", width=1)),
            name="Data points",
            hovertemplate=f"<b>{xl}</b>: %{{x}}<br><b>{yl}</b>: %{{y}}<extra></extra>"))
        xl_line = np.linspace(xmin - xrange*0.1, xmax + xrange*0.2, 300)
        yl_line = model.predict(xl_line.reshape(-1,1))
        fig.add_trace(go.Scatter(x=xl_line, y=yl_line, mode='lines',
            line=dict(color=LC, width=2.5), name="Regression line"))
        fig.add_trace(go.Scatter(x=[sv], y=[pred_y], mode='markers',
            marker=dict(color="#ffe066", size=14, symbol='star', line=dict(color="#cc9900", width=2)),
            name="Your prediction",
            hovertemplate=f"<b>Predicted {yl}</b>: {pred_y:.2f}<extra></extra>"))
        fig.add_vline(x=sv, line_dash="dot", line_color="#ffe066", opacity=0.35)
        fig.add_hline(y=pred_y, line_dash="dot", line_color="#ffe066", opacity=0.35)
        fig.update_layout(paper_bgcolor=PBG, plot_bgcolor=PPP,
            font=dict(color=TC, family="DM Sans"),
            xaxis=dict(title=xl, gridcolor=GC, zeroline=False),
            yaxis=dict(title=yl, gridcolor=GC, zeroline=False),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=12)),
            margin=dict(l=20,r=20,t=20,b=20), height=370)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(f"""
        <div class='insight-box'>⭐ At <b>{xl} = {sv}</b> → predicted <b>{yl} ≈ {pred_y:.2f}</b></div>
        """, unsafe_allow_html=True)

        # Residual plot
        st.markdown("<div class='section-header' style='margin-top:1.5rem;'>Residual Plot</div>", unsafe_allow_html=True)
        std_res = np.std(residuals)
        colors = [AC if abs(r) < std_res else LC for r in residuals]
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=y_pred, y=residuals, mode='markers',
            marker=dict(color=colors, size=9, opacity=0.85),
            hovertemplate="<b>Fitted</b>: %{x:.2f}<br><b>Residual</b>: %{y:.2f}<extra></extra>",
            name="Residuals"))
        fig2.add_hline(y=0, line_color="#555", line_dash="dash", line_width=1.5)
        fig2.update_layout(paper_bgcolor=PBG, plot_bgcolor=PPP,
            font=dict(color=TC, family="DM Sans"),
            xaxis=dict(title="Fitted Values", gridcolor=GC, zeroline=False),
            yaxis=dict(title="Residuals", gridcolor=GC, zeroline=False),
            showlegend=False, margin=dict(l=20,r=20,t=20,b=20), height=260)
        st.plotly_chart(fig2, use_container_width=True)

        # Auto insights
        st.markdown("<div class='section-header'>Auto Insights</div>", unsafe_allow_html=True)
        direction = "increases" if model.coef_[0] > 0 else "decreases"
        fit = "excellent" if r2>0.9 else ("good" if r2>0.7 else ("moderate" if r2>0.5 else "weak"))
        st.markdown(f"""
        <div class='insight-box'>📐 <b>Equation:</b> {yl} = {model.coef_[0]:.3f} × {xl} + ({model.intercept_:.3f})</div>
        <div class='insight-box'>📊 <b>R² = {r2:.4f}</b> — <b>{fit}</b> fit · model explains {r2*100:.1f}% of variance</div>
        <div class='insight-box'>📈 Every 1-unit increase in <b>{xl}</b> → {yl} {direction} by <b>{abs(model.coef_[0]):.3f}</b></div>
        <div class='insight-box'>🔴 Red residual dots = prediction errors larger than 1 standard deviation</div>
        """, unsafe_allow_html=True)

        with st.expander("📋 View raw data table"):
            df = pd.DataFrame({xl: x_arr, yl: y_arr,
                "Predicted": y_pred.round(2), "Residual": residuals.round(2)})
            st.dataframe(df, use_container_width=True)
