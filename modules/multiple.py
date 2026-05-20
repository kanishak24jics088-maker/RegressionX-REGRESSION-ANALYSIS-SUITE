import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler

PBG="#0f0f13"; PPP="#0f0f13"; GC="#1e1e2a"; TC="#aaaacc"; AC="#00e5a0"; LC="#ff6b6b"
np.random.seed(42); N=120

def _make_ds():
    return {
        "House Price Predictor": {
            "desc": "Predict house price from size, bedrooms, and age.",
            "feats": {
                "Size (sq ft)": np.random.randint(600,4000,N).astype(float),
                "Bedrooms":     np.random.randint(1,6,N).astype(float),
                "House Age":    np.random.randint(0,50,N).astype(float),
            },
            "target": "Price ($1000s)",
            "fn": lambda d: 0.08*d["Size (sq ft)"]+15*d["Bedrooms"]-1.2*d["House Age"]+30+np.random.normal(0,18,N),
            "sliders": {"Size (sq ft)":(600,4000,1500,50),"Bedrooms":(1,6,3,1),"House Age":(0,50,10,1)},
        },
        "Student Performance": {
            "desc": "Predict exam score from study hours, sleep, and attendance.",
            "feats": {
                "Study Hours":   np.random.uniform(1,12,N),
                "Sleep Hours":   np.random.uniform(4,10,N),
                "Attendance (%)":np.random.uniform(40,100,N),
            },
            "target": "Exam Score",
            "fn": lambda d: 5*d["Study Hours"]+2.5*d["Sleep Hours"]+0.35*d["Attendance (%)"]+np.random.normal(0,5,N),
            "sliders": {"Study Hours":(1,12,6,1),"Sleep Hours":(4,10,7,1),"Attendance (%)":(40,100,80,5)},
        },
        "Sales Revenue": {
            "desc": "Predict revenue from ad spend, store count, and discount.",
            "feats": {
                "Ad Spend ($k)": np.random.uniform(5,100,N),
                "Store Count":   np.random.randint(1,50,N).astype(float),
                "Discount (%)":  np.random.uniform(0,40,N),
            },
            "target": "Revenue ($k)",
            "fn": lambda d: 2.8*d["Ad Spend ($k)"]+4.5*d["Store Count"]-1.2*d["Discount (%)"]+20+np.random.normal(0,12,N),
            "sliders": {"Ad Spend ($k)":(5,100,40,5),"Store Count":(1,50,20,1),"Discount (%)":(0,40,10,1)},
        },
    }

DATASETS = _make_ds()

def show():
    st.markdown("<div class='hero-title'>Multiple <span class='hero-accent'>Regression</span></div>", unsafe_allow_html=True)
    st.markdown("<div class='hero-sub'>Multiple variables · one powerful prediction.</div>", unsafe_allow_html=True)

    left, right = st.columns([1,3], gap="large")

    with left:
        st.markdown("<div class='section-header'>Dataset</div>", unsafe_allow_html=True)
        ds_name = st.selectbox("Dataset", list(DATASETS.keys()), label_visibility="collapsed")
        ds = DATASETS[ds_name]
        feats = ds["feats"]
        target = ds["target"]
        df = pd.DataFrame(feats)
        raw = ds["fn"](feats)
        df[target] = np.maximum(raw, 0)
        X = df[list(feats.keys())].values
        y = df[target].values
        model = LinearRegression().fit(X, y)
        y_pred = model.predict(X)
        r2 = r2_score(y, y_pred)
        rmse = np.sqrt(mean_squared_error(y, y_pred))

        st.markdown("<div class='section-header' style='margin-top:1.2rem;'>Adjust Inputs</div>", unsafe_allow_html=True)
        user_vals = {}
        for feat,(mn,mx,default,step) in ds["sliders"].items():
            user_vals[feat] = st.slider(feat, float(mn), float(mx), float(default), float(step))
        user_X = np.array([[user_vals[f] for f in feats.keys()]])
        prediction = model.predict(user_X)[0]

        st.markdown("<div class='section-header' style='margin-top:1.2rem;'>Metrics</div>", unsafe_allow_html=True)
        st.metric("R² Score", f"{r2:.4f}")
        st.metric("RMSE", f"{rmse:.2f}")
        st.metric("Prediction", f"{prediction:.2f}")

    with right:
        st.markdown(f"""
        <div class='insight-box'>⭐ With your inputs → predicted <b>{target} = {prediction:.2f}</b></div>
        """, unsafe_allow_html=True)

        tab1, tab2, tab3 = st.tabs(["📊 Actual vs Predicted", "🏋 Feature Importance", "📉 Residuals"])

        with tab1:
            fig = go.Figure()
            mn2, mx2 = y.min(), y.max()
            fig.add_trace(go.Scatter(x=[mn2,mx2], y=[mn2,mx2], mode='lines',
                line=dict(color="#444", width=1.5, dash='dash'), name="Perfect fit"))
            fig.add_trace(go.Scatter(x=y, y=y_pred, mode='markers',
                marker=dict(color=AC, size=7, opacity=0.65, line=dict(color="#007755",width=0.5)),
                name="Predictions",
                hovertemplate=f"<b>Actual</b>: %{{x:.1f}}<br><b>Predicted</b>: %{{y:.1f}}<extra></extra>"))
            fig.add_trace(go.Scatter(x=[prediction], y=[prediction], mode='markers',
                marker=dict(color="#ffe066", size=14, symbol='star'), name="Your input"))
            fig.update_layout(paper_bgcolor=PBG, plot_bgcolor=PPP,
                font=dict(color=TC), height=350,
                xaxis=dict(title=f"Actual {target}", gridcolor=GC, zeroline=False),
                yaxis=dict(title=f"Predicted {target}", gridcolor=GC, zeroline=False),
                legend=dict(bgcolor="rgba(0,0,0,0)"),
                margin=dict(l=20,r=20,t=20,b=20))
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            scaler = StandardScaler()
            X_sc = scaler.fit_transform(X)
            coefs = LinearRegression().fit(X_sc, y).coef_
            feat_names = list(feats.keys())
            clrs = [AC if c>0 else LC for c in coefs]
            fig2 = go.Figure(go.Bar(
                x=coefs, y=feat_names, orientation='h',
                marker_color=clrs,
                text=[f"{c:+.3f}" for c in coefs],
                textposition='outside', textfont=dict(color=TC, size=12)))
            fig2.add_vline(x=0, line_color="#555", line_width=1)
            fig2.update_layout(paper_bgcolor=PBG, plot_bgcolor=PPP,
                font=dict(color=TC), height=260,
                xaxis=dict(title="Standardized Coefficient", gridcolor=GC, zeroline=False),
                yaxis=dict(gridcolor=GC),
                margin=dict(l=20,r=80,t=20,b=20), showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)
            st.markdown(f"""
            <div class='insight-box'>🟢 <b>Green</b> = positive effect on {target} &nbsp;|&nbsp; 🔴 <b>Red</b> = negative effect</div>
            """, unsafe_allow_html=True)

        with tab3:
            residuals = y - y_pred
            fig3 = go.Figure()
            fig3.add_trace(go.Histogram(x=residuals, nbinsx=25,
                marker_color=AC, opacity=0.75, name="Residuals"))
            fig3.add_vline(x=0, line_color=LC, line_dash="dash", line_width=2)
            fig3.update_layout(paper_bgcolor=PBG, plot_bgcolor=PPP,
                font=dict(color=TC), height=260,
                xaxis=dict(title="Residual", gridcolor=GC, zeroline=False),
                yaxis=dict(title="Count", gridcolor=GC),
                margin=dict(l=20,r=20,t=20,b=20), showlegend=False)
            st.plotly_chart(fig3, use_container_width=True)
            st.markdown(f"""
            <div class='insight-box'>Mean residual: <b>{residuals.mean():.3f}</b> · Std: <b>{residuals.std():.3f}</b> — ideally centered at 0</div>
            """, unsafe_allow_html=True)

        # Equation
        st.markdown("<div class='section-header' style='margin-top:1rem;'>Model Equation</div>", unsafe_allow_html=True)
        terms = " + ".join([f"({model.coef_[i]:.3f} × {f})" for i,f in enumerate(feat_names)])
        st.markdown(f"""
        <div class='insight-box' style='font-family:Space Mono,monospace; font-size:12px; line-height:1.9;'>
            <b>{target}</b> = {terms} + ({model.intercept_:.3f})
        </div>""", unsafe_allow_html=True)

        with st.expander("📋 View sample data"):
            st.dataframe(df.head(20).round(2), use_container_width=True)
