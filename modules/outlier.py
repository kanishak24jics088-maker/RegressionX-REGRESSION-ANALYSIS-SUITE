import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

PBG="#0f0f13"; PPP="#0f0f13"; GC="#1e1e2a"; TC="#aaaacc"; AC="#00e5a0"; OC="#ff6b6b"
np.random.seed(7)
N=100

DATASETS = {
    "Salaries ($)": np.concatenate([np.random.normal(65000,12000,90),[180000,210000,195000,200000,5000,8000,6000,185000,190000,7000]]),
    "Temperature (°C)": np.concatenate([np.random.normal(22,4,88),[-15,-18,48,51,55,49,-12,52,-20,50,-16,53]]),
    "Website Load Time (ms)": np.concatenate([np.random.normal(320,60,88),[2100,1900,2400,50,45,55,2200,2500,60,2000,2300,48]]),
    "Product Ratings (1-5)": np.concatenate([np.random.normal(3.8,0.5,90),[1.0,1.0,5.0,5.0,1.0,5.0,1.0,5.0,1.0,5.0]]),
}

def show():
    st.markdown("<div class='hero-title'>Outlier <span class='hero-accent'>Detector</span></div>", unsafe_allow_html=True)
    st.markdown("<div class='hero-sub'>Find the anomalies hiding in your data — boxplot, z-score, and IQR.</div>", unsafe_allow_html=True)

    left, right = st.columns([1,3], gap="large")

    with left:
        st.markdown("<div class='section-header'>Dataset</div>", unsafe_allow_html=True)
        ds_name = st.selectbox("Dataset", list(DATASETS.keys()), label_visibility="collapsed")
        data = DATASETS[ds_name]

        st.markdown("<div class='section-header' style='margin-top:1.2rem;'>Detection Method</div>", unsafe_allow_html=True)
        method = st.radio("Method", ["Z-Score", "IQR", "Both"], label_visibility="collapsed")

        st.markdown("<div class='section-header' style='margin-top:1.2rem;'>Z-Score Threshold</div>", unsafe_allow_html=True)
        z_thresh = st.slider("Threshold", 1.5, 4.0, 3.0, 0.1)

        # Compute
        z_scores = np.abs(stats.zscore(data))
        is_zscore = z_scores > z_thresh
        q1, q3 = np.percentile(data,25), np.percentile(data,75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5*iqr, q3 + 1.5*iqr
        is_iqr = (data < lower) | (data > upper)
        is_outlier = is_zscore if method=="Z-Score" else (is_iqr if method=="IQR" else (is_zscore|is_iqr))

        n_out = int(is_outlier.sum())
        pct = n_out / len(data) * 100

        st.markdown("<div class='section-header' style='margin-top:1.2rem;'>Summary</div>", unsafe_allow_html=True)
        st.metric("Total Points", len(data))
        st.metric("Outliers", f"{n_out} ({pct:.1f}%)")
        st.metric("Mean (all)", f"{data.mean():.2f}")
        st.metric("Mean (clean)", f"{data[~is_outlier].mean():.2f}")

    with right:
        tab1, tab2, tab3 = st.tabs(["📦 Box Plot", "📊 Distribution", "🔢 Z-Score View"])

        with tab1:
            fig = go.Figure()
            normal_y = data[~is_outlier]
            outlier_y = data[is_outlier]
            fig.add_trace(go.Box(y=data, name=ds_name,
                marker_color=AC, line_color=AC,
                fillcolor="rgba(0,229,160,0.1)",
                boxmean=True, boxpoints=False))
            fig.add_trace(go.Scatter(
                x=np.zeros(len(normal_y)), y=normal_y, mode='markers',
                marker=dict(color=AC, size=6, opacity=0.5), name="Normal",
                hovertemplate="Value: %{y:.2f}<extra></extra>"))
            if len(outlier_y) > 0:
                fig.add_trace(go.Scatter(
                    x=np.zeros(len(outlier_y)), y=outlier_y, mode='markers',
                    marker=dict(color=OC, size=11, symbol='x', line=dict(color="#cc3333",width=2)),
                    name=f"Outlier ({n_out})",
                    hovertemplate="⚠ Outlier: %{y:.2f}<extra></extra>"))
            fig.update_layout(paper_bgcolor=PBG, plot_bgcolor=PPP,
                font=dict(color=TC), height=380,
                yaxis=dict(title=ds_name, gridcolor=GC, zeroline=False),
                xaxis=dict(showticklabels=False),
                legend=dict(bgcolor="rgba(0,0,0,0)"),
                margin=dict(l=20,r=20,t=20,b=20))
            st.plotly_chart(fig, use_container_width=True)
            st.markdown(f"""
            <div class='insight-box'>📦 Q1: <b>{q1:.2f}</b> · Q3: <b>{q3:.2f}</b> · IQR: <b>{iqr:.2f}</b></div>
            <div class='insight-box'>📐 IQR fence: [<b>{lower:.2f}</b>, <b>{upper:.2f}</b>] — values outside = outliers</div>
            <div class='insight-box'>🔴 <b>{n_out}</b> outlier(s) found · removing them shifts mean by <b>{abs(data.mean()-data[~is_outlier].mean()):.2f}</b></div>
            """, unsafe_allow_html=True)

        with tab2:
            fig2 = go.Figure()
            fig2.add_trace(go.Histogram(x=data[~is_outlier], name="Normal",
                nbinsx=20, marker_color=AC, opacity=0.7))
            if len(data[is_outlier]) > 0:
                fig2.add_trace(go.Histogram(x=data[is_outlier], name="Outlier",
                    nbinsx=10, marker_color=OC, opacity=0.85))
            fig2.update_layout(barmode='overlay',
                paper_bgcolor=PBG, plot_bgcolor=PPP,
                font=dict(color=TC), height=360,
                xaxis=dict(title=ds_name, gridcolor=GC, zeroline=False),
                yaxis=dict(title="Count", gridcolor=GC),
                legend=dict(bgcolor="rgba(0,0,0,0)"),
                margin=dict(l=20,r=20,t=20,b=20))
            st.plotly_chart(fig2, use_container_width=True)

        with tab3:
            clrs = [OC if o else AC for o in is_zscore]
            fig3 = go.Figure()
            fig3.add_trace(go.Bar(x=np.arange(len(data)), y=z_scores,
                marker_color=clrs,
                hovertemplate="Index: %{x}<br>Z-score: %{y:.2f}<extra></extra>",
                name="Z-Score"))
            fig3.add_hline(y=z_thresh, line_color="#ffe066", line_dash="dash",
                annotation_text=f"Threshold = {z_thresh}",
                annotation_font_color="#ffe066")
            fig3.update_layout(paper_bgcolor=PBG, plot_bgcolor=PPP,
                font=dict(color=TC), height=360,
                xaxis=dict(title="Data Point Index", gridcolor=GC, zeroline=False),
                yaxis=dict(title="|Z-Score|", gridcolor=GC),
                showlegend=False, margin=dict(l=20,r=20,t=30,b=20))
            st.plotly_chart(fig3, use_container_width=True)
            st.markdown(f"""
            <div class='insight-box'>🟡 Points above the dashed line (z > <b>{z_thresh}</b>) are outliers by Z-score method</div>
            """, unsafe_allow_html=True)

        if n_out > 0:
            with st.expander(f"📋 View {n_out} outlier(s)"):
                flags = []
                for i in np.where(is_outlier)[0]:
                    if is_iqr[i] and is_zscore[i]: flags.append("IQR + Z-Score")
                    elif is_zscore[i]: flags.append("Z-Score")
                    else: flags.append("IQR")
                st.dataframe(pd.DataFrame({
                    "Index": np.where(is_outlier)[0],
                    "Value": data[is_outlier].round(3),
                    "Z-Score": z_scores[is_outlier].round(3),
                    "Detected By": flags
                }), use_container_width=True)
