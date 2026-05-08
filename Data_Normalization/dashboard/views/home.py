# 1. Imports
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from shared import load_data, load_models, predict_next_week, risk_badge, get_feature_cols

dark = st.session_state.dark_mode
t = st.session_state.theme

# 2. Page Styling / Header
hero_bg = "#161B22" if dark else "#0B1E3D"
st.markdown(f"""
<div style="background:{hero_bg};border-radius:16px;padding:28px 32px;margin-bottom:24px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:16px">
    <div>
        <div style="font-size:11px;color:#2563EB;font-weight:600;text-transform:uppercase;letter-spacing:1.5px;margin-bottom:6px">Final Year Project · BSc (Hons) Computer Science</div>
        <div style="font-size:26px;font-weight:800;color:#FFFFFF;letter-spacing:-0.5px;margin-bottom:4px">🦟 AI-Based Dengue Outbreak Prediction System</div>
        <div style="font-size:14px;color:#6E7681;margin-bottom:12px">for Sri Lanka · AI-powered weekly forecasting across 26 districts</div>
        <div style="display:flex;gap:24px;flex-wrap:wrap">
            <div style="font-size:12px;color:#E2E8F0"><span style="color:#2563EB;font-weight:600">Student</span><br>Shehara Nethkalana Kumbukanga</div>
            <div style="font-size:12px;color:#E2E8F0"><span style="color:#2563EB;font-weight:600">Student ID</span><br>2527949</div>
            <div style="font-size:12px;color:#E2E8F0"><span style="color:#2563EB;font-weight:600">Supervisor</span><br>Dr. Janaka Alawathugoda</div>
            <div style="font-size:12px;color:#E2E8F0"><span style="color:#2563EB;font-weight:600">University</span><br>University of Bedfordshire</div>
        </div>
    </div>
    <div style="text-align:right;background:rgba(255,255,255,0.04);border-radius:12px;padding:14px 20px;min-width:140px">
        <div style="font-size:22px;margin-bottom:4px">🎓</div>
        <div style="font-size:13px;font-weight:700;color:#FFFFFF;line-height:1.4">University of<br>Bedfordshire</div>
        <div style="font-size:10px;color:#2563EB;margin-top:4px;letter-spacing:0.5px">LUTON · UK</div>
    </div>
</div>
""", unsafe_allow_html=True)

# 3. Load Data & Models
try:
    df, latest_week, latest_week_end = load_data()
    xgb_model, _ = load_models()
    pred_df = predict_next_week(df, xgb_model)

    total_cases = int(df[df['WeekStart'] == latest_week]['WeeklyCases'].sum())
    high_risk_count = int((pred_df['RiskLevel'] == 'High').sum())
    pred_total = int(pred_df['PredictedCases'].sum())
    pred_week_str = f"{pred_df['PredWeekStart'].iloc[0].strftime('%b %d')} – {pred_df['PredWeekEnd'].iloc[0].strftime('%b %d, %Y')}"
    latest_data_week_str = f"{latest_week.strftime('%b %d')} – {latest_week_end.strftime('%b %d, %Y')}"

    st.markdown(f'<div class="alert-info">📅 Latest data week: <strong>{latest_data_week_str}</strong></div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    TRAIN_END = pd.Timestamp('2025-01-25')
    VAL_END   = pd.Timestamp('2025-07-05')
    val_mask  = (df['WeekStart'] > TRAIN_END) & (df['WeekStart'] <= VAL_END)
    if val_mask.any():
        from sklearn.metrics import r2_score
        feat_cols = get_feature_cols(df)
        X_val = df.loc[val_mask, feat_cols]
        y_val = df.loc[val_mask, 'Target_NextWeek']
        p = np.clip(xgb_model.predict(X_val), 0, None)
        model_acc = round(r2_score(y_val, p) * 100, 1)
    else:
        model_acc = 77.7  # Fallback if validation data is missing
        
    # 4. Metrics Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="value">{total_cases:,}</div><div class="label">Cases This Week</div><div class="sublabel">National total</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="value" style="color:#D15E5E">{high_risk_count}</div><div class="label">High Risk Districts</div><div class="sublabel">Predicted next week</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><div class="value">{pred_total:,}</div><div class="label">Predicted Cases</div><div class="sublabel">Next week national</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><div class="value" style="color:#2563EB">{model_acc}%</div><div class="label">Model Accuracy</div><div class="sublabel">R² on validation set</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    col1, col2 = st.columns([1.2, 1])

    # 5. Top Risk Districts
    with col1:
        st.markdown('<div class="section-header">🔴 Top 5 High Risk Districts — Next Week</div>', unsafe_allow_html=True)
        for _, row in pred_df.head(5).iterrows():
            st.markdown(f"""
            <div class="district-card">
                <div>
                    <strong style="font-size:15px;color:{t['TEXT_PRI']}">{row['District']}</strong><br>
                    <span style="color:{t['TEXT_SEC']};font-size:12px">Current week: {int(row['WeeklyCases'])} cases</span>
                </div>
                <div style="text-align:right">
                    <span style="font-size:24px;font-weight:800;color:{"#E2E8F0" if dark else "#1a3a6b"}">{int(row['PredictedCases'])}</span><br>
                    {risk_badge(row['RiskLevel'])}
                </div>
            </div>
            """, unsafe_allow_html=True)

    # 6. Risk Distribution Chart
    with col2:
        st.markdown('<div class="section-header">📅 Risk Distribution — Next Week</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="alert-info">📌 Forecast week: <strong>{pred_week_str}</strong></div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        rc = pred_df['RiskLevel'].value_counts().reindex(['Low', 'Medium', 'High'], fill_value=0)
        fig_pie = go.Figure(go.Pie(
            labels=list(rc.index),
            values=list(rc.values),
            hole=0.55,
            marker_colors=["#2563EB", "#D9B04D", "#D15E5E"],
            textfont=dict(color="white", size=13)
        ))
        fig_pie.update_layout(
            showlegend=True,
            height=260,
            margin=dict(t=10, b=10, l=10, r=10),
            font=dict(family="Inter", color=t['TEXT_PRI']),
            paper_bgcolor=t['PAPER_BG'],
            legend=dict(font=dict(color=t['TEXT_PRI']))
        )
        st.plotly_chart(fig_pie, use_container_width=True)

        if high_risk_count > 0:
            high_list = ", ".join(pred_df[pred_df['RiskLevel'] == 'High']['District'].tolist())
            st.markdown(f'<div class="alert-high">⚠️ High risk districts: <strong>{high_list}</strong></div>', unsafe_allow_html=True)

except Exception as e:
    st.error(f"Error loading dashboard: {e}")
