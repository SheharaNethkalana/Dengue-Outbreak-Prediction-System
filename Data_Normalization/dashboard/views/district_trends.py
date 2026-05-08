# 1. Imports
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from shared import load_data, load_models, predict_next_week, risk_color, plot_cfg, RISK_LOW, RISK_MEDIUM

t = st.session_state.theme
dark = t["DARK"]

# 2. Page Title & Subtitle
st.markdown('<div class="page-title">📊 District Deep Dive</div>', unsafe_allow_html=True)
st.markdown('<div class="page-subtitle">Historical trend and next week forecast for any district</div>', unsafe_allow_html=True)

# 3. Load Data & Models
try:
    df, latest_week, latest_week_end = load_data()
    xgb_model, _ = load_models()
    pred_df = predict_next_week(df, xgb_model)

    latest_data_week_str = f"{latest_week.strftime('%b %d')} – {latest_week_end.strftime('%b %d, %Y')}"
    st.markdown(f'<div class="alert-info">📅 Latest data week: <strong>{latest_data_week_str}</strong></div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # 4. District Selection
    selected = st.selectbox("Select District", sorted(df['District'].unique()))

    dist_df = df[df['District'] == selected].sort_values('WeekStart')
    dist_pred = pred_df[pred_df['District'] == selected].iloc[0]

    # 5. Metrics Display
    k1, k2, k3, k4 = st.columns(4)
    change = int(dist_pred['PredictedCases']) - int(dist_pred['WeeklyCases'])

    with k1:
        st.markdown(f'<div class="metric-card"><div class="value">{int(dist_pred["WeeklyCases"])}</div><div class="label">Current Week</div><div class="sublabel">Reported cases</div></div>', unsafe_allow_html=True)
    with k2:
        st.markdown(f'<div class="metric-card"><div class="value">{int(dist_pred["PredictedCases"])}</div><div class="label">Predicted Next Week</div><div class="sublabel">AI forecast</div></div>', unsafe_allow_html=True)
    with k3:
        st.markdown(f'<div class="metric-card"><div class="value" style="color:{"#D15E5E" if change > 0 else "#2563EB"}">{("+" if change > 0 else "")}{change}</div><div class="label">Week-on-Week Change</div><div class="sublabel">vs current week</div></div>', unsafe_allow_html=True)
    with k4:
        st.markdown(f'<div class="metric-card"><div class="value" style="color:{risk_color(dist_pred["RiskLevel"])}">{dist_pred["RiskLevel"]}</div><div class="label">Risk Level</div><div class="sublabel">{"75+ cases = High" if dist_pred["RiskLevel"]=="High" else "20-74 cases = Medium" if dist_pred["RiskLevel"]=="Medium" else "< 20 cases = Low"}</div></div>', unsafe_allow_html=True)

    # 6. Historical Trend Chart
    st.markdown('<div class="section-header">📈 Full Historical Trend + Forecast</div>', unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dist_df['WeekStart'],
        y=dist_df['WeeklyCases'],
        mode='lines+markers',
        name='Actual Cases',
        line=dict(color='#2563EB', width=2.5),
        fill='tozeroy',
        fillcolor=f'rgba(37,99,235,{"0.15" if dark else "0.08"})',
        marker=dict(size=4)
    ))

    pred_date = dist_pred['PredWeekStart']
    fig.add_trace(go.Scatter(
        x=[dist_df['WeekStart'].iloc[-1], pred_date],
        y=[int(dist_df['WeeklyCases'].iloc[-1]), int(dist_pred['PredictedCases'])],
        mode='lines+markers',
        name='Forecast',
        line=dict(color='#D15E5E', width=2.5, dash='dash'),
        marker=dict(size=10, symbol='star', color='#D15E5E')
    ))

    fig.add_hline(y=RISK_LOW, line_dash="dot", line_color="#2563EB", annotation_text="Low/Medium (20)", annotation_font_color="#2563EB")
    fig.add_hline(y=RISK_MEDIUM, line_dash="dot", line_color="#D15E5E", annotation_text="Medium/High (75)", annotation_font_color="#D15E5E")
    plot_cfg(fig, 400)
    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=1.02, font=dict(color=t['TEXT_PRI'])),
        xaxis_title="Week",
        yaxis_title="Weekly Cases"
    )
    st.plotly_chart(fig, use_container_width=True)

    # 7. Monthly Average Chart
    st.markdown('<div class="section-header">📅 Monthly Average Cases</div>', unsafe_allow_html=True)
    dist_df = dist_df.copy()
    dist_df['MonthYear'] = dist_df['WeekStart'].dt.to_period('M').astype(str)
    monthly = dist_df.groupby('MonthYear')['WeeklyCases'].mean().reset_index()
    monthly.columns = ['Month', 'Avg Cases']

    fig2 = px.bar(
        monthly.tail(18),
        x='Month',
        y='Avg Cases',
        color_continuous_scale=[
            [0.0, '#3B82F6'], [0.2, '#8B5CF6'], [0.4, '#EC4899'], 
            [0.6, '#EF4444'], [0.8, '#F97316'], [1.0, '#FDE047']
        ]
    )
    plot_cfg(fig2, 300)
    fig2.update_layout(coloraxis_showscale=False, xaxis_title="", yaxis_title="Avg Weekly Cases")
    fig2.update_xaxes(tickangle=45)
    st.plotly_chart(fig2, use_container_width=True)

except Exception as e:
    st.error(f"Error: {e}")
