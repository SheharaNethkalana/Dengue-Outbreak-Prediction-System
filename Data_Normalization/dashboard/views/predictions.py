# 1. Imports
import streamlit as st
from shared import load_data, load_models, predict_next_week, risk_badge

# 2. Page Title & Subtitle
st.markdown('<div class="page-title">📋 Weekly Predictions — All 26 Districts</div>', unsafe_allow_html=True)
st.markdown('<div class="page-subtitle">Predicted dengue cases and risk level for the upcoming week</div>', unsafe_allow_html=True)

# 3. Load Data
try:
    df, latest_week, latest_week_end = load_data()
    xgb_model, _ = load_models()
    pred_df = predict_next_week(df, xgb_model)
    t = st.session_state.theme

    latest_data_week_str = f"{latest_week.strftime('%b %d')} – {latest_week_end.strftime('%b %d, %Y')}"
    pred_week_str = f"{pred_df['PredWeekStart'].iloc[0].strftime('%b %d')} – {pred_df['PredWeekEnd'].iloc[0].strftime('%b %d, %Y')}"

    st.markdown(f'<div class="alert-info">📅 Latest data week: <strong>{latest_data_week_str}</strong></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="alert-info">📅 Prediction week: <strong>{pred_week_str}</strong></div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # 4. Filters & Controls
    f1, f2, f3 = st.columns(3)
    with f1:
        risk_filter = st.multiselect("Filter by Risk Level", ["Low", "Medium", "High"], default=["Low", "Medium", "High"])
    with f2:
        sort_by = st.selectbox("Sort by", ["Predicted Cases (High→Low)", "Predicted Cases (Low→High)", "District Name"])
    with f3:
        dist_options = ["All Districts"] + sorted(pred_df['District'].tolist())
        sel_dist = st.selectbox("Search District", dist_options)

    filtered = pred_df[pred_df['RiskLevel'].isin(risk_filter)]
    if sel_dist != "All Districts":
        filtered = filtered[filtered['District'] == sel_dist]

    if sort_by == "Predicted Cases (High→Low)":
        filtered = filtered.sort_values('PredictedCases', ascending=False)
    elif sort_by == "Predicted Cases (Low→High)":
        filtered = filtered.sort_values('PredictedCases', ascending=True)
    else:
        filtered = filtered.sort_values('District')

    # 5. Table Header
    st.markdown("<br>", unsafe_allow_html=True)
    h1, h2, h3, h4, h5 = st.columns([2, 1.5, 1.8, 1.5, 1.2])
    for h, label in zip([h1, h2, h3, h4, h5], ["District", "Current Week", "Predicted Next Week", "Change", "Risk Level"]):
        h.markdown(f'<span style="color:{t["TEXT_SEC"]};font-size:12px;font-weight:600;text-transform:uppercase;letter-spacing:0.5px">{label}</span>', unsafe_allow_html=True)

    st.markdown(f'<hr style="margin:6px 0;border-color:{t["SECT_BOR"]}">', unsafe_allow_html=True)

    # 6. Table Rows
    for _, row in filtered.iterrows():
        c1, c2, c3, c4, c5 = st.columns([2, 1.5, 1.8, 1.5, 1.2])
        change = int(row['PredictedCases']) - int(row['WeeklyCases'])
        change_str = f"▲ +{change}" if change > 0 else (f"▼ {change}" if change < 0 else "→ 0")
        change_color = "#D15E5E" if change > 0 else ("#2563EB" if change < 0 else t["TEXT_SEC"])

        c1.markdown(f'<span style="color:{t["TEXT_PRI"]};font-weight:600">{row["District"]}</span>', unsafe_allow_html=True)
        c2.markdown(f'<span style="color:{t["TEXT_PRI"]}">{int(row["WeeklyCases"])}</span>', unsafe_allow_html=True)
        c3.markdown(f'<span style="color:{t["TEXT_PRI"]};font-weight:700;font-size:15px">{int(row["PredictedCases"])}</span>', unsafe_allow_html=True)
        c4.markdown(f'<span style="color:{change_color};font-weight:600">{change_str}</span>', unsafe_allow_html=True)
        c5.markdown(risk_badge(row['RiskLevel']), unsafe_allow_html=True)

    # 7. Download CSV
    st.markdown("<br>", unsafe_allow_html=True)
    csv = filtered[['District', 'WeeklyCases', 'PredictedCases', 'RiskLevel']].to_csv(index=False)
    st.download_button("⬇️ Download Predictions CSV", csv, "dengue_predictions.csv", "text/csv")

except Exception as e:
    st.error(f"Error loading predictions: {e}")
