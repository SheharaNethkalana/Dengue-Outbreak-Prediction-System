# 1. Imports
import streamlit as st
from shared import load_data, load_models, predict_next_week

# 2. Page Title & Subtitle
st.markdown('<div class="page-title">🗺️ Sri Lanka Dengue Risk Heatmap</div>', unsafe_allow_html=True)
st.markdown('<div class="page-subtitle">Predicted dengue risk levels for all 26 districts — next week</div>', unsafe_allow_html=True)

# 3. Load Map & Data
try:
    import folium
    from streamlit_folium import st_folium

    df, latest_week, latest_week_end = load_data()
    xgb_model, _ = load_models()
    pred_df = predict_next_week(df, xgb_model)
    t = st.session_state.theme

    pred_week_str = f"{pred_df['PredWeekStart'].iloc[0].strftime('%b %d')} – {pred_df['PredWeekEnd'].iloc[0].strftime('%b %d, %Y')}"
    latest_data_week_str = f"{latest_week.strftime('%b %d')} – {latest_week_end.strftime('%b %d, %Y')}"

    st.markdown(f'<div class="alert-info">📅 Latest data week: <strong>{latest_data_week_str}</strong></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="alert-info">📅 Predictions for: <strong>{pred_week_str}</strong></div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # 4. Map Rendering
    col_map, col_info = st.columns([3, 1])
    with col_map:
        m = folium.Map(location=[7.8731, 80.7718], zoom_start=7, tiles="CartoDB positron")
        color_map = {"Low": "#2563EB", "Medium": "#D9B04D", "High": "#D15E5E"}

        for _, row in pred_df.iterrows():
            color = color_map[row['RiskLevel']]
            folium.CircleMarker(
                location=[row['latitude'], row['longitude']],
                radius=max(8, min(30, row['PredictedCases'] / 8)),
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.75,
                tooltip=folium.Tooltip(
                    f"<b style='font-size:14px'>{row['District']}</b><br>"
                    f"Predicted: <b>{int(row['PredictedCases'])}</b> cases<br>"
                    f"Risk: <b style='color:{color}'>{row['RiskLevel']}</b><br>"
                    f"Current: {int(row['WeeklyCases'])} cases"
                )
            ).add_to(m)

            folium.Marker(
                location=[row['latitude'], row['longitude']],
                icon=folium.DivIcon(
                    html=f'<div style="font-size:9px;font-weight:700;color:#0B1E3D;white-space:nowrap;text-shadow:1px 1px 2px #fff">{row["District"]}</div>',
                    icon_size=(80, 12),
                    icon_anchor=(40, -8)
                )
            ).add_to(m)

        st_folium(m, use_container_width=True, height=520)

    # 5. Legend
    with col_info:
        st.markdown('<div class="section-header">Risk Legend</div>', unsafe_allow_html=True)
        for level, color in color_map.items():
            count = int((pred_df['RiskLevel'] == level).sum())
            threshold = "< 20 cases" if level == "Low" else ("20–74 cases" if level == "Medium" else "75+ cases")
            st.markdown(
                f'<div style="display:flex;align-items:center;gap:10px;margin:10px 0;padding:10px;background:{t["CARD_BG"]};border-radius:8px;border:1px solid {t["CARD_BOR"]}">'
                f'<div style="width:20px;height:20px;border-radius:50%;background:{color};flex-shrink:0"></div>'
                f'<div><strong style="color:{t["TEXT_PRI"]}">{level}</strong><br>'
                f'<span style="font-size:11px;color:{t["TEXT_SEC"]}">{threshold}</span><br>'
                f'<span style="font-size:13px;color:{t["TEXT_PRI"]};font-weight:600">{count} districts</span></div></div>',
                unsafe_allow_html=True
            )
        st.markdown(f'<div style="font-size:12px;color:{t["TEXT_SEC"]};margin-top:8px">⚪ Circle size = predicted case count</div>', unsafe_allow_html=True)
        
    # 6. Summary Table
    st.markdown("---")
    st.markdown('<div class="section-header">📋 All Districts Summary</div>', unsafe_allow_html=True)
    disp = pred_df[['District', 'WeeklyCases', 'PredictedCases', 'RiskLevel']].copy()
    disp.columns = ['District', 'Current Cases', 'Predicted Cases', 'Risk Level']
    st.dataframe(disp, hide_index=True, use_container_width=True)

except ImportError:
    st.error("Run: `pip install folium streamlit-folium`")
except Exception as e:
    st.error(f"Error: {e}")
