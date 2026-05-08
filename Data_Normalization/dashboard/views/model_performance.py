# 1. Imports
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from shared import load_data, load_models, get_feature_cols, plot_cfg

t = st.session_state.theme
dark = t["DARK"]

# 2. Page Title
st.markdown('<div class="page-title">⚙️ Model Performance</div>', unsafe_allow_html=True)
st.markdown('<span class="admin-badge">🔒 Admin Only</span>', unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

# 3. Load Data & Prepare Splits
try:
    df, latest_week, latest_week_end = load_data()
    xgb_model, rf_model = load_models()

    latest_data_week_str = f"{latest_week.strftime('%b %d')} – {latest_week_end.strftime('%b %d, %Y')}"
    st.markdown(f'<div class="alert-info">📅 Latest data week: <strong>{latest_data_week_str}</strong></div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    feat_cols = get_feature_cols(df)
    X = df[feat_cols]
    y = df['Target_NextWeek']

    TRAIN_END = pd.Timestamp('2025-01-25')
    VAL_END   = pd.Timestamp('2025-07-05')

    train_mask = df['WeekStart'] <= TRAIN_END
    val_mask   = (df['WeekStart'] > TRAIN_END) & (df['WeekStart'] <= VAL_END)
    test_mask  = df['WeekStart'] > VAL_END

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val     = X[val_mask], y[val_mask]
    X_test, y_test   = X[test_mask], y[test_mask]

    # 4. Calculate Metrics
    def get_metrics(model, Xv, yv):
        p = np.clip(model.predict(Xv), 0, None)
        return {
            "R2": round(r2_score(yv, p) * 100, 1),
            "MAE": round(mean_absolute_error(yv, p), 2),
            "RMSE": round(np.sqrt(mean_squared_error(yv, p)), 2),
            "pred": p
        }

    xgb_val = get_metrics(xgb_model, X_val, y_val)
    xgb_test = get_metrics(xgb_model, X_test, y_test)
    rf_val = get_metrics(rf_model, X_val, y_val)
    rf_test = get_metrics(rf_model, X_test, y_test)

    # 5. Metrics Explainer Section
    st.markdown('<div class="section-header">📖 What Do These Metrics Mean?</div>', unsafe_allow_html=True)

    ex1, ex2, ex3 = st.columns(3)
    with ex1:
        st.markdown(f"""
        <div class="stat-explain">
            <div class="stat-title">R² Score (Accuracy)</div>
            <div class="stat-score" style="color:#2563EB">{xgb_val["R2"]}%</div>
            <p>R² measures how well the model explains the variation in dengue cases.
            <strong>{xgb_val["R2"]}%</strong> means the model correctly explains {xgb_val["R2"]}% of the
            week-to-week ups and downs across all districts.
            A score of 100% = perfect, 0% = no better than guessing the average.</p>
            <div style="background:{"#0A1714" if dark else "#F0FFF4"};border-radius:6px;padding:8px;margin-top:8px;font-size:12px;color:#2563EB">
            ✅ Target: 73–75% &nbsp;|&nbsp; Achieved: {xgb_val["R2"]}%
            </div>
        </div>
        """, unsafe_allow_html=True)

    with ex2:
        st.markdown(f"""
        <div class="stat-explain">
            <div class="stat-title">MAE (Mean Absolute Error)</div>
            <div class="stat-score" style="color:#D9B04D">{xgb_val["MAE"]}</div>
            <p>MAE is the simplest accuracy measure — on average, how many cases is
            the model off by per district per week.
            An MAE of <strong>{xgb_val["MAE"]}</strong> means if the real answer is 100 cases,
            the model typically predicts between {max(0, round(100 - xgb_val["MAE"]))} and {round(100 + xgb_val["MAE"])}.</p>
            <div style="background:{"#181611" if dark else "#FFFBEB"};border-radius:6px;padding:8px;margin-top:8px;font-size:12px;color:#D9B04D">
            📏 Lower is better &nbsp;|&nbsp; Unit: cases/district/week
            </div>
        </div>
        """, unsafe_allow_html=True)

    with ex3:
        st.markdown(f"""
        <div class="stat-explain">
            <div class="stat-title">RMSE (Root Mean Square Error)</div>
            <div class="stat-score" style="color:#D15E5E">{xgb_val["RMSE"]}</div>
            <p>RMSE is similar to MAE but penalises large mistakes more heavily.
            A much higher RMSE than MAE ({xgb_val["RMSE"]} vs {xgb_val["MAE"]}) means the model
            occasionally has big misses on sudden outbreak spikes,
            which is expected in disease prediction.</p>
            <div style="background:{"#1A1010" if dark else "#FFF5F5"};border-radius:6px;padding:8px;margin-top:8px;font-size:12px;color:#D15E5E">
            📏 Lower is better &nbsp;|&nbsp; Sensitive to outliers
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # 6. XGBoost vs Random Forest Comparison
    st.markdown('<div class="section-header">🔁 XGBoost vs Random Forest</div>', unsafe_allow_html=True)

    mc1, mc2 = st.columns(2)
    with mc1:
        st.markdown(f"""
        <div class="stat-explain">
            <div class="stat-title">🏆 XGBoost — Selected Model</div>
            <table style="width:100%;font-size:13px;margin-top:8px">
            <tr><td style="color:{t['TEXT_SEC']};padding:4px 0">Validation R²</td><td style="font-weight:700;color:#2563EB;text-align:right">{xgb_val["R2"]}%</td></tr>
            <tr><td style="color:{t['TEXT_SEC']};padding:4px 0">Validation MAE</td><td style="font-weight:700;color:{t['TEXT_PRI']};text-align:right">{xgb_val["MAE"]}</td></tr>
            <tr><td style="color:{t['TEXT_SEC']};padding:4px 0">Validation RMSE</td><td style="font-weight:700;color:{t['TEXT_PRI']};text-align:right">{xgb_val["RMSE"]}</td></tr>
            </table>
            <div style="margin-top:10px;font-size:12px;color:{t['TEXT_SEC']}">
            XGBoost trains 700 decision trees that learn from each other's mistakes.
            It handles tabular time-series data well and is fast to retrain.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with mc2:
        st.markdown(f"""
        <div class="stat-explain">
            <div class="stat-title">🌲 Random Forest — Comparison</div>
            <table style="width:100%;font-size:13px;margin-top:8px">
            <tr><td style="color:{t['TEXT_SEC']};padding:4px 0">Validation R²</td><td style="font-weight:700;color:#D9B04D;text-align:right">{rf_val["R2"]}%</td></tr>
            <tr><td style="color:{t['TEXT_SEC']};padding:4px 0">Validation MAE</td><td style="font-weight:700;color:{t['TEXT_PRI']};text-align:right">{rf_val["MAE"]}</td></tr>
            <tr><td style="color:{t['TEXT_SEC']};padding:4px 0">Validation RMSE</td><td style="font-weight:700;color:{t['TEXT_PRI']};text-align:right">{rf_val["RMSE"]}</td></tr>
            </table>
            <div style="margin-top:10px;font-size:12px;color:{t['TEXT_SEC']}">
            Random Forest builds 300 independent trees and averages them.
            It's more stable but slightly less accurate than XGBoost for this dataset.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    p1, p2 = st.columns(2)

    # 7. Plot: Actual vs Predicted
    with p1:
        st.markdown('<div class="section-header">🎯 Actual vs Predicted (Validation)</div>', unsafe_allow_html=True)
        fig_sc = go.Figure()
        fig_sc.add_trace(go.Scatter(
            x=y_val.tolist(),
            y=xgb_val["pred"].tolist(),
            mode='markers',
            name='Predictions',
            marker=dict(color='#F97316', opacity=0.45, size=6)
        ))
        mx = max(float(y_val.max()), float(xgb_val["pred"].max()))
        fig_sc.add_trace(go.Scatter(
            x=[0, mx],
            y=[0, mx],
            mode='lines',
            line=dict(color='#E11D48', dash='dash', width=2),
            name='Perfect prediction'
        ))
        plot_cfg(fig_sc, 380)
        fig_sc.update_layout(
            xaxis_title="Actual Cases",
            yaxis_title="Predicted Cases",
            legend=dict(font=dict(color=t['TEXT_PRI']))
        )
        st.plotly_chart(fig_sc, use_container_width=True)
        st.markdown(f'<div style="font-size:12px;color:{t["TEXT_SEC"]};margin-top:-12px">Each dot = one district/week. Dots close to the red line = accurate predictions.</div>', unsafe_allow_html=True)

    # 8. Plot: Feature Importances
    with p2:
        st.markdown('<div class="section-header">🔑 Top Feature Importances</div>', unsafe_allow_html=True)
        imp = pd.Series(xgb_model.feature_importances_, index=feat_cols).sort_values().tail(12)
        fig_imp = px.bar(
            x=imp.values,
            y=imp.index,
            orientation='h',
            color=imp.values,
            color_continuous_scale=[[0, '#431407'], [1, '#F97316']]
        )
        plot_cfg(fig_imp, 380)
        fig_imp.update_layout(
            xaxis_title="Importance Score",
            yaxis_title="",
            coloraxis_showscale=False
        )
        st.plotly_chart(fig_imp, use_container_width=True)
        st.markdown(f'<div style="font-size:12px;color:{t["TEXT_SEC"]};margin-top:-12px">WeeklyCases and Lag features are most predictive, the model relies heavily on recent case history.</div>', unsafe_allow_html=True)

    # 9. Plot: R2 Across Splits
    st.markdown('<div class="section-header">📊 R² Score Across Train / Validation / Test Sets</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="alert-info" style="margin-bottom:12px">ℹ️ <strong>Train</strong> = model learning data &nbsp;|&nbsp; <strong>Validation</strong> = held-out data used for accuracy reporting &nbsp;|&nbsp; <strong>Test</strong> = future simulated-weather period, lower score expected</div>', unsafe_allow_html=True)

    xgb_tr = round(r2_score(y_train, np.clip(xgb_model.predict(X_train), 0, None)) * 100, 1)
    rf_tr  = round(r2_score(y_train, np.clip(rf_model.predict(X_train), 0, None)) * 100, 1)

    fig_r2 = go.Figure()
    fig_r2.add_trace(go.Bar(
        name='XGBoost',
        x=['Train', 'Validation', 'Test'],
        y=[xgb_tr, xgb_val["R2"], xgb_test["R2"]],
        marker_color='#F97316',
        text=[f"{v}%" for v in [xgb_tr, xgb_val["R2"], xgb_test["R2"]]],
        textposition='outside'
    ))
    fig_r2.add_trace(go.Bar(
        name='Random Forest',
        x=['Train', 'Validation', 'Test'],
        y=[rf_tr, rf_val["R2"], rf_test["R2"]],
        marker_color='#A8A29E',
        text=[f"{v}%" for v in [rf_tr, rf_val["R2"], rf_test["R2"]]],
        textposition='outside'
    ))
    fig_r2.add_hline(y=75, line_dash="dot", line_color="#E11D48",
                     annotation_text="75% target", annotation_font_color="#E11D48")
    plot_cfg(fig_r2, 380)
    fig_r2.update_layout(
        barmode='group',
        yaxis_title="R² (%)",
        yaxis=dict(range=[0, 115]),
        legend=dict(font=dict(color=t["TEXT_PRI"]))
    )
    st.plotly_chart(fig_r2, use_container_width=True)

except Exception as e:
    st.error(f"Error: {e}")
