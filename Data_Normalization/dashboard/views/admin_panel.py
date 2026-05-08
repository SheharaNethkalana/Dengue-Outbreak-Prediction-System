# 1. Imports
import streamlit as st
import pandas as pd
import os
import subprocess
import sys
from datetime import datetime, timedelta
from shared import BASE_DIR, DATA_PATH_SIM

# 2. Page Title & Badges
st.markdown('<div class="page-title">🔧 Admin Panel</div>', unsafe_allow_html=True)
st.markdown('<span class="admin-badge">🔒 Admin Only</span>', unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

# 3. Tabs Setup
tab1, tab2 = st.tabs(["📤 Upload & Sync Data", "🔄 Retrain Model"])

# 4. Tab 1: Upload Data
with tab1:
    st.markdown("### Step 1: Upload Updated Dataset")
    st.markdown("""
    <div style="font-size:14px; color:#A8C4E8; margin-bottom:16px;">
        <b>When to use this?</b> When you have new pre-calculated dengue and weather features ready to be ingested.
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""
    <div class="alert-info">
    <b>Workflow Instructions:</b><br>
    1. Click <b>Download Full Template</b> below. (It contains all necessary data columns including weather and lags).<br>
    2. Fill in the new rows for the current week.<br>
    3. Drop the filled file into the upload box.<br>
    4. Click <b>Update Database</b>. The system will safely merge your new rows directly into <code>Final_Dataset_simulated.xlsx</code>.
    </div>
    """, unsafe_allow_html=True)

    cols = [
        'WeekStart', 'WeekEnd', 'Year', 'Month', 'WeekOfYear', 'District', 'District_Encoded', 
        'latitude', 'longitude', 'elevation', 'WeeklyCases', 'Lag_1', 'Lag_2', 'Lag_3', 'Lag_4', 
        'RollingMean_4w', 'weather_code (wmo code)', 'temperature_2m_max (°C)', 'temperature_2m_min (°C)', 
        'temperature_2m_mean (°C)', 'apparent_temperature_max (°C)', 'apparent_temperature_min (°C)', 
        'apparent_temperature_mean (°C)', 'precipitation_sum (mm)', 'rain_sum (mm)', 'precipitation_hours (h)', 
        'wind_speed_10m_max (km/h)', 'wind_gusts_10m_max (km/h)', 'shortwave_radiation_sum (MJ/m²)', 
        'et0_fao_evapotranspiration (mm)', 'Target_NextWeek'
    ]
    template_df = pd.DataFrame(columns=cols)
    st.download_button("⬇️ Download Full Template", template_df.to_csv(index=False), "Full_Data_Template.csv", "text/csv")

    st.markdown("---")

    uploaded = st.file_uploader("Upload CSV file containing new data rows", type=["csv"])

    if uploaded:
        try:
            try:
                new_df = pd.read_csv(uploaded)
            except UnicodeDecodeError:
                uploaded.seek(0)
                new_df = pd.read_csv(uploaded, encoding='latin1')
                
            st.markdown("**Preview of uploaded data:**")
            st.dataframe(new_df.head(5), use_container_width=True)
        except Exception as e:
            st.error(f"Error reading uploaded file: {e}")

        if st.button("🚀 Update Database", type="primary", use_container_width=True):
            target_path = os.path.join(BASE_DIR, "Data", "Input", "Final_Dataset_simulated.xlsx")
            if os.path.exists(target_path):
                with st.spinner("Merging new data into Final_Dataset_simulated.xlsx..."):
                    try:
                        existing = pd.read_excel(target_path)
                        combined = pd.concat([existing, new_df], ignore_index=True)
                        if 'WeekStart' in combined.columns and 'District' in combined.columns:
                            combined['WeekStart'] = combined['WeekStart'].astype(str)
                            combined = combined.drop_duplicates(subset=['WeekStart', 'District'], keep='last')
                        
                        combined.to_excel(target_path, index=False)
                        st.balloons()
                        st.success("🎉 **Success!** Final_Dataset_simulated.xlsx has been updated with your new data!")
                        st.cache_data.clear()
                    except Exception as e:
                        st.error(f"Failed to update dataset: {e}")
            else:
                st.error(f"Could not find {target_path} on the server.")

# 5. Tab 2: Retrain Model
with tab2:
    st.markdown("### Step 2: Retrain AI Model")
    st.markdown("""
    <div style="font-size:14px; color:#A8C4E8; margin-bottom:16px;">
        <b>When to use this?</b> After you have successfully uploaded new data in <b>Step 1</b>, you should retrain the AI so it can learn from the latest outbreak trends.
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""
    <div class="alert-info" style="border-left-color:#F39C12; background:rgba(243, 156, 18, 0.1);">
    <b>What does this do?</b><br>
    It feeds the updated database back into the <b>XGBoost</b> and <b>Random Forest</b> algorithms. This rebuilds the AI's "brain" (the <code>.pkl</code> files) using your newly uploaded data, ensuring forecasts for tomorrow remain highly accurate.
    </div>
    <br>
    """, unsafe_allow_html=True)

    if st.button("🔄 Start AI Retraining", type="primary", use_container_width=True):
        with st.spinner("Training XGBoost and Random Forest..."):
            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"
            res = subprocess.run(
                [sys.executable, "Train_model.py"],
                capture_output=True, text=True, cwd=BASE_DIR,
                encoding="utf-8", env=env
            )

            if res.returncode == 0:
                st.success("🎯 Training Complete! New models are now live.")
                lines = [l for l in res.stdout.splitlines() if l.strip()]
                st.code("\n".join(lines[-12:]))
                st.cache_resource.clear()
                st.cache_data.clear()
            else:
                st.error("Training script failed. See logs below:")
                st.code(res.stderr)
