# 🦟 AI-Based Dengue Outbreak Prediction System for Sri Lanka

> **Final Year Project** — BSc (Hons) Computer Science  
> **University of Bedfordshire**, Luton, UK  
> **Student**: Shehara Nethkalana Kumbukanga · **Student ID**: 2527949  
> **Supervisor**: Dr. Janaka Alawathugoda

---

## 📌 Project Overview

This project delivers an **end-to-end AI-powered dengue outbreak prediction system** for Sri Lanka. It ingests weekly epidemiological PDF reports published by Sri Lanka's Epidemiology Unit, combines them with district-level weather data from Kaggle, and uses machine learning to forecast dengue case counts for the upcoming week across all **26 districts**.

The system features:

- **Robotic Process Automation (RPA)** via UiPath to extract structured data from PDF reports
- **Automated data processing pipeline** for cleaning, merging, and feature engineering
- **Dual ML models** — XGBoost Regressor (primary) and Random Forest Regressor (comparison)
- **Interactive Streamlit dashboard** with real-time predictions, risk heatmaps, and admin capabilities

---

## 🏗️ System Architecture

The system follows a **four-tier architecture**:

![System Architecture](docs/system_architecture.png)

| Tier | Layer | Purpose |
|------|-------|---------|
| **Tier 1** | Data Source Layer | Weekly Epidemiological Report PDFs + Kaggle Sri Lanka weather dataset |
| **Tier 2** | Data Processing Layer | UiPath extraction → cleaning → integration → feature engineering |
| **Tier 3** | Machine Learning Layer | XGBoost & Random Forest model training, evaluation, and storage |
| **Tier 4** | Presentation Layer | Streamlit dashboard with visualisations, predictions, and admin panel |

---

## 📁 Project Structure

```
Artifact/
├── UiPath/
│   └── Dengue_Extraction/           # UiPath RPA project
│       ├── Main.xaml                 # Main extraction workflow
│       ├── project.json              # UiPath project configuration
│       └── Data/
│           ├── Input/DenguePDF/      # Source PDF reports (256 files)
│           └── Output/Dengue_Data.csv# Extracted CSV output
│
└── Data_Normalization/        # Python data pipeline + dashboard
    ├── Preprocess.py                 # Step 1: Clean & engineer dengue features
    ├── Prepare_weather.py            # Step 2: Aggregate daily weather → weekly
    ├── Merge.py                      # Step 3: Merge dengue + weather + location
    ├── simulate_gap.py               # Step 4: Simulate missing/future weeks
    ├── Train_model.py                # Step 5: Train XGBoost & Random Forest
    │
    ├── dashboard/                    # Streamlit web application
    │   ├── app.py                    # Main entry point & navigation
    │   ├── shared.py                 # Shared utilities, themes, data loaders
    │   └── views/
    │       ├── home.py               # Home — KPI summary & top-risk districts
    │       ├── heatmap.py            # Interactive Sri Lanka risk heatmap
    │       ├── predictions.py        # Full 26-district prediction table
    │       ├── district_trends.py    # Per-district historical trend + forecast
    │       ├── model_performance.py  # Admin: model metrics & comparisons
    │       └── admin_panel.py        # Admin: data upload & model retraining
    │
    ├── Data/
    │   ├── Input/                    # Source & intermediate datasets
    │   │   ├── Dengue_Data.csv
    │   │   ├── Dengue_Data_Updated.csv
    │   │   ├── Dengue_Preprocessed.csv
    │   │   ├── Weather_Weekly.csv
    │   │   ├── weatherData.csv       # Raw daily weather (Kaggle)
    │   │   ├── locationData.csv      # District lat/lon/elevation
    │   │   ├── Final_Dataset.xlsx
    │   │   ├── Final_Dataset_simulated.xlsx
    │   │   └── upload_log.json
    │   └── Output/
    │       ├── Dengue_Preprocessed.csv
    │       ├── Weather_Weekly.csv
    │       ├── Final_Dataset.xlsx
    │       ├── Final_Dataset_simulated.xlsx
    │       ├── Final_model/
    │       │   ├── Final_model_xgboost.pkl   # Primary model
    │       │   └── model_random_forest.pkl   # Comparison model
    │       └── plots/                # 8 evaluation charts (PNG)
    │
    ├── models/                       # (Reserved for future model versions)
    └── docs/
        └── system_architecture.png   # Four-tier architecture diagram
```

---

## ⚙️ Technology Stack

| Component | Technology | Version / Notes |
|-----------|-----------|----------------|
| RPA Extraction | UiPath Studio | v26.0, Document Understanding 2.17.2 |
| Programming Language | Python | 3.10+ |
| ML Framework | XGBoost, scikit-learn | XGBoost Regressor (primary) |
| Data Processing | pandas, NumPy | Feature engineering & merging |
| Dashboard | Streamlit | Multi-page app with Plotly charts |
| Mapping | Folium + streamlit-folium | Interactive district heatmap |
| Visualisation | Plotly, Matplotlib, Seaborn | Charts & evaluation plots |
| Model Serialisation | joblib | `.pkl` model persistence |

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.10+** installed
- **UiPath Studio** (for PDF extraction only — pre-extracted data is included)
- **Visual Studio Code** (recommended IDE)

### 1. Install Python Dependencies

```bash
cd "Data_Normalization"
pip install pandas numpy openpyxl xgboost scikit-learn matplotlib seaborn joblib streamlit plotly folium streamlit-folium
```

### 2. Run the Data Pipeline (if reprocessing from scratch)

```bash
python Preprocess.py          # Clean raw dengue data
python Prepare_weather.py     # Aggregate weather data to weekly
python Merge.py               # Merge dengue + weather + location
python simulate_gap.py        # Simulate future weeks for predictions
python Train_model.py         # Train XGBoost & Random Forest models
```

### 3. Launch the Dashboard

```bash
cd dashboard
streamlit run app.py
```

The dashboard will open at **http://localhost:8501**.

---

## 🤖 Machine Learning Models

### Primary Model — XGBoost Regressor

| Parameter | Value |
|-----------|-------|
| n_estimators | 700 |
| max_depth | 5 |
| learning_rate | 0.02 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |
| min_child_weight | 2 |

### Comparison Model — Random Forest Regressor

| Parameter | Value |
|-----------|-------|
| n_estimators | 300 |
| max_depth | 15 |
| min_samples_leaf | 3 |

### Data Split Strategy

| Set | Date Range | Purpose |
|-----|-----------|---------|
| Train | Jan 2023 – Jan 2025 | Model learning |
| Validation | Feb 2025 – Jul 2025 | Headline accuracy metric |
| Test | Jul 2025 onwards | Future period evaluation |

### Risk Classification Thresholds

| Risk Level | Predicted Cases |
|------------|----------------|
| 🔵 Low | < 20 cases |
| 🟡 Medium | 20 – 74 cases |
| 🔴 High | ≥ 75 cases |

---

## 📊 Dashboard Pages

| Page | Access | Description |
|------|--------|-------------|
| **Home** | Public | KPI cards, top-5 high-risk districts, risk distribution pie chart |
| **Heatmap** | Public | Interactive Folium map with risk-coloured circle markers |
| **Predictions** | Public | Full 26-district table with filters, sorting, CSV download |
| **District Deep Dive** | Public | Per-district historical trend line + next-week forecast |
| **Model Performance** | Admin 🔒 | R², MAE, RMSE metrics, feature importance, model comparison |
| **Admin Panel** | Admin 🔒 | Upload new data, retrain models from the dashboard |

### Admin Credentials

| Field | Value |
|-------|-------|
| Username | `admin` |
| Password | `dengue@2025` |

---

## 📜 Data Sources

1. **Weekly Epidemiological Reports (WER)** — Published by the Epidemiology Unit, Ministry of Health, Sri Lanka. PDF reports containing weekly dengue case counts by district (2023 – present). 256 PDF files processed.

2. **Kaggle Sri Lanka Weather Dataset** — District-level daily weather observations including temperature, rainfall, humidity, wind speed, and solar radiation (2010 – present).

3. **Location Dataset** — Latitude, longitude, and elevation for all 26 Sri Lankan districts.

---

## 📦 Key Dependencies

```
pandas>=2.0
numpy>=1.24
openpyxl>=3.1
xgboost>=2.0
scikit-learn>=1.3
matplotlib>=3.7
seaborn>=0.12
joblib>=1.3
streamlit>=1.30
plotly>=5.18
folium>=0.15
streamlit-folium>=0.15
```

---

## 📄 License

This project was developed as a final year academic submission for the BSc (Hons) Computer Science programme at the University of Bedfordshire. All rights reserved.

---

## 🙏 Acknowledgements

- **Supervisor**: Dr. Janaka Alawathugoda
- **Epidemiology Unit, Ministry of Health, Sri Lanka** — for publicly available WER reports
- **Kaggle** — for the Sri Lanka weather dataset
- **University of Bedfordshire** — for academic guidance and resources
