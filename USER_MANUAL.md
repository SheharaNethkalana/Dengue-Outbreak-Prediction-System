# 📖 User Manual

## AI-Based Dengue Outbreak Prediction System for Sri Lanka

> **Version**: 1.0  
> **Date**: April 2026  
> **Author**: Shehara Nethkalana Kumbukanga  
> **Student ID**: 2527949  
> **University of Bedfordshire**

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [System Requirements](#2-system-requirements)
3. [Software Installation Guide](#3-software-installation-guide)
   - 3.1 [Installing Python](#31-installing-python)
   - 3.2 [Installing Visual Studio Code](#32-installing-visual-studio-code)
   - 3.3 [Installing UiPath Studio](#33-installing-uipath-studio)
   - 3.4 [Installing Python Dependencies](#34-installing-python-dependencies)
4. [Setting Up the Project](#4-setting-up-the-project)
5. [UiPath PDF Extraction](#5-uipath-pdf-extraction)
   - 5.1 [Opening the UiPath Project](#51-opening-the-uipath-project)
   - 5.2 [Configuring Input PDFs](#52-configuring-input-pdfs)
   - 5.3 [Running the Extraction](#53-running-the-extraction)
   - 5.4 [Verifying the Output](#54-verifying-the-output)
6. [Running the Data Pipeline](#6-running-the-data-pipeline)
   - 6.1 [Step 1: Preprocess Dengue Data](#61-step-1-preprocess-dengue-data)
   - 6.2 [Step 2: Prepare Weather Data](#62-step-2-prepare-weather-data)
   - 6.3 [Step 3: Merge Datasets](#63-step-3-merge-datasets)
   - 6.4 [Step 4: Simulate Gap Data](#64-step-4-simulate-gap-data)
   - 6.5 [Step 5: Train ML Models](#65-step-5-train-ml-models)
7. [Launching the Dashboard](#7-launching-the-dashboard)
8. [Using the Dashboard](#8-using-the-dashboard)
   - 8.1 [Home Page](#81-home-page)
   - 8.2 [Heatmap Page](#82-heatmap-page)
   - 8.3 [Predictions Page](#83-predictions-page)
   - 8.4 [District Deep Dive Page](#84-district-deep-dive-page)
   - 8.5 [Admin Login](#85-admin-login)
   - 8.6 [Model Performance Page (Admin)](#86-model-performance-page-admin)
   - 8.7 [Admin Panel — Upload & Retrain (Admin)](#87-admin-panel--upload--retrain-admin)
9. [Troubleshooting](#9-troubleshooting)
10. [Glossary](#10-glossary)

---

## 1. Introduction

The **AI-Based Dengue Outbreak Prediction System** is designed to help public health authorities in Sri Lanka forecast weekly dengue outbreaks across all 26 districts. The system uses:

- **UiPath RPA** to automatically extract dengue case data from government PDF reports
- **Python scripts** to process, clean, and engineer features from dengue and weather data
- **Machine learning models** (XGBoost and Random Forest) to predict next-week case counts
- **A Streamlit dashboard** to visualise predictions, trends, and risk levels

This user manual provides step-by-step instructions for installing all required software, running the data pipeline, and using the interactive dashboard.

---

## 2. System Requirements

### Minimum Hardware

| Component | Requirement |
|-----------|-------------|
| Processor | Intel Core i5 or equivalent (64-bit) |
| RAM | 8 GB minimum (16 GB recommended) |
| Storage | 2 GB free disk space |
| Display | 1366 × 768 minimum resolution |
| Internet | Required for initial setup and Streamlit |

### Required Software

| Software | Version | Purpose |
|----------|---------|---------|
| Windows | 10/11 (64-bit) | Operating system |
| Python | 3.10 or higher | Data processing and ML |
| Visual Studio Code | Latest | Code editor (recommended) |
| UiPath Studio | 2024.10+ | PDF data extraction |
| Web Browser | Chrome, Edge, or Firefox | Dashboard access |

---

## 3. Software Installation Guide

### 3.1 Installing Python

1. Visit **https://www.python.org/downloads/**
2. Download **Python 3.10+** for Windows (64-bit)
3. Run the installer
4. **Important**: Check the box **"Add Python to PATH"** on the first screen
5. Click **Install Now**
6. Verify the installation by opening **Command Prompt** or **PowerShell** and typing:
   ```
   python --version
   ```
   You should see something like `Python 3.10.x` or higher.
7. Also verify pip:
   ```
   pip --version
   ```

### 3.2 Installing Visual Studio Code

1. Visit **https://code.visualstudio.com/**
2. Download the Windows installer
3. Run the installer with default settings
4. After installation, open VS Code
5. Install the **Python extension**:
   - Click the Extensions icon on the left sidebar (or press `Ctrl+Shift+X`)
   - Search for **"Python"**
   - Click **Install** on the extension by Microsoft
6. **Open the project folder**:
   - Go to **File → Open Folder**
   - Navigate to the `Artifact` folder on your Desktop
   - Click **Select Folder**
7. **Open the integrated terminal**:
   - Press `` Ctrl+` `` (backtick) or go to **Terminal → New Terminal**
   - This terminal will be used to run all Python commands

### 3.3 Installing UiPath Studio

1. Visit **https://www.uipath.com/start-trial**
2. Sign up for a **Community Edition** (free for students)
3. Download and install **UiPath Studio** (not StudioX)
4. During installation, select the **Windows — Legacy** compatibility option if prompted
5. After installation, sign in with your UiPath account
6. UiPath Studio will open with the Home screen

#### Required UiPath Packages

The project uses these activity packages (they will be installed automatically when you open the project):

| Package | Version |
|---------|---------|
| UiPath.DocumentUnderstanding.Activities | 2.17.2 |
| UiPath.Excel.Activities | 3.4.1 |
| UiPath.System.Activities | 25.10.4 |

### 3.4 Installing Python Dependencies

1. Open **VS Code** with the project folder
2. Open the terminal (`` Ctrl+` ``)
3. Navigate to the Python project directory:
   ```
   cd "Data_Normalization"
   ```
4. Install all required Python packages in a single command:
   ```
   pip install pandas numpy openpyxl xgboost scikit-learn matplotlib seaborn joblib streamlit plotly folium streamlit-folium
   ```
5. Wait for all packages to download and install (this may take 2–5 minutes)
6. Verify Streamlit is installed:
   ```
   streamlit --version
   ```
   You should see a version number like `1.30.0` or higher.

---

## 4. Setting Up the Project

### Folder Layout

After extracting the project files, your folder should look like this:

```
Desktop/
└── Artifact/
    ├── UiPath/
    │   └── Dengue_Extraction/    ← UiPath RPA project
    └── Data_Normalization/ ← Python pipeline + dashboard
```

### Pre-Included Data

The project comes with **all data already processed and models already trained**. You can skip directly to [Section 7: Launching the Dashboard](#7-launching-the-dashboard) if you only want to use the dashboard.

If you want to understand or re-run the data pipeline from scratch, follow Sections 5 and 6.

---

## 5. UiPath PDF Extraction

### 5.1 Opening the UiPath Project

1. Open **UiPath Studio**
2. Click **Open** on the home screen
3. Navigate to:
   ```
   Desktop\Artifact\UiPath\Dengue_Extraction\
   ```
4. Select the file **`project.json`** and click **Open**
5. UiPath will load the project and restore all required packages automatically
6. You should see **Main.xaml** in the project panel

### 5.2 Configuring Input PDFs

The input PDF files are located in:
```
UiPath\Dengue_Extraction\Data\Input\DenguePDF\
```

This folder contains **256 Weekly Epidemiological Report (WER) PDFs** from the Epidemiology Unit of Sri Lanka, covering the period from January 2023 to December 2025.

Each PDF is named in the format:
```
Week <number> <start_date> - <end_date>.pdf
```
Example: `Week 1 2022.12.31 - 2023.01.06.pdf`

If you need to add new weekly PDFs:
1. Download the latest WER from the Epidemiology Unit website
2. Rename the file to match the naming convention above
3. Place the file in the `Data\Input\DenguePDF\` folder

### 5.3 Running the Extraction

1. In UiPath Studio, ensure **Main.xaml** is open
2. Click the **Run** button (▶) in the toolbar, or press **F5**
3. The workflow will:
   - Read each PDF from the `DenguePDF` folder
   - Use Document Understanding to extract the dengue case table
   - Parse district names and weekly case counts
   - Append the extracted data row-by-row into a CSV file
4. **Do not interact with the computer** while the extraction is running
5. The process may take **15–30 minutes** depending on the number of PDFs

### 5.4 Verifying the Output

After extraction completes, check:
```
UiPath\Dengue_Extraction\Data\Output\Dengue_Data.csv
```

This file should contain columns similar to:
- **PublicationDate** — The week range (e.g., `2023.01.07 - 2023.01.13`)
- **District** — District name (e.g., `Colombo`)
- **WeeklyCases** — Number of dengue cases that week
- **CumulativeCases** — Year-to-date cumulative cases

Copy this file to the Python pipeline's input folder:
```
Copy to: Data_Normalization\Data\Input\Dengue_Data.csv
```

---

## 6. Running the Data Pipeline

All pipeline scripts are located in the `Data_Normalization` folder. Open a terminal in VS Code and navigate to this folder:

```
cd "Data_Normalization"
```

**Run the scripts in order**. Each script reads the output of the previous one.

### 6.1 Step 1: Preprocess Dengue Data

**Script**: `Preprocess.py`

```
python Preprocess.py
```

**What it does:**
- Loads `Dengue_Data_Updated.csv` from `Data/Input/`
- Fixes district name inconsistencies (e.g., "NuwaraEliya" → "Nuwara Eliya")
- Removes the CumulativeCases column
- Parses publication dates into WeekStart and WeekEnd
- Engineers temporal features: Year, Month, WeekOfYear
- Engineers lag features: Lag_1 through Lag_4 (previous weeks' cases per district)
- Creates a 4-week rolling mean
- Creates the prediction target: Target_NextWeek (next week's cases)
- Label-encodes districts using location IDs from locationData.csv
- Drops rows with missing values

**Output**: `Data/Output/Dengue_Preprocessed.csv`

**Expected terminal output:**
```
Loaded:  XXXX rows × X columns
Districts after fix: [list of 26 districts]
All districts matched to locationData.csv ✓
Saved  →  Data/Output/Dengue_Preprocessed.csv
```

### 6.2 Step 2: Prepare Weather Data

**Script**: `Prepare_weather.py`

```
python Prepare_weather.py
```

**What it does:**
- Loads raw daily weather data (`weatherData.csv`) from Kaggle
- Simulates Kalmunai weather data from Ampara (nearest district) with subtle noise
- Fills in missing dates (Jun 2024 → Dec 2025) using seasonal historical sampling
- Aggregates daily weather readings into weekly averages matching the dengue week ranges
- Weather features include: temperature, rainfall, humidity, wind, radiation

**Output**: `Data/Output/Weather_Weekly.csv`

**Note**: This step may take **5–10 minutes** due to the large volume of daily weather records being aggregated.

### 6.3 Step 3: Merge Datasets

**Script**: `Merge.py`

```
python Merge.py
```

**What it does:**
- Merges dengue preprocessed data with weekly weather data (on District + Week)
- Adds geographic features (latitude, longitude, elevation) from locationData.csv
- Reorders columns into the final schema
- Formats dates as YYYY-MM-DD

**Output**: `Data/Output/Final_Dataset.xlsx`

### 6.4 Step 4: Simulate Gap Data

**Script**: `simulate_gap.py`

```
python simulate_gap.py
```

**What it does:**
- Detects today's date and calculates missing weeks between the last dataset entry and the current date
- Simulates missing week data using seasonal historical sampling (preserves outbreak patterns)
- Computes lag features dynamically for simulated weeks
- Backfills the Target_NextWeek column

**Output**: `Data/Output/Final_Dataset_simulated.xlsx`

**Note**: This script is designed to be run periodically to keep the dataset up-to-date. If the dataset is already current, it will exit with "No simulation needed."

### 6.5 Step 5: Train ML Models

**Script**: `Train_model.py`

```
python Train_model.py
```

**What it does:**
- Loads the simulated dataset
- Splits data into Train (up to Jan 2025), Validation (Feb–Jul 2025), and Test (Jul 2025+)
- Trains an XGBoost Regressor (700 trees, learning rate 0.02)
- Trains a Random Forest Regressor (300 trees, max depth 15) for comparison
- Evaluates both models on all three splits (MAE, RMSE, R²)
- Saves trained models as `.pkl` files
- Generates 8 evaluation plots in `Data/Output/plots/`

**Output**:
- `Data/Output/Final_model/Final_model_xgboost.pkl`
- `Data/Output/Final_model/model_random_forest.pkl`
- 8 PNG plots in `Data/Output/plots/`

**Expected accuracy**: ~75%+ R² on the validation set.

**Note**: Training takes **2–5 minutes** depending on your hardware.

---

## 7. Launching the Dashboard

1. Open a terminal in VS Code
2. Navigate to the dashboard folder:
   ```
   cd "Data_Normalization/dashboard"
   ```
3. Run the Streamlit application:
   ```
   streamlit run app.py
   ```
4. Streamlit will display a URL in the terminal:
   ```
   You can now view your Streamlit app in your browser.
   Local URL: http://localhost:8501
   ```
5. Your default web browser will automatically open the dashboard
6. If it does not open automatically, copy the URL and paste it into your browser

### Stopping the Dashboard

- Press **Ctrl+C** in the terminal where Streamlit is running
- Or simply close the terminal window

---

## 8. Using the Dashboard

### 8.1 Home Page

The Home page is the default landing page. It displays:

- **Hero Banner** — Project title, student details, university information
- **Latest Data Week** — Shows the most recent week of available data
- **Four KPI Cards**:
  - **Cases This Week** — Total national dengue cases for the latest week
  - **High Risk Districts** — Number of districts predicted as High Risk for next week
  - **Predicted Cases** — Total predicted national cases for next week
  - **Model Accuracy** — XGBoost R² score on the validation set
- **Top 5 High Risk Districts** — Cards showing the districts with the highest predicted cases, each with a risk badge (Low / Medium / High)
- **Risk Distribution Pie Chart** — Donut chart showing how many districts fall into Low, Medium, and High risk categories

### 8.2 Heatmap Page

Navigate to **🗺️ Heatmap** from the sidebar.

This page displays an **interactive map of Sri Lanka** using Folium:

- Each district is marked with a **colour-coded circle**:
  - 🔵 **Blue** = Low Risk (< 20 predicted cases)
  - 🟡 **Yellow** = Medium Risk (20–74 predicted cases)
  - 🔴 **Red** = High Risk (≥ 75 predicted cases)
- **Circle size** is proportional to the predicted case count
- **Hover over a circle** to see:
  - District name
  - Predicted cases for next week
  - Current week's cases
  - Risk level
- The right panel shows a **Risk Legend** with district counts per level
- Below the map is a **summary table** of all 26 districts

**Map Controls:**
- Scroll to zoom in/out
- Click and drag to pan
- Click on a circle marker for the tooltip

### 8.3 Predictions Page

Navigate to **📋 Predictions** from the sidebar.

This page shows a **sortable and filterable table** of predictions for all 26 districts:

- **Filter by Risk Level** — Use the multi-select dropdown to show only Low, Medium, or High risk districts
- **Sort by** — Sort by predicted cases (high to low, low to high) or by district name
- **Search District** — Select a specific district from the dropdown

Each row shows:
| Column | Description |
|--------|-------------|
| District | District name |
| Current Week | Cases reported in the latest data week |
| Predicted Next Week | AI-predicted cases for the upcoming week |
| Change | ▲ increase or ▼ decrease vs current week |
| Risk Level | Badge showing Low, Medium, or High |

At the bottom, click **⬇️ Download Predictions CSV** to export the filtered data as a CSV file.

### 8.4 District Deep Dive Page

Navigate to **📊 District Deep Dive** from the sidebar.

This page provides a detailed view for **a single district**:

1. **Select a district** from the dropdown at the top
2. **Four KPI cards** show:
   - Current week's cases
   - Predicted next week's cases
   - Week-on-week change (with colour coding)
   - Risk level
3. **Full Historical Trend Chart** — An interactive line chart showing:
   - Blue line: actual weekly cases over the entire data period
   - Red dashed line: forecasted next-week value
   - Dotted horizontal lines at 20 (Low/Medium threshold) and 75 (Medium/High threshold)
4. **Monthly Average Cases** — Bar chart showing the average weekly cases for the last 18 months

**Interacting with charts:**
- Hover over any point for exact values
- Use the toolbar (top-right of each chart) to zoom, pan, or download as PNG

### 8.5 Admin Login

Admin-only pages (Model Performance and Admin Panel) require authentication:

1. Find the **🔐 Admin Login** section in the sidebar
2. Enter the credentials:
   - **Username**: `admin`
   - **Password**: `dengue@2025`
3. Click **Login**
4. A badge showing **👤 admin** will appear in the sidebar
5. Two new pages will appear in the sidebar: **⚙️ Model Performance** and **🔧 Admin Panel**

To logout, click the **Logout** button in the sidebar.

### 8.6 Model Performance Page (Admin)

Navigate to **⚙️ Model Performance** from the sidebar (requires login).

This page explains and visualises the AI model's accuracy:

**Metrics Explained:**
- **R² Score** — How well the model explains variations in dengue cases (higher = better, 100% = perfect)
- **MAE** — Average error in cases per district per week (lower = better)
- **RMSE** — Similar to MAE but penalises large errors more heavily (lower = better)

**Visualisations:**
- **XGBoost vs Random Forest** — Side-by-side comparison of both models' metrics
- **Actual vs Predicted Scatter Plot** — Each dot is one district/week; dots closer to the diagonal red line = better accuracy
- **Top Feature Importances** — Bar chart showing which features the model relies on most
- **R² Across Train/Validation/Test** — Grouped bar chart showing how accuracy varies across data splits

### 8.7 Admin Panel — Upload & Retrain (Admin)

Navigate to **🔧 Admin Panel** from the sidebar (requires login).

This page has two tabs:

#### Tab 1: Upload & Sync Data

**Purpose**: Add new weekly data when new epidemiological reports become available.

**Steps:**
1. Click **⬇️ Download Full Template** to download a CSV template with all required columns
2. Fill in the new rows in the template:
   - Each row = one district for one week
   - Required columns include: WeekStart, WeekEnd, District, WeeklyCases, weather features, lag features, etc.
3. Save the file as CSV
4. Drag and drop the CSV into the upload box (or click to browse)
5. Review the preview table showing the first 5 rows
6. Click **🚀 Update Database**
7. The system will merge new rows into the master dataset, removing duplicates
8. A success message and balloon animation will confirm the update

#### Tab 2: Retrain Model

**Purpose**: Retrain the AI model after uploading new data to improve predictions.

**Steps:**
1. Switch to the **🔄 Retrain Model** tab
2. Click **🔄 Start AI Retraining**
3. A spinner will appear while the model trains (~2–5 minutes)
4. Once complete, the final accuracy metrics will be displayed
5. The new models are automatically saved and will be used for all future predictions

**Important**: Always upload new data (Tab 1) *before* retraining (Tab 2) to ensure the model learns from the latest information.

---

## 9. Troubleshooting

### Common Issues and Solutions

| Issue | Cause | Solution |
|-------|-------|----------|
| `python` command not found | Python not added to PATH | Reinstall Python with "Add to PATH" checked |
| `streamlit` command not found | Streamlit not installed | Run `pip install streamlit` |
| `ModuleNotFoundError: No module named 'xgboost'` | Missing dependency | Run `pip install xgboost` |
| `FileNotFoundError: Final_Dataset_simulated.xlsx` | Pipeline not run | Run scripts in order: Preprocess → Prepare_weather → Merge → simulate_gap → Train_model |
| Dashboard opens but shows error | Model files missing | Run `python Train_model.py` from the `Data_Normalization` folder |
| UiPath packages fail to restore | Wrong UiPath version | Use UiPath Studio 2024.10+ Community Edition |
| Heatmap page shows "Run pip install folium..." | Folium not installed | Run `pip install folium streamlit-folium` |
| Port 8501 already in use | Another Streamlit instance running | Close the other instance or run `streamlit run app.py --server.port 8502` |
| Upload fails in Admin Panel | Incorrect CSV format | Download the template first, then fill it in; ensure column names match exactly |
| Retraining hangs or fails | Insufficient RAM | Close other applications; ensure at least 4 GB RAM is available |
| `UnicodeDecodeError` when uploading CSV | File encoding issue | Save the CSV in UTF-8 encoding |

### Checking Python Package Versions

To verify all packages are correctly installed:
```
pip list | findstr "pandas numpy xgboost scikit-learn streamlit plotly folium"
```

### Resetting the Dashboard

If the dashboard gets into an unexpected state:
1. Stop the dashboard (Ctrl+C in terminal)
2. Clear Streamlit's cache:
   ```
   streamlit cache clear
   ```
3. Restart:
   ```
   streamlit run app.py
   ```

---

## 10. Glossary

| Term | Definition |
|------|------------|
| **Dengue** | A mosquito-borne viral disease common in tropical regions including Sri Lanka |
| **District** | An administrative division of Sri Lanka; there are 26 districts |
| **Epidemiology Unit** | The government body responsible for tracking disease outbreaks in Sri Lanka |
| **WER** | Weekly Epidemiological Report — published PDF containing weekly case data |
| **Feature Engineering** | Creating new data variables (features) from raw data to improve model accuracy |
| **Lag Features** | Previous weeks' case counts used as input to predict the next week |
| **Rolling Mean** | Average of the last N weeks' values, used to smooth out fluctuations |
| **XGBoost** | eXtreme Gradient Boosting — a machine learning algorithm that builds an ensemble of decision trees |
| **Random Forest** | An ensemble ML algorithm that averages predictions from many independent decision trees |
| **R² Score** | Coefficient of determination — measures how well predictions match actual values (0–100%) |
| **MAE** | Mean Absolute Error — average prediction error in the same units as the target |
| **RMSE** | Root Mean Square Error — similar to MAE but penalises larger errors more heavily |
| **Risk Level** | Classification of predicted cases: Low (< 20), Medium (20–74), High (≥ 75) |
| **UiPath** | Robotic Process Automation (RPA) software used to extract data from PDFs |
| **Streamlit** | A Python framework for building interactive web dashboards |
| **Plotly** | A charting library for creating interactive visualisations |
| **Folium** | A Python library for creating interactive maps |
| **pickle (.pkl)** | A Python file format for saving trained machine learning models |
| **Simulated Data** | Data generated to fill gaps between the last real data point and the current date |

---

*End of User Manual*
