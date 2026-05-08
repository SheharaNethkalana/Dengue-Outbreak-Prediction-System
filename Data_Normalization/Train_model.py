"""
Dengue Outbreak Prediction — Model Training Script

Input  : Final_Dataset_simulated.xlsx
Outputs: Data/Output/Final_model/Final_model_xgboost.pkl
         Data/Output/Final_model/model_random_forest.pkl
         Data/Output/plots/ (8 evaluation plots)

Model     : XGBoost Regressor (primary) + Random Forest (comparison)
Target    : Target_NextWeek — predicted dengue cases next week
Split     : Fixed date boundaries (Train / Val / Test)

Risk labels:
  Low    -> predicted cases < 20
  Medium -> 20 <= predicted cases < 75
  High   -> predicted cases >= 75
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 0. Config

INPUT_FILE  = "Data/Input/Final_Dataset_simulated.xlsx"
MODEL_DIR   = "Data/Output/Final_model"
PLOT_DIR    = "Data/Output/plots"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR,  exist_ok=True)

RISK_LOW_MAX    = 20
RISK_MEDIUM_MAX = 75


def risk_label(cases):
    if cases < RISK_LOW_MAX:
        return "Low"
    elif cases < RISK_MEDIUM_MAX:
        return "Medium"
    else:
        return "High"


def evaluate(model, X, y, label):
    pred = np.clip(model.predict(X), 0, None)
    mae  = mean_absolute_error(y, pred)
    rmse = np.sqrt(mean_squared_error(y, pred))
    r2   = r2_score(y, pred)
    print(f"  {label:<32}  MAE={mae:6.2f}  RMSE={rmse:7.2f}  R2={r2*100:.1f}%")
    return pred, mae, rmse, r2


# 1. Load dataset
print("Loading dataset...")
df = pd.read_excel(INPUT_FILE)
df['WeekStart'] = pd.to_datetime(df['WeekStart'])
print(f"  Shape: {df.shape[0]} rows x {df.shape[1]} columns")

# 2. Define features and target
DROP_COLS    = ['WeekStart', 'WeekEnd', 'District', 'Target_NextWeek']
FEATURE_COLS = [c for c in df.columns if c not in DROP_COLS]
TARGET_COL   = 'Target_NextWeek'

X = df[FEATURE_COLS]
y = df[TARGET_COL]

print(f"  Features : {len(FEATURE_COLS)} columns")
print(f"  Target   : {TARGET_COL}")

# 3. Time-based train / val / test split
TRAIN_END = pd.Timestamp('2025-01-25')
VAL_END   = pd.Timestamp('2025-07-05')

train_mask = df['WeekStart'] <= TRAIN_END
val_mask   = (df['WeekStart'] > TRAIN_END) & (df['WeekStart'] <= VAL_END)
test_mask  = df['WeekStart'] > VAL_END

X_train, y_train = X[train_mask], y[train_mask]
X_val,   y_val   = X[val_mask],   y[val_mask]
X_test,  y_test  = X[test_mask],  y[test_mask]

print(f"\nData split (fixed date boundaries):")
print(f"  Train : {len(X_train):>5} rows  ({df[train_mask]['WeekStart'].min().date()} to {df[train_mask]['WeekStart'].max().date()})")
print(f"  Val   : {len(X_val):>5} rows  ({df[val_mask]['WeekStart'].min().date()} to {df[val_mask]['WeekStart'].max().date()})")
print(f"  Test  : {len(X_test):>5} rows  ({df[test_mask]['WeekStart'].min().date()} to {df[test_mask]['WeekStart'].max().date()})")

# 4. Train XGBoost model
print("\nTraining XGBoost model...")
xgb_model = XGBRegressor(
    n_estimators=700, max_depth=5, learning_rate=0.02,
    subsample=0.8, colsample_bytree=0.8, min_child_weight=2,
    random_state=42, n_jobs=-1,
)
xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
print("  XGBoost training complete.")

# 5. Train Random Forest model (comparison)
print("Training Random Forest model...")
rf_model = RandomForestRegressor(
    n_estimators=300, max_depth=15, min_samples_leaf=3,
    random_state=42, n_jobs=-1,
)
rf_model.fit(X_train, y_train)
print("  Random Forest training complete.")

# 6. Evaluate both models
print("\n── Evaluation Results ───────────────────────────────")
xgb_train_pred, *_ = evaluate(xgb_model, X_train, y_train, "XGBoost      - Train")
xgb_val_pred, xgb_val_mae, xgb_val_rmse, xgb_val_r2 = evaluate(xgb_model, X_val, y_val, "XGBoost      - Validation")
xgb_test_pred, xgb_test_mae, xgb_test_rmse, xgb_test_r2 = evaluate(xgb_model, X_test, y_test, "XGBoost      - Test")
print()
rf_train_pred, *_ = evaluate(rf_model, X_train, y_train, "RandomForest - Train")
rf_val_pred, rf_val_mae, rf_val_rmse, rf_val_r2 = evaluate(rf_model, X_val, y_val, "RandomForest - Validation")
rf_test_pred, rf_test_mae, rf_test_rmse, rf_test_r2 = evaluate(rf_model, X_test, y_test, "RandomForest - Test")

# 7. Save trained models
xgb_path = os.path.join(MODEL_DIR, "Final_model_xgboost.pkl")
rf_path  = os.path.join(MODEL_DIR, "model_random_forest.pkl")
joblib.dump(xgb_model, xgb_path)
joblib.dump(rf_model,  rf_path)
print(f"\nModels saved:")
print(f"  {xgb_path}")
print(f"  {rf_path}")

# 8. Generate evaluation plots
print("\nGenerating evaluation plots...")
sns.set_theme(style="whitegrid", palette="muted")
BLUE  = "#1F4E79"
GREEN = "#375623"
RED   = "#C00000"
GREY  = "#888888"

# Plot 1: Actual vs Predicted scatter (XGBoost, Validation)
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(y_val, xgb_val_pred, alpha=0.4, s=20, color=BLUE, label="Predictions")
lims = [0, max(float(y_val.max()), float(xgb_val_pred.max())) * 1.05]
ax.plot(lims, lims, '--', color=RED, linewidth=1.5, label="Perfect prediction")
ax.set_xlabel("Actual Cases", fontsize=11)
ax.set_ylabel("Predicted Cases", fontsize=11)
ax.set_title("XGBoost - Actual vs Predicted (Validation Set)", fontsize=13, fontweight='bold')
ax.legend()
ax.text(0.05, 0.92, f"R2 = {xgb_val_r2*100:.1f}%\nMAE = {xgb_val_mae:.1f}",
        transform=ax.transAxes, fontsize=10, color=BLUE,
        bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor=BLUE))
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "01_actual_vs_predicted_xgb.png"), dpi=150)
plt.close()

# Plot 2: Residuals plot (XGBoost, Validation)
residuals = y_val.values - xgb_val_pred
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(xgb_val_pred, residuals, alpha=0.4, s=20, color=BLUE)
ax.axhline(0, color=RED, linestyle='--', linewidth=1.5)
ax.set_xlabel("Predicted Cases", fontsize=11)
ax.set_ylabel("Residuals (Actual - Predicted)", fontsize=11)
ax.set_title("XGBoost - Residuals Plot (Validation Set)", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "02_residuals_xgb.png"), dpi=150)
plt.close()

# Plot 3: XGBoost vs Random Forest metric comparison
fig, ax = plt.subplots(figsize=(8, 5))
metrics  = ['MAE', 'RMSE', 'R2 (%)']
xgb_vals = [xgb_val_mae, xgb_val_rmse, xgb_val_r2 * 100]
rf_vals  = [rf_val_mae,  rf_val_rmse,  rf_val_r2  * 100]
x = np.arange(len(metrics))
width = 0.35
bars1 = ax.bar(x - width/2, xgb_vals, width, label='XGBoost',      color=BLUE,  alpha=0.85)
bars2 = ax.bar(x + width/2, rf_vals,  width, label='Random Forest', color=GREEN, alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=11)
ax.set_title("XGBoost vs Random Forest - Validation Set Metrics", fontsize=13, fontweight='bold')
ax.legend()
for bar in list(bars1) + list(bars2):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"{bar.get_height():.1f}", ha='center', va='bottom', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "03_model_comparison.png"), dpi=150)
plt.close()

# Plot 4: Top 15 feature importances (XGBoost)
importance = pd.Series(xgb_model.feature_importances_, index=FEATURE_COLS)
importance = importance.sort_values(ascending=True).tail(15)
fig, ax = plt.subplots(figsize=(9, 6))
importance.plot(kind='barh', ax=ax, color=BLUE, alpha=0.85)
ax.set_title("XGBoost - Top 15 Feature Importances", fontsize=13, fontweight='bold')
ax.set_xlabel("Importance Score", fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "04_feature_importance_xgb.png"), dpi=150)
plt.close()

# Plot 5: Time series — Colombo district actual vs predicted
colombo_mask_val = df[val_mask]['District_Encoded'] == 0
if colombo_mask_val.sum() > 0:
    colombo_dates  = df[val_mask][colombo_mask_val]['WeekStart']
    colombo_actual = y_val[colombo_mask_val].values
    colombo_pred   = xgb_val_pred[colombo_mask_val.values]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(colombo_dates.values, colombo_actual, 'o-', color=BLUE, label='Actual',    linewidth=2)
    ax.plot(colombo_dates.values, colombo_pred,   's--', color=RED, label='Predicted', linewidth=2)
    ax.set_title("Colombo District - Actual vs Predicted (Validation Period)", fontsize=13, fontweight='bold')
    ax.set_xlabel("Week", fontsize=11)
    ax.set_ylabel("Weekly Cases", fontsize=11)
    ax.legend()
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "05_time_series_colombo.png"), dpi=150)
    plt.close()

# Plot 6: Risk label confusion matrix
actual_risk = [risk_label(v) for v in y_val.values]
pred_risk   = [risk_label(v) for v in xgb_val_pred]
risk_order  = ['Low', 'Medium', 'High']
conf = pd.crosstab(
    pd.Categorical(actual_risk, categories=risk_order),
    pd.Categorical(pred_risk,   categories=risk_order),
    rownames=['Actual'], colnames=['Predicted']
)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(conf, annot=True, fmt='d', cmap='Blues', ax=ax, linewidths=0.5, linecolor='white')
ax.set_title("Risk Label Confusion Matrix (Validation Set)", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "06_risk_confusion_matrix.png"), dpi=150)
plt.close()

# Plot 7: R² by district (horizontal bar chart)
district_r2 = {}
dist_df = df[val_mask].copy()
dist_df['Predicted'] = xgb_val_pred
for dist_enc in sorted(dist_df['District_Encoded'].unique()):
    sub = dist_df[dist_df['District_Encoded'] == dist_enc]
    if len(sub) >= 5:
        r2   = r2_score(sub[TARGET_COL], sub['Predicted'])
        name = df[df['District_Encoded'] == dist_enc]['District'].iloc[0]
        district_r2[name] = r2 * 100
dist_r2_series = pd.Series(district_r2).sort_values(ascending=True)
colors = [GREEN if v >= 73 else (BLUE if v >= 50 else RED) for v in dist_r2_series.values]
fig, ax = plt.subplots(figsize=(10, 8))
dist_r2_series.plot(kind='barh', ax=ax, color=colors, alpha=0.85)
ax.axvline(75, color=RED,  linestyle='--', linewidth=1.2, label='75% target')
ax.axvline(50, color=GREY, linestyle='--', linewidth=1.0, label='50% baseline')
ax.set_title("XGBoost R2 by District (Validation Set)", fontsize=13, fontweight='bold')
ax.set_xlabel("R2 (%)", fontsize=11)
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "07_r2_by_district.png"), dpi=150)
plt.close()

# Plot 8: R² across Train / Validation / Test
sets    = ['Train', 'Validation', 'Test']
xgb_r2s = [
    r2_score(y_train, np.clip(xgb_model.predict(X_train), 0, None)) * 100,
    xgb_val_r2  * 100,
    xgb_test_r2 * 100,
]
rf_r2s = [
    r2_score(y_train, np.clip(rf_model.predict(X_train), 0, None)) * 100,
    rf_val_r2  * 100,
    rf_test_r2 * 100,
]
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(sets, xgb_r2s, 'o-', color=BLUE,  linewidth=2, markersize=8, label='XGBoost')
ax.plot(sets, rf_r2s,  's-', color=GREEN, linewidth=2, markersize=8, label='Random Forest')
ax.axhline(75, color=RED, linestyle='--', linewidth=1.2, label='75% target')
for i, (v1, v2) in enumerate(zip(xgb_r2s, rf_r2s)):
    ax.text(i, v1 + 1.5, f"{v1:.1f}%", ha='center', fontsize=9, color=BLUE)
    ax.text(i, v2 - 3.0, f"{v2:.1f}%", ha='center', fontsize=9, color=GREEN)
ax.set_ylabel("R2 (%)", fontsize=11)
ax.set_title("R2 Across Train / Validation / Test", fontsize=13, fontweight='bold')
ax.legend()
ax.set_ylim(0, 105)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "08_r2_train_val_test.png"), dpi=150)
plt.close()

# 9. Print final summary
print("\n" + "="*55)
print("  FINAL MODEL ACCURACY  (Validation Set)")
print("="*55)
print(f"  XGBoost      R2  : {xgb_val_r2*100:.1f}%")
print(f"  XGBoost      MAE : {xgb_val_mae:.2f} cases/district/week")
print(f"  RandomForest R2  : {rf_val_r2*100:.1f}%")
print(f"  RandomForest MAE : {rf_val_mae:.2f} cases/district/week")
print("="*55)
print(f"\n  Selected model : XGBoost")
print(f"  Final accuracy : {xgb_val_r2*100:.1f}% R2  |  MAE = {xgb_val_mae:.2f}")
print(f"\n  Models saved in -> {MODEL_DIR}/")
print(f"  Plots  saved in -> {PLOT_DIR}/")
print("\nDone!")