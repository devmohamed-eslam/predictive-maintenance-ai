# Predictive Maintenance AI (`predictive-maintenance-ai`)

A machine learning project for predictive maintenance using **Random Forest** to forecast equipment failure risk from operational telemetry (`Temperature_C`, `Voltage_V`, `Current_A`, and `Runtime_Hours`), complete with feature engineering, cross-validation, cost-aware threshold tuning, diagnostic explanations, and model serialization.

---

## Key Features

* **Domain Feature Engineering:** Computes `Apparent_Power_kVA`, `Voltage_Deviation_V`, `Thermal_Runtime_Index`, and `High_Temp_Flag` to capture electrical and thermal stress patterns.
* **Leak-Free Scikit-Learn Pipeline:** Combines `StandardScaler` (`ColumnTransformer`) and a tuned `RandomForestClassifier` (`class_weight='balanced_subsample'`).
* **Stratified 5-Fold Cross-Validation:** Evaluates **PR-AUC** (`average_precision`) across splits to handle class imbalance reliably.
* **F2-Score Threshold Tuning:** Optimizes the classification threshold (`beta = 2.0`) to prioritize **Recall** (catching actual failures early without missing critical units).
* **Equipment Diagnostics (`diagnose_equipment`):** Outputs failure risk percentage, alert status (`MAINTENANCE_REQUIRED` / `NORMAL`), and human-readable diagnostic notes.
* **Artifact Serialization:** Exports the trained pipeline (`predictive_maintenance_pipeline.joblib`) and metadata (`model_metadata.json`).

---

## Tech Stack

* **Language & Data:** Python, NumPy, Pandas
* **Machine Learning:** Scikit-Learn (`Pipeline`, `ColumnTransformer`, `StandardScaler`, `RandomForestClassifier`, `StratifiedKFold`)
* **Visualization & Persistence:** Matplotlib, Seaborn, Joblib, JSON

---

## How to Run

1. Open `predictive_maintenance.ipynb` in **Google Colab** or **Jupyter Notebook**.
2. Run all cells to generate telemetry, train and evaluate the pipeline, view diagnostic charts, and export the model artifacts.

---

## Output Artifacts

* `predictive_maintenance.ipynb` — Full end-to-end training, evaluation, visualization, and inference notebook.
* `predictive_maintenance_pipeline.joblib` — Saved preprocessing + Random Forest model pipeline.
* `model_metadata.json` — Model version, decision threshold, feature list, and evaluation metrics.
