# VitaRisk v3.0 — Real-World Obesity Risk & Metabolic Health Studio

A production-style, explainable health risk web application powered by **two real XGBoost models** trained on the authentic **UCI Machine Learning Repository #544** dataset (Palechor & de la Hoz Manotas, 2019), exact per-prediction **TreeSHAP explanations**, peer-reviewed clinical formulas, and **SQLite longitudinal progress tracking**.

---

## How This Project Works

```mermaid
flowchart LR
    A["UCI ID #544 Dataset<br/>(2,111 rows, 16 features)"] --> B["Deduplicate (2,087 clean)<br/>Stratified 80/20 + 5-Fold CV"]
    B --> C["XGBoost Full Model<br/>(16 features, xgb_full.json)"]
    B --> D["XGBoost Lifestyle-Only<br/>(14 features, NO Height/Weight)"]
    C --> E["Flask Backend (app.py)<br/>TreeSHAP + Counterfactuals + Clinical Math"]
    D --> E
    E --> F["SQLite DB<br/>(data/vitarisk.db)"]
    E --> G["5-Tab Web UI<br/>(Assessment, Progress, Batch CSV, Validation, Guide)"]
```

### Step-by-step pipeline
1. **Data Preparation & Training (`train_model.py`)**
   - Loads the authentic UCI ID #544 dataset (`data/obesity_dataset.csv`).
   - Removes **24 exact duplicate rows** *before* splitting (`2,111 → 2,087` clean records) so no duplicate leaks between train and test.
   - Encodes binary flags, ordinal frequency features (`CAEC`, `CALC`), and transport mode (`MTRANS`) into a fixed schema (`models/feature_schema.json`).
   - Evaluates 7 classifiers on the identical **80/20 stratified hold-out split** (`1,669` train / `418` test) and **5-fold Stratified Cross-Validation**, exporting genuine metrics and 7×7 confusion matrices to `models/metrics.json`.
   - Saves two native XGBoost JSON boosters (zero pickle dependency):
     - **`models/xgb_full.json`** — uses all 16 physical, demographic, eating, activity, and family history features.
     - **`models/xgb_lifestyle.json`** — excludes **Height and Weight** completely so it evaluates risk from lifestyle, diet, activity, age, sex, and family history alone.

2. **Real-Time Inference & Explainability (`app.py`)**
   - When a user submits their profile to `POST /api/predict`, the backend runs **both** XGBoost models and computes:
     - **7-class probability distributions** and an expected risk index (`0–100`).
     - **Exact TreeSHAP explanations** using XGBoost's native `pred_contribs=True`, revealing which specific inputs pushed *that individual's* prediction toward or away from the predicted class.
     - **Habit Counterfactual Simulations**: swaps individual modifiable habits (e.g., exercise frequency, vegetable intake, high-calorie food, calorie tracking, active commuting) and re-runs the Lifestyle-Only XGBoost model to measure real predicted risk shifts.
     - **Weight Sensitivity Curve**: runs 25 real predictions across ±28 kg while holding all other 15 inputs constant.

3. **Peer-Reviewed Clinical Calculations**
   - **BMI & Healthy Weight Range** with toggleable **WHO Standard** (`≥ 25` overweight, `≥ 30` obesity) and **Asian / South Asian** (`≥ 23` overweight, `≥ 25` obesity) cutoffs.
   - **Waist-to-Height Ratio (WHtR)** using the optional waist measurement and NICE/WHO `< 0.50` screening threshold.
   - **Mifflin-St Jeor (1990) BMR & TDEE** scaled by activity level (`FAF`), with safe minimum calorie floors (`1,200 kcal` Female / `1,500 kcal` Male), macro starting targets, and a **Goal Timeline Planner**.

4. **Persistence & Cohort Scoring**
   - **SQLite Progress Tracking (`data/vitarisk.db`)**: users can save check-ins (`POST /api/history`), plot longitudinal Weight & BMI trends, reload past assessments, or delete records anytime.
   - **Batch CSV Scoring (`POST /api/batch-predict`)**: scores up to 500 records per upload, auto-converts height in cm to m, flags any median-imputed optional columns explicitly, and exports results to CSV.

---

## Real-World Model Validation Results

All metrics below are freshly computed by `train_model.py` on the deduplicated UCI ID #544 dataset (`418` held-out test rows / 5-fold stratified CV):

| Model | Held-Out Test Acc | 5-Fold CV Acc | Macro F1 |
|---|---:|---:|---:|
| **XGBoost (16 Features)** | **95.69%** | **97.08% ± 1.00%** | **95.65%** |
| Random Forest (16 Features) | 94.74% | 95.49% ± 1.33% | 94.56% |
| Extra Trees (16 Features) | 93.54% | 94.25% ± 0.53% | 93.46% |
| Decision Tree (16 Features) | 91.63% | 93.87% ± 0.79% | 91.25% |
| Logistic Regression (scaled) | 89.23% | 90.28% ± 1.97% | 88.80% |
| **XGBoost (Lifestyle-Only, 14 Features)** | **84.69%** | **85.29% ± 1.56%** | **84.39%** |
| K-Nearest Neighbors (scaled) | 81.34% | 82.61% ± 0.77% | 79.69% |

---

## Uses of This Project

- **Personal Health & Wellness Screening**: Gives individuals a clearer picture of weight category, central adiposity risk (WHtR), daily calorie needs, and realistic weight-goal timelines in metric or imperial units.
- **Habit Risk Awareness (Beyond BMI)**: The Lifestyle-Only model helps people understand how daily eating, hydration, activity, commuting, and family history align with higher- or lower-risk patterns—even before weight changes show up.
- **Actionable Behavior Planning**: Counterfactual simulations highlight which *specific* single-habit change yields the largest predicted risk reduction for that user.
- **Longitudinal Self-Tracking**: Persistent SQLite check-ins let users monitor Weight, BMI, WHtR, and TDEE trends over weeks and months instead of relying on one-off snapshots.
- **Batch Cohort Screening & Research**: Nutritionists, educators, or community wellness programs can score anonymized CSV datasets (up to 500 rows) and inspect class distributions quickly.
- **Explainable AI (XAI) & Full-Stack ML Reference**: Serves as a clean, reproducible portfolio example covering leakage-free evaluation, native XGBoost deployment, TreeSHAP explanations, REST API design, and responsive frontend visualization.

---

## Advantages

- **Zero Fake Reports & Leakage-Free Metrics**: Every accuracy score, confusion matrix, and per-class F1 value is generated live from held-out validation data after removing exact duplicates.
- **Dual-Model Transparency**: Combines high-accuracy full-feature classification (`97.08%` CV) with a height/weight-free lifestyle model (`85.29%` CV), avoiding the trap of building a glorified BMI calculator.
- **Individualized Explanations (TreeSHAP)**: Users see *why* the model made their specific prediction rather than receiving an opaque black-box label.
- **Clinically Grounded Tools**: Includes Asian/South Asian BMI cutoffs, Waist-to-Height Ratio (addressing BMI's inability to measure central fat), Mifflin-St Jeor BMR/TDEE, and safe calorie floors.
- **No Fragile Pickle Compatibility Issues**: Boosters are stored in native XGBoost JSON format for fast, warning-free loading across Python/XGBoost versions.
- **Honest Batch Imputation**: Missing optional CSV columns are imputed with training-set medians and explicitly counted in the output table.
- **Privacy-Friendly & Self-Contained**: Runs locally with zero external CDN or cloud API dependencies, keeping check-ins inside a local SQLite database.

---

## Disadvantages & Limitations

- **Dataset Demographics & Synthetic Records**: UCI ID #544 contains `2,111` rows originally collected from young adults (primarily aged ~14–61) in Colombia, Peru, and Mexico, and includes SMOTE-synthesized records. Accuracy on older adults, different ethnicities, or clinical populations may differ.
- **Full Model BMI Dependence**: Because `NObeyesdad` labels in the dataset strongly reflect BMI (`Weight / Height²`), the 16-feature model naturally weights height and weight heavily (which is why the Lifestyle-Only model is provided alongside it).
- **Not a Medical Diagnosis**: Statistical classifications, BMI, WHtR, and TDEE are screening estimates—not diagnoses. They do not account for body composition (e.g., high muscle mass in athletes), pregnancy, medications, endocrine conditions (e.g., thyroid/PCOS), or lab biomarkers (HbA1c, lipids, blood pressure).
- **Self-Reported Input Bias**: Eating habits, water intake, exercise frequency, and waist measurements depend on accurate self-reporting; inaccurate estimates shift predictions and calorie targets.
- **Correlation vs. Causation in Counterfactuals**: Lifestyle-Only counterfactuals reflect statistical patterns learned from the training dataset, *not* guaranteed clinical outcomes for an individual.
- **Local Single-User Database (No Auth)**: `data/vitarisk.db` is designed for local or single-user deployment and does not include user accounts, authentication, encryption at rest, or multi-tenant isolation.

---

## Quick Start

```bash
pip install -r requirements.txt
python train_model.py   # optional: retrains models & regenerates metrics.json
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

---

## Project Structure

```text
Obesity-Prediction-Web-Application-main/
├── app.py                     # Flask API, dual XGBoost + TreeSHAP, clinical math, SQLite
├── train_model.py             # Reproducible leakage-free training & 5-fold CV pipeline
├── requirements.txt           # Python dependencies
├── data/
│   ├── obesity_dataset.csv    # Authentic UCI ID #544 dataset (2,111 rows)
│   └── vitarisk.db            # Local SQLite check-in database (git-ignored)
├── models/
│   ├── xgb_full.json          # Native 16-feature XGBoost booster
│   ├── xgb_lifestyle.json     # Native 14-feature Lifestyle-Only XGBoost booster
│   ├── feature_schema.json    # Exact feature order, encodings, training medians
│   └── metrics.json           # Genuine test metrics, 5-fold CV, confusion matrices
├── templates/index.html       # Responsive 5-tab web UI
└── static/
    ├── css/style.css          # Light/dark theme & print-friendly report styles
    └── js/app.js              # Interactive SVG charts, SHAP, counterfactuals, SQLite UI
```

---

## Medical Disclaimer

This software is intended strictly for educational, research, and informational screening purposes. It does not provide medical advice, diagnosis, or treatment. Always consult a qualified physician or registered dietitian before making significant changes to your diet, exercise routine, or health care plan.
