"""
VitaRisk — Real-World Obesity Risk & Metabolic Health Studio

Powered by:
  - 16-feature XGBoost classifier trained on UCI ID #544 (deduplicated, stratified 80/20 + 5-fold CV)
  - 14-feature Lifestyle-Only XGBoost classifier (NO height/weight — genuine habit-risk screening)
  - Exact per-prediction TreeSHAP contributions via XGBoost pred_contribs=True
  - Peer-reviewed clinical calculations: WHO & Asian/South Asian BMI, WHtR (NICE/WHO), Mifflin-St Jeor BMR/TDEE
  - Persistent SQLite check-in database for longitudinal progress tracking
"""

import csv
import io
import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from flask import Flask, Response, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DB_PATH = DATA_DIR / "vitarisk.db"

FULL_MODEL_PATH = MODELS_DIR / "xgb_full.json"
LIFE_MODEL_PATH = MODELS_DIR / "xgb_lifestyle.json"
SCHEMA_PATH = MODELS_DIR / "feature_schema.json"
METRICS_PATH = MODELS_DIR / "metrics.json"

DATA_DIR.mkdir(parents=True, exist_ok=True)

# Central branding config (optional)
APP_CONFIG = {
    "app_name": "VitaRisk",
    "app_tagline": "Real-World Obesity Risk & Metabolic Health Studio",
    "author_name": "",
    "author_role": "Applied Machine Learning",
    "author_email": "",
    "author_github": "",
    "version": "3.0.0",
}

CLASS_META = {
    "Insufficient_Weight": {
        "display": "Insufficient Weight",
        "short": "Underweight",
        "color": "#0284c7",
        "bg": "#e0f2fe",
        "severity": 0,
        "bmi_range": "< 18.5",
        "summary": "Below standard healthy weight range. Emphasize nutrient-dense energy intake, strength training, and medical screening if weight loss was unintended.",
    },
    "Normal_Weight": {
        "display": "Normal Weight",
        "short": "Normal",
        "color": "#059669",
        "bg": "#d1fae5",
        "severity": 1,
        "bmi_range": "18.5 – 24.9",
        "summary": "Within the healthy reference range. Focus on preserving lean mass, consistent sleep, hydration, and regular preventive screenings.",
    },
    "Overweight_Level_I": {
        "display": "Overweight Level I",
        "short": "Overweight I",
        "color": "#d97706",
        "bg": "#fef3c7",
        "severity": 2,
        "bmi_range": "25.0 – 27.4",
        "summary": "Mildly above the healthy weight range. Small daily nutrition and movement upgrades reliably move risk downward.",
    },
    "Overweight_Level_II": {
        "display": "Overweight Level II",
        "short": "Overweight II",
        "color": "#ea580c",
        "bg": "#ffedd5",
        "severity": 3,
        "bmi_range": "27.5 – 29.9",
        "summary": "Moderately above the healthy weight range. Structured protein/fiber balance plus aerobic and resistance exercise helps lower cardiometabolic risk.",
    },
    "Obesity_Type_I": {
        "display": "Obesity Type I",
        "short": "Obesity I",
        "color": "#e11d48",
        "bg": "#ffe4e6",
        "severity": 4,
        "bmi_range": "30.0 – 34.9",
        "summary": "Class I obesity range. A modest sustained calorie deficit, joint-friendly movement, and baseline blood pressure/HbA1c/lipid checks are recommended.",
    },
    "Obesity_Type_II": {
        "display": "Obesity Type II",
        "short": "Obesity II",
        "color": "#dc2626",
        "bg": "#fee2e2",
        "severity": 5,
        "bmi_range": "35.0 – 39.9",
        "summary": "Class II obesity range with elevated cardiometabolic risk. Partnering with a physician or registered dietitian is strongly advised.",
    },
    "Obesity_Type_III": {
        "display": "Obesity Type III",
        "short": "Obesity III",
        "color": "#9f1239",
        "bg": "#fce7f3",
        "severity": 6,
        "bmi_range": "≥ 40.0",
        "summary": "Class III obesity range. Comprehensive clinical care covering tailored nutrition, safe mobility, sleep apnea screening, and evidence-based treatment is safest.",
    },
}

FEATURE_LABELS = {
    "Gender": "Biological Sex",
    "Age": "Age",
    "Height": "Height",
    "Weight": "Body Weight",
    "family_history_with_overweight": "Family History",
    "FAVC": "High-Calorie Food (FAVC)",
    "FCVC": "Vegetable Intake (FCVC)",
    "NCP": "Main Meals / Day",
    "CAEC": "Snacking Between Meals",
    "SMOKE": "Smoking",
    "CH2O": "Water Intake (L/day)",
    "SCC": "Calorie Tracking (SCC)",
    "FAF": "Physical Activity (FAF)",
    "TUE": "Screen Time (TUE)",
    "CALC": "Alcohol Frequency",
    "MTRANS_code": "Transportation Mode",
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

# Load trained native models & authentic schema/metrics
schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
metrics_data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

CLASS_LABELS = schema["class_labels"]
FULL_FEATURES = schema["full_features"]
LIFESTYLE_FEATURES = schema["lifestyle_features"]
BINARY_MAPS = schema["binary_maps"]
ORDINAL_MAPS = schema["ordinal_maps"]
MTRANS_VALUES = schema["mtrans_values"]
MTRANS_MAP = {v: i for i, v in enumerate(MTRANS_VALUES)}
MEDIANS = schema["medians"]

full_booster = xgb.Booster()
full_booster.load_model(str(FULL_MODEL_PATH))

life_booster = xgb.Booster()
life_booster.load_model(str(LIFE_MODEL_PATH))


# ---------- SQLite Persistence ----------
def get_db():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS checkins (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                label TEXT NOT NULL DEFAULT 'Personal Check-In',
                gender TEXT NOT NULL,
                age REAL NOT NULL,
                height_m REAL NOT NULL,
                weight_kg REAL NOT NULL,
                waist_cm REAL,
                bmi REAL NOT NULL,
                whtr REAL,
                tdee REAL NOT NULL,
                predicted_key TEXT NOT NULL,
                predicted_label TEXT NOT NULL,
                confidence REAL NOT NULL,
                lifestyle_key TEXT NOT NULL,
                lifestyle_label TEXT NOT NULL,
                lifestyle_risk_score REAL NOT NULL,
                inputs_json TEXT NOT NULL
            )
        """)
        conn.commit()


init_db()


# ---------- Parsing & Validation ----------
def clamp(val, lo, hi):
    return max(lo, min(hi, val))


def norm_binary(raw, col_name):
    if raw is None or str(raw).strip() == "":
        return None
    s = str(raw).strip().lower()
    if col_name == "Gender":
        if s in ("0", "female", "f"):
            return 0
        if s in ("1", "male", "m"):
            return 1
    else:
        if s in ("0", "no", "n", "false"):
            return 0
        if s in ("1", "yes", "y", "true"):
            return 1
    raise ValueError(f"Invalid value '{raw}' for {col_name}.")


def norm_ordinal(raw, col_name):
    if raw is None or str(raw).strip() == "":
        return None
    s = str(raw).strip().lower()
    lut = {k.lower(): v for k, v in ORDINAL_MAPS[col_name].items()}
    if s in lut:
        return lut[s]
    try:
        iv = int(float(s))
        if 0 <= iv <= 3:
            return iv
    except ValueError:
        pass
    raise ValueError(f"Invalid value '{raw}' for {col_name}. Expected one of {list(ORDINAL_MAPS[col_name].keys())}.")


def norm_mtrans(raw):
    if raw is None or str(raw).strip() == "":
        return None
    s = str(raw).strip().lower().replace(" ", "_")
    aliases = {
        "car": "Automobile",
        "automobile": "Automobile",
        "auto": "Automobile",
        "bike": "Bike",
        "bicycle": "Bike",
        "cycling": "Bike",
        "motorbike": "Motorbike",
        "motorcycle": "Motorbike",
        "public": "Public_Transportation",
        "public_transit": "Public_Transportation",
        "public_transportation": "Public_Transportation",
        "transit": "Public_Transportation",
        "bus": "Public_Transportation",
        "train": "Public_Transportation",
        "walking": "Walking",
        "walk": "Walking",
    }
    if s in aliases:
        return MTRANS_MAP[aliases[s]]
    try:
        iv = int(float(s))
        if 0 <= iv < len(MTRANS_VALUES):
            return iv
    except ValueError:
        pass
    raise ValueError(f"Invalid transportation '{raw}'.")


def parse_full_features(payload, allow_impute=False):
    """Parse user payload into exact 16-feature dict matching training schema."""
    imputed = []

    def get_key(*keys):
        for k in keys:
            if k in payload and payload[k] is not None and str(payload[k]).strip() != "":
                return payload[k]
        return None

    gender_raw = get_key("gender", "Gender")
    gender = norm_binary(gender_raw, "Gender")
    if gender is None:
        raise ValueError("Gender is required (Female or Male).")

    height_raw = get_key("height_m", "height", "Height")
    if height_raw is None:
        raise ValueError("Height is required.")
    height_m = float(height_raw)
    if height_m > 3.0:
        height_m = height_m / 100.0
    if not (1.0 <= height_m <= 2.5):
        raise ValueError("Height must be between 1.0 m (100 cm) and 2.5 m (250 cm).")

    weight_raw = get_key("weight_kg", "weight", "Weight")
    if weight_raw is None:
        raise ValueError("Weight is required.")
    weight_kg = float(weight_raw)
    if not (25.0 <= weight_kg <= 250.0):
        raise ValueError("Weight must be between 25 kg and 250 kg.")

    def parse_num(keys, feat_name, lo, hi):
        raw = get_key(*keys)
        if raw is None:
            if allow_impute:
                imputed.append(feat_name)
                return float(MEDIANS[feat_name])
            raise ValueError(f"{FEATURE_LABELS[feat_name]} is required.")
        v = float(raw)
        if not (lo <= v <= hi):
            raise ValueError(f"{FEATURE_LABELS[feat_name]} must be between {lo} and {hi}.")
        return v

    def parse_bin(keys, feat_name):
        raw = get_key(*keys)
        v = norm_binary(raw, feat_name)
        if v is None:
            if allow_impute:
                imputed.append(feat_name)
                return int(round(MEDIANS[feat_name]))
            raise ValueError(f"{FEATURE_LABELS[feat_name]} is required.")
        return v

    def parse_ord(keys, feat_name):
        raw = get_key(*keys)
        v = norm_ordinal(raw, feat_name)
        if v is None:
            if allow_impute:
                imputed.append(feat_name)
                return int(round(MEDIANS[feat_name]))
            raise ValueError(f"{FEATURE_LABELS[feat_name]} is required.")
        return v

    raw_mt = get_key("mtrans", "MTRANS", "mtrans_code")
    mt = norm_mtrans(raw_mt)
    if mt is None:
        if allow_impute:
            imputed.append("MTRANS_code")
            mt = int(round(MEDIANS["MTRANS_code"]))
        else:
            raise ValueError("Transportation mode is required.")

    feats = {
        "Gender": int(gender),
        "Age": parse_num(("age", "Age"), "Age", 10, 100),
        "Height": float(height_m),
        "Weight": float(weight_kg),
        "family_history_with_overweight": parse_bin(("family_history", "family_history_with_overweight"), "family_history_with_overweight"),
        "FAVC": parse_bin(("favc", "FAVC"), "FAVC"),
        "FCVC": parse_num(("fcvc", "FCVC"), "FCVC", 1.0, 3.0),
        "NCP": parse_num(("ncp", "NCP"), "NCP", 1.0, 4.0),
        "CAEC": parse_ord(("caec", "CAEC"), "CAEC"),
        "SMOKE": parse_bin(("smoke", "SMOKE"), "SMOKE"),
        "CH2O": parse_num(("ch2o", "CH2O"), "CH2O", 0.5, 4.0),
        "SCC": parse_bin(("scc", "SCC"), "SCC"),
        "FAF": parse_num(("faf", "FAF"), "FAF", 0.0, 3.0),
        "TUE": parse_num(("tue", "TUE"), "TUE", 0.0, 2.0),
        "CALC": parse_ord(("calc", "CALC"), "CALC"),
        "MTRANS_code": int(mt),
    }

    waist_raw = get_key("waist_cm", "waist")
    waist_cm = None
    if waist_raw is not None:
        waist_cm = float(waist_raw)
        if not (40.0 <= waist_cm <= 200.0):
            raise ValueError("Waist circumference must be between 40 cm and 200 cm.")

    return feats, waist_cm, imputed


def format_feature_value(feat, val):
    if feat == "Gender":
        return "Female" if val == 0 else "Male"
    if feat in ("family_history_with_overweight", "FAVC", "SMOKE", "SCC"):
        return "Yes" if val == 1 else "No"
    if feat in ("CAEC", "CALC"):
        inv = {v: k for k, v in ORDINAL_MAPS[feat].items()}
        return inv.get(int(val), str(val))
    if feat == "MTRANS_code":
        return MTRANS_VALUES[int(val)].replace("_", " ")
    if feat == "Height":
        return f"{val:.2f} m"
    if feat == "Weight":
        return f"{val:.1f} kg"
    if feat == "Age":
        return f"{val:.0f} yrs"
    if feat == "CH2O":
        return f"{val:.1f} L/day"
    if feat == "FAF":
        return f"{val:.1f} / 3"
    if feat == "TUE":
        return f"{val:.1f} / 2"
    if feat == "FCVC":
        return f"{val:.1f} / 3"
    return f"{val:.1f}"


# ---------- ML Inference + Exact TreeSHAP Explanations ----------
def run_booster_with_shap(booster, feat_dict, feat_order):
    df = pd.DataFrame([[feat_dict[f] for f in feat_order]], columns=feat_order)
    dm = xgb.DMatrix(df)
    probs = booster.predict(dm)[0]
    top_idx = int(np.argmax(probs))
    top_key = CLASS_LABELS[top_idx]

    # Exact TreeSHAP contributions: shape (1, num_class, num_features + 1)
    contribs = booster.predict(dm, pred_contribs=True)[0]
    class_contribs = contribs[top_idx, :-1]  # drop bias term

    shap_items = []
    for f, c in zip(feat_order, class_contribs):
        shap_items.append({
            "feature": f,
            "label": FEATURE_LABELS[f],
            "value": format_feature_value(f, feat_dict[f]),
            "contribution": round(float(c), 4),
            "direction": "toward" if c >= 0 else "away",
        })
    shap_items.sort(key=lambda x: abs(x["contribution"]), reverse=True)

    prob_list = [
        {
            "key": CLASS_LABELS[i],
            "label": CLASS_META[CLASS_LABELS[i]]["display"],
            "short": CLASS_META[CLASS_LABELS[i]]["short"],
            "probability": round(float(probs[i]) * 100, 2),
            "color": CLASS_META[CLASS_LABELS[i]]["color"],
        }
        for i in range(len(CLASS_LABELS))
    ]
    prob_list.sort(key=lambda x: x["probability"], reverse=True)

    # Expected severity index 0..100
    exp_sev = sum(CLASS_META[CLASS_LABELS[i]]["severity"] * float(probs[i]) for i in range(len(CLASS_LABELS)))
    risk_score = round((exp_sev / 6.0) * 100, 1)

    return top_idx, top_key, float(probs[top_idx]) * 100.0, prob_list, risk_score, shap_items


def compute_weight_curve(feat_dict):
    w0 = feat_dict["Weight"]
    lo = max(35.0, round(w0 - 28.0))
    hi = min(180.0, round(w0 + 28.0))
    weights = np.linspace(lo, hi, 25)
    rows = []
    for w in weights:
        r = dict(feat_dict)
        r["Weight"] = float(w)
        rows.append([r[f] for f in FULL_FEATURES])
    df = pd.DataFrame(rows, columns=FULL_FEATURES)
    all_probs = full_booster.predict(xgb.DMatrix(df))
    hm = feat_dict["Height"]
    points = []
    for w, p in zip(weights, all_probs):
        exp_sev = sum(CLASS_META[CLASS_LABELS[i]]["severity"] * float(p[i]) for i in range(len(CLASS_LABELS)))
        top_key = CLASS_LABELS[int(np.argmax(p))]
        points.append({
            "weight": round(float(w), 1),
            "bmi": round(float(w) / (hm ** 2), 1),
            "risk_score": round((exp_sev / 6.0) * 100, 1),
            "predicted_class": CLASS_META[top_key]["short"],
            "color": CLASS_META[top_key]["color"],
        })
    return points


def compute_lifestyle_counterfactuals(feat_dict, base_risk):
    """Test real single-habit improvements on the Lifestyle-Only XGBoost model."""
    scenarios = []
    tests = []

    if feat_dict["FAF"] < 2.5:
        tests.append(("Exercise 3–5× / week (FAF → 2.5)", {"FAF": 2.5}))
    if feat_dict["FAVC"] == 1:
        tests.append(("Cut frequent high-calorie foods (FAVC → No)", {"FAVC": 0}))
    if feat_dict["FCVC"] < 2.8:
        tests.append(("Eat vegetables with most meals (FCVC → 3.0)", {"FCVC": 3.0}))
    if feat_dict["CH2O"] < 2.5:
        tests.append(("Increase water intake to 2.5+ L/day", {"CH2O": 2.8}))
    if feat_dict["CAEC"] >= 2:
        tests.append(("Reduce frequent snacking (CAEC → Sometimes)", {"CAEC": 1}))
    if feat_dict["TUE"] > 0.5:
        tests.append(("Reduce recreational screen time (TUE → 0.5)", {"TUE": 0.5}))
    if feat_dict["MTRANS_code"] in (0, 2, 3):  # Auto, Motorbike, Public
        tests.append(("Switch to active commuting (Walking)", {"MTRANS_code": MTRANS_MAP["Walking"]}))
    if feat_dict["SCC"] == 0:
        tests.append(("Monitor daily calorie intake (SCC → Yes)", {"SCC": 1}))

    if not tests:
        return []

    rows = []
    for _, patch in tests:
        r = dict(feat_dict)
        r.update(patch)
        rows.append([r[f] for f in LIFESTYLE_FEATURES])
    df = pd.DataFrame(rows, columns=LIFESTYLE_FEATURES)
    all_probs = life_booster.predict(xgb.DMatrix(df))

    for (label, _), p in zip(tests, all_probs):
        exp_sev = sum(CLASS_META[CLASS_LABELS[i]]["severity"] * float(p[i]) for i in range(len(CLASS_LABELS)))
        new_risk = round((exp_sev / 6.0) * 100, 1)
        delta = round(new_risk - base_risk, 1)
        top_key = CLASS_LABELS[int(np.argmax(p))]
        scenarios.append({
            "change": label,
            "new_risk_score": new_risk,
            "delta": delta,
            "new_class": CLASS_META[top_key]["display"],
            "new_color": CLASS_META[top_key]["color"],
        })

    # Show the most impactful reductions first
    scenarios.sort(key=lambda s: s["delta"])
    return scenarios


# ---------- Peer-Reviewed Clinical Calculations ----------
def bmi_classification(bmi, standard="who"):
    if standard == "asian":
        # WHO Western Pacific / South Asian cutoffs
        if bmi < 18.5:
            return "Underweight", 18.5, 22.9
        if bmi < 23.0:
            return "Normal Weight", 18.5, 22.9
        if bmi < 25.0:
            return "Overweight (Asian cutoff)", 18.5, 22.9
        if bmi < 30.0:
            return "Obesity Class I (Asian cutoff)", 18.5, 22.9
        return "Obesity Class II+ (Asian cutoff)", 18.5, 22.9
    else:
        if bmi < 18.5:
            return "Underweight", 18.5, 24.9
        if bmi < 25.0:
            return "Normal Weight", 18.5, 24.9
        if bmi < 30.0:
            return "Overweight", 18.5, 24.9
        if bmi < 35.0:
            return "Obesity Class I", 18.5, 24.9
        if bmi < 40.0:
            return "Obesity Class II", 18.5, 24.9
        return "Obesity Class III", 18.5, 24.9


def whtr_assessment(waist_cm, height_m):
    if waist_cm is None:
        return None
    ratio = waist_cm / (height_m * 100.0)
    if ratio < 0.40:
        cat, color = "Low central adiposity", "#0284c7"
    elif ratio < 0.50:
        cat, color = "Healthy central range", "#059669"
    elif ratio < 0.60:
        cat, color = "Increased cardiometabolic risk", "#d97706"
    else:
        cat, color = "High cardiometabolic risk", "#dc2626"
    return {
        "waist_cm": round(waist_cm, 1),
        "ratio": round(ratio, 3),
        "category": cat,
        "color": color,
        "healthy_max_waist_cm": round(height_m * 50.0, 1),
        "source": "NICE / WHO Waist-to-Height Ratio guideline (< 0.50)",
    }


def compute_clinical_metabolic(feat_dict, bmi_std="who", target_weight_kg=None, pace_kg_week=0.5):
    g = feat_dict["Gender"]
    age = feat_dict["Age"]
    h_cm = feat_dict["Height"] * 100.0
    w = feat_dict["Weight"]
    faf = feat_dict["FAF"]

    bmi = w / (feat_dict["Height"] ** 2)
    bmi_cat, healthy_lo_bmi, healthy_hi_bmi = bmi_classification(bmi, bmi_std)
    healthy_min_kg = round(healthy_lo_bmi * (feat_dict["Height"] ** 2), 1)
    healthy_max_kg = round(healthy_hi_bmi * (feat_dict["Height"] ** 2), 1)

    # Mifflin-St Jeor equation (1990) — gold-standard resting metabolic rate estimate
    bmr = (10.0 * w) + (6.25 * h_cm) - (5.0 * age) + (5.0 if g == 1 else -161.0)
    # Map FAF (0..3) to standard activity multiplier (1.2 sedentary → 1.725 very active)
    if faf < 0.5:
        mult, act_label = 1.20, "Sedentary"
    elif faf < 1.5:
        mult, act_label = 1.375, "Lightly active"
    elif faf < 2.5:
        mult, act_label = 1.55, "Moderately active"
    else:
        mult, act_label = 1.725, "Very active"
    tdee = bmr * mult

    safe_floor = 1500.0 if g == 1 else 1200.0
    gentle_loss = max(safe_floor, tdee - 450.0)
    moderate_gain = tdee + 300.0

    # Macro split for healthy weight management (higher protein preserves lean mass)
    if w > healthy_max_kg:
        goal_kcal = gentle_loss
        goal_mode = "Gentle fat loss"
    elif w < healthy_min_kg:
        goal_kcal = moderate_gain
        goal_mode = "Healthy weight gain"
    else:
        goal_kcal = tdee
        goal_mode = "Weight maintenance"

    # Protein ~1.4 g/kg of reference/current weight capped sensibly
    ref_w = min(w, healthy_max_kg) if w > healthy_max_kg else w
    protein_g = round(clamp(ref_w * 1.4, 55.0, 180.0))
    fat_g = round((goal_kcal * 0.27) / 9.0)
    carbs_g = max(80, round((goal_kcal - (protein_g * 4.0) - (fat_g * 9.0)) / 4.0))

    # Goal timeline planner
    if target_weight_kg is None:
        if w > healthy_max_kg:
            target_weight_kg = healthy_max_kg
        elif w < healthy_min_kg:
            target_weight_kg = healthy_min_kg
        else:
            target_weight_kg = w
    target_weight_kg = clamp(float(target_weight_kg), healthy_min_kg * 0.92, healthy_max_kg * 1.35)
    pace = clamp(float(pace_kg_week or 0.5), 0.2, 1.0)
    diff = target_weight_kg - w

    if abs(diff) < 0.3:
        weeks = 0
        eta_date = datetime.now(timezone.utc).date().isoformat()
        daily_target_kcal = round(tdee)
        plan_note = "You are already at your target weight. Focus on maintenance and strength."
    else:
        weeks = int(np.ceil(abs(diff) / pace))
        eta_date = (datetime.now(timezone.utc).date() + timedelta(weeks=weeks)).isoformat()
        # ~7,700 kcal per kg body mass change
        daily_delta = (pace * 7700.0) / 7.0
        if diff < 0:
            raw_kcal = tdee - daily_delta
            daily_target_kcal = round(max(safe_floor, raw_kcal))
            plan_note = (
                f"Estimated calorie target clamped to the safe floor ({int(safe_floor)} kcal/day)."
                if raw_kcal < safe_floor
                else "Sustainable gradual pace aligned with clinical guidelines."
            )
        else:
            daily_target_kcal = round(tdee + daily_delta)
            plan_note = "Gradual surplus paired with resistance training supports lean mass gain."

    return {
        "bmi": round(bmi, 1),
        "bmi_standard": bmi_std,
        "bmi_category": bmi_cat,
        "healthy_min_kg": healthy_min_kg,
        "healthy_max_kg": healthy_max_kg,
        "bmr": round(bmr),
        "tdee": round(tdee),
        "activity_label": act_label,
        "activity_multiplier": mult,
        "recommended_water_l": round(clamp(w * 0.033, 1.8, 4.0), 1),
        "safe_calorie_floor": int(safe_floor),
        "goal_mode": goal_mode,
        "goal_calories": round(goal_kcal),
        "macros": {"protein_g": protein_g, "carbs_g": carbs_g, "fat_g": fat_g},
        "planner": {
            "target_weight_kg": round(target_weight_kg, 1),
            "weight_change_kg": round(diff, 1),
            "pace_kg_week": round(pace, 2),
            "estimated_weeks": weeks,
            "estimated_date": eta_date,
            "daily_calories": daily_target_kcal,
            "note": plan_note,
        },
        "sources": "BMI (WHO / Asian-Pacific); BMR/TDEE (Mifflin-St Jeor, 1990)",
    }


def build_actionable_plan(feat_dict, full_key, life_key, clinical, whtr, counterfactuals):
    tips = []
    # Data-driven ML counterfactuals first!
    for c in counterfactuals[:2]:
        if c["delta"] <= -1.5:
            tips.append({
                "category": "ML Counterfactual",
                "title": c["change"],
                "detail": f"In the Lifestyle-Only XGBoost model, this change alone shifts your risk score by {c['delta']} points (to {c['new_class']}).",
            })

    if whtr and whtr["ratio"] >= 0.50:
        tips.append({
            "category": "Central Fat",
            "title": f"Target waist below {whtr['healthy_max_waist_cm']} cm",
            "detail": f"Your Waist-to-Height Ratio is {whtr['ratio']} ({whtr['category']}). NICE/WHO guidelines recommend keeping waist under half your height.",
        })

    if clinical["bmi"] >= 25.0:
        tips.append({
            "category": "Nutrition",
            "title": f"Anchor around ~{clinical['goal_calories']} kcal/day",
            "detail": f"Suggested macro starting point: {clinical['macros']['protein_g']} g protein, {clinical['macros']['carbs_g']} g carbs, {clinical['macros']['fat_g']} g fat.",
        })

    if feat_dict["SMOKE"] == 1:
        tips.append({
            "category": "Clinical",
            "title": "Prioritize smoking cessation support",
            "detail": "Smoking substantially increases cardiovascular risk independently of weight. Ask a clinician about evidence-based cessation plans.",
        })

    if full_key in ("Obesity_Type_I", "Obesity_Type_II", "Obesity_Type_III"):
        tips.append({
            "category": "Preventive Care",
            "title": "Book a baseline metabolic checkup",
            "detail": "Request blood pressure, fasting glucose/HbA1c, and fasting lipid panel. Tracking these alongside weight gives a complete clinical picture.",
        })
    elif full_key == "Insufficient_Weight":
        tips.append({
            "category": "Clinical",
            "title": "Check energy balance & micronutrients",
            "detail": "Pair balanced calorie-dense meals with strength training; consult a clinician if low weight is unintentional or accompanied by fatigue.",
        })

    if len(tips) < 4:
        tips.append({
            "category": "Habits",
            "title": "Protect 7–9 hours of sleep nightly",
            "detail": "Consistent sleep stabilizes appetite hormones (ghrelin/leptin) and improves recovery from exercise.",
        })
    return tips[:5]


# ---------- Routes ----------
@app.route("/")
def index():
    return render_template("index.html", config=APP_CONFIG)


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "version": APP_CONFIG["version"],
        "models_loaded": ["xgb_full.json", "xgb_lifestyle.json"],
        "db_path": DB_PATH.name,
    })


@app.route("/api/model-info")
def model_info():
    return jsonify({
        "config": APP_CONFIG,
        "metrics": metrics_data,
        "classes": [{"key": k, **CLASS_META[k]} for k in CLASS_LABELS],
        "feature_labels": FEATURE_LABELS,
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        payload = request.get_json(silent=True) or {}
        feat_dict, waist_cm, _ = parse_full_features(payload, allow_impute=False)
        bmi_std = str(payload.get("bmi_standard", "who")).lower()
        if bmi_std not in ("who", "asian"):
            bmi_std = "who"
        target_w = payload.get("target_weight_kg")
        if target_w in ("", None):
            target_w = None
        pace = payload.get("pace_kg_week", 0.5)

        # 1. Full 16-feature XGBoost prediction + exact TreeSHAP
        f_idx, f_key, f_conf, f_probs, f_risk, f_shap = run_booster_with_shap(
            full_booster, feat_dict, FULL_FEATURES
        )

        # 2. Lifestyle-Only 14-feature XGBoost prediction (NO height/weight!) + exact TreeSHAP
        l_idx, l_key, l_conf, l_probs, l_risk, l_shap = run_booster_with_shap(
            life_booster, feat_dict, LIFESTYLE_FEATURES
        )

        # 3. Real counterfactual habit sensitivity on the Lifestyle-Only model
        counterfactuals = compute_lifestyle_counterfactuals(feat_dict, l_risk)

        # 4. Real weight sensitivity curve on the Full 16-feature model
        weight_curve = compute_weight_curve(feat_dict)

        # 5. Clinical formulas (Mifflin-St Jeor, WHO/Asian BMI, WHtR)
        clinical = compute_clinical_metabolic(feat_dict, bmi_std=bmi_std, target_weight_kg=target_w, pace_kg_week=pace)
        whtr = whtr_assessment(waist_cm, feat_dict["Height"])

        # 6. Actionable plan grounded in ML counterfactuals & clinical data
        tips = build_actionable_plan(feat_dict, f_key, l_key, clinical, whtr, counterfactuals)

        result = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "inputs": {
                "raw": feat_dict,
                "display": {
                    "gender": "Female" if feat_dict["Gender"] == 0 else "Male",
                    "age": feat_dict["Age"],
                    "height_m": round(feat_dict["Height"], 3),
                    "weight_kg": round(feat_dict["Weight"], 1),
                    "waist_cm": round(waist_cm, 1) if waist_cm is not None else None,
                    "family_history": "yes" if feat_dict["family_history_with_overweight"] == 1 else "no",
                    "favc": "yes" if feat_dict["FAVC"] == 1 else "no",
                    "fcvc": feat_dict["FCVC"],
                    "ncp": feat_dict["NCP"],
                    "caec": {v: k for k, v in ORDINAL_MAPS["CAEC"].items()}[feat_dict["CAEC"]],
                    "smoke": "yes" if feat_dict["SMOKE"] == 1 else "no",
                    "ch2o": feat_dict["CH2O"],
                    "scc": "yes" if feat_dict["SCC"] == 1 else "no",
                    "faf": feat_dict["FAF"],
                    "tue": feat_dict["TUE"],
                    "calc": {v: k for k, v in ORDINAL_MAPS["CALC"].items()}[feat_dict["CALC"]],
                    "mtrans": MTRANS_VALUES[feat_dict["MTRANS_code"]],
                },
            },
            "prediction": {
                "class_index": f_idx,
                "key": f_key,
                "label": CLASS_META[f_key]["display"],
                "short": CLASS_META[f_key]["short"],
                "confidence": round(f_conf, 2),
                "risk_score": f_risk,
                "color": CLASS_META[f_key]["color"],
                "bg": CLASS_META[f_key]["bg"],
                "bmi_range": CLASS_META[f_key]["bmi_range"],
                "summary": CLASS_META[f_key]["summary"],
            },
            "lifestyle_prediction": {
                "class_index": l_idx,
                "key": l_key,
                "label": CLASS_META[l_key]["display"],
                "short": CLASS_META[l_key]["short"],
                "confidence": round(l_conf, 2),
                "risk_score": l_risk,
                "color": CLASS_META[l_key]["color"],
                "bg": CLASS_META[l_key]["bg"],
                "probabilities": l_probs,
                "shap": l_shap[:8],
                "note": "Predicted strictly from your 14 age/sex/family-history/eating/activity inputs — WITHOUT seeing your height or weight.",
            },
            "probabilities": f_probs,
            "shap": f_shap[:8],
            "counterfactuals": counterfactuals,
            "what_if_curve": weight_curve,
            "clinical": clinical,
            "whtr": whtr,
            "tips": tips,
        }

        # Optional: persist to SQLite if save=True
        if payload.get("save"):
            label = str(payload.get("label") or "Personal Check-In").strip()[:80]
            with get_db() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO checkins (
                        created_at, label, gender, age, height_m, weight_kg, waist_cm,
                        bmi, whtr, tdee, predicted_key, predicted_label, confidence,
                        lifestyle_key, lifestyle_label, lifestyle_risk_score, inputs_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        result["timestamp"],
                        label,
                        result["inputs"]["display"]["gender"],
                        feat_dict["Age"],
                        round(feat_dict["Height"], 3),
                        round(feat_dict["Weight"], 1),
                        round(waist_cm, 1) if waist_cm is not None else None,
                        clinical["bmi"],
                        whtr["ratio"] if whtr else None,
                        clinical["tdee"],
                        f_key,
                        CLASS_META[f_key]["display"],
                        round(f_conf, 2),
                        l_key,
                        CLASS_META[l_key]["display"],
                        l_risk,
                        json.dumps(result["inputs"]["display"]),
                    ),
                )
                conn.commit()
                result["saved_id"] = cur.lastrowid

        return jsonify(result)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {e}"}), 500


@app.route("/api/history", methods=["GET"])
def api_get_history():
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM checkins ORDER BY id DESC LIMIT 100"
        ).fetchall()
    items = []
    for r in rows:
        items.append({
            "id": r["id"],
            "created_at": r["created_at"],
            "label": r["label"],
            "gender": r["gender"],
            "age": r["age"],
            "height_m": r["height_m"],
            "weight_kg": r["weight_kg"],
            "waist_cm": r["waist_cm"],
            "bmi": r["bmi"],
            "whtr": r["whtr"],
            "tdee": r["tdee"],
            "predicted_key": r["predicted_key"],
            "predicted_label": r["predicted_label"],
            "color": CLASS_META.get(r["predicted_key"], {}).get("color", "#0f766e"),
            "confidence": r["confidence"],
            "lifestyle_key": r["lifestyle_key"],
            "lifestyle_label": r["lifestyle_label"],
            "lifestyle_risk_score": r["lifestyle_risk_score"],
            "inputs": json.loads(r["inputs_json"]),
        })
    return jsonify({"count": len(items), "items": items})


@app.route("/api/history/<int:item_id>", methods=["DELETE"])
def api_delete_history_item(item_id):
    with get_db() as conn:
        conn.execute("DELETE FROM checkins WHERE id = ?", (item_id,))
        conn.commit()
    return jsonify({"deleted": item_id})


@app.route("/api/history", methods=["DELETE"])
def api_clear_history():
    with get_db() as conn:
        conn.execute("DELETE FROM checkins")
        conn.commit()
    return jsonify({"cleared": True})


@app.route("/api/batch-predict", methods=["POST"])
def api_batch_predict():
    try:
        if "file" in request.files:
            raw = request.files["file"].read().decode("utf-8-sig", errors="replace")
            rows = list(csv.DictReader(io.StringIO(raw)))
        else:
            payload = request.get_json(silent=True) or {}
            rows = payload.get("rows")

        if not rows or not isinstance(rows, list):
            return jsonify({"error": "Provide a CSV file or non-empty list of rows."}), 400
        if len(rows) > 500:
            return jsonify({"error": "Maximum 500 rows per batch."}), 400

        results = []
        counts = {k: 0 for k in CLASS_LABELS}
        for i, row in enumerate(rows, start=1):
            rec_id = str(row.get("id") or row.get("ID") or row.get("name") or f"Row {i}")
            try:
                feat_dict, waist_cm, imputed = parse_full_features(row, allow_impute=True)
                _, f_key, f_conf, _, _, _ = run_booster_with_shap(full_booster, feat_dict, FULL_FEATURES)
                _, l_key, _, _, l_risk, _ = run_booster_with_shap(life_booster, feat_dict, LIFESTYLE_FEATURES)
                counts[f_key] += 1
                bmi = feat_dict["Weight"] / (feat_dict["Height"] ** 2)
                results.append({
                    "row": i,
                    "id": rec_id,
                    "gender": "Female" if feat_dict["Gender"] == 0 else "Male",
                    "age": int(round(feat_dict["Age"])),
                    "height_m": round(feat_dict["Height"], 2),
                    "weight_kg": round(feat_dict["Weight"], 1),
                    "bmi": round(bmi, 1),
                    "prediction": CLASS_META[f_key]["display"],
                    "color": CLASS_META[f_key]["color"],
                    "confidence": round(f_conf, 1),
                    "lifestyle_prediction": CLASS_META[l_key]["short"],
                    "lifestyle_risk_score": l_risk,
                    "imputed_count": len(imputed),
                    "imputed_fields": imputed,
                    "error": None,
                })
            except Exception as err:
                results.append({"row": i, "id": rec_id, "error": str(err)})

        distribution = [
            {
                "key": k,
                "label": CLASS_META[k]["short"],
                "count": counts[k],
                "color": CLASS_META[k]["color"],
            }
            for k in CLASS_LABELS
        ]
        return jsonify({
            "total": len(rows),
            "succeeded": sum(1 for r in results if not r.get("error")),
            "failed": sum(1 for r in results if r.get("error")),
            "distribution": distribution,
            "results": results,
        })
    except Exception as e:
        return jsonify({"error": f"Batch prediction failed: {e}"}), 500


@app.route("/api/sample-csv")
def api_sample_csv():
    # Real 10-row sample pulled directly from the authentic UCI dataset (no fake rows!)
    ds_path = DATA_DIR / "obesity_dataset.csv"
    df = pd.read_csv(ds_path).drop_duplicates().sample(n=12, random_state=42).reset_index(drop=True)
    df.insert(0, "id", [f"UCI-{i+1:03d}" for i in range(len(df))])
    # Omit target column so users can verify prediction blindly against real records
    cols = [c for c in df.columns if c != "NObeyesdad"]
    csv_str = df[cols].to_csv(index=False)
    return Response(
        csv_str,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=uci_sample_cohort.csv"},
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n  {APP_CONFIG['app_name']} v{APP_CONFIG['version']} — {APP_CONFIG['app_tagline']}")
    print(f"  Database: {DB_PATH}")
    print(f"  Running on http://127.0.0.1:{port}\n")
    app.run(host="0.0.0.0", port=port, debug=False)
