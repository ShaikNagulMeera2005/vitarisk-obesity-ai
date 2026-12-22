"""
Real-world ML training & evaluation pipeline for VitaRisk Obesity Risk Studio.

Dataset: UCI Machine Learning Repository ID #544
"Estimation of Obesity Levels Based On Eating Habits and Physical Condition"
(Palechor & de la Hoz Manotas, 2019; 2,111 rows, 16 features, 7 obesity levels).

Produces:
  - models/xgb_full.json         (16-feature XGBoost booster, native JSON)
  - models/xgb_lifestyle.json    (14-feature Lifestyle-Only XGBoost booster, NO Height/Weight)
  - models/feature_schema.json   (exact feature order, categorical mappings, medians, ranges)
  - models/metrics.json          (genuine stratified test metrics, 5-fold CV, confusion matrices)
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "obesity_dataset.csv"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

CLASS_LABELS = [
    "Insufficient_Weight",
    "Normal_Weight",
    "Overweight_Level_I",
    "Overweight_Level_II",
    "Obesity_Type_I",
    "Obesity_Type_II",
    "Obesity_Type_III",
]

# Ordered clinically meaningful encoding for ordinal categories & binary flags
BINARY_MAPS = {
    "Gender": {"Female": 0, "Male": 1},
    "family_history_with_overweight": {"no": 0, "yes": 1},
    "FAVC": {"no": 0, "yes": 1},
    "SMOKE": {"no": 0, "yes": 1},
    "SCC": {"no": 0, "yes": 1},
}

ORDINAL_MAPS = {
    "CAEC": {"no": 0, "Sometimes": 1, "Frequently": 2, "Always": 3},
    "CALC": {"no": 0, "Sometimes": 1, "Frequently": 2, "Always": 3},
}

MTRANS_VALUES = [
    "Automobile",
    "Bike",
    "Motorbike",
    "Public_Transportation",
    "Walking",
]

NUMERIC_COLS = ["Age", "Height", "Weight", "FCVC", "NCP", "CH2O", "FAF", "TUE"]

FULL_FEATURES = [
    "Gender",
    "Age",
    "Height",
    "Weight",
    "family_history_with_overweight",
    "FAVC",
    "FCVC",
    "NCP",
    "CAEC",
    "SMOKE",
    "CH2O",
    "SCC",
    "FAF",
    "TUE",
    "CALC",
    "MTRANS_code",
]

LIFESTYLE_FEATURES = [f for f in FULL_FEATURES if f not in ("Height", "Weight")]


def encode_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col, mp in BINARY_MAPS.items():
        out[col] = df[col].astype(str).str.strip().map(mp)
    for col in NUMERIC_COLS:
        out[col] = pd.to_numeric(df[col], errors="coerce")
    for col, mp in ORDINAL_MAPS.items():
        out[col] = df[col].astype(str).str.strip().map(mp)
    mtrans_map = {v: i for i, v in enumerate(MTRANS_VALUES)}
    out["MTRANS_code"] = df["MTRANS"].astype(str).str.strip().map(mtrans_map)
    return out[FULL_FEATURES]


def evaluate_model(name, clf, X_train, y_train, X_test, y_test, cv, model_type, features_desc):
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1_macro = f1_score(y_test, preds, average="macro")
    f1_weighted = f1_score(y_test, preds, average="weighted")
    prec = precision_score(y_test, preds, average="macro", zero_division=0)
    rec = recall_score(y_test, preds, average="macro", zero_division=0)
    cv_scores = cross_val_score(clf, pd.concat([X_train, X_test]), np.concatenate([y_train, y_test]), cv=cv, scoring="accuracy", n_jobs=-1)
    return {
        "model": name,
        "type": model_type,
        "features": features_desc,
        "test_accuracy": round(float(acc) * 100, 2),
        "cv_accuracy_mean": round(float(cv_scores.mean()) * 100, 2),
        "cv_accuracy_std": round(float(cv_scores.std()) * 100, 2),
        "macro_f1": round(float(f1_macro) * 100, 2),
        "weighted_f1": round(float(f1_weighted) * 100, 2),
        "macro_precision": round(float(prec) * 100, 2),
        "macro_recall": round(float(rec) * 100, 2),
    }, preds


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    raw_df = pd.read_csv(DATA_PATH)
    n_raw = len(raw_df)
    n_dups = int(raw_df.duplicated().sum())
    df = raw_df.drop_duplicates().reset_index(drop=True)
    n_clean = len(df)

    # Encode features & labels
    X_all = encode_dataframe(df)
    assert X_all.isna().sum().sum() == 0, f"Unexpected NaNs after encoding:\n{X_all.isna().sum()}"
    label_to_idx = {c: i for i, c in enumerate(CLASS_LABELS)}
    y_all = df["NObeyesdad"].map(label_to_idx).values

    # Stratified 80/20 hold-out split AFTER deduplication (prevents leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.20, random_state=42, stratify=y_all
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print(f"Dataset: raw={n_raw}, duplicates_removed={n_dups}, clean={n_clean}")
    print(f"Split: train={len(X_train)}, test={len(X_test)}")

    # 1. Benchmark real classifiers on identical split + 5-fold CV
    candidates = [
        (
            "XGBoost (16 Features)",
            xgb.XGBClassifier(
                n_estimators=220,
                max_depth=6,
                learning_rate=0.08,
                subsample=0.9,
                colsample_bytree=0.9,
                min_child_weight=1,
                reg_alpha=0.05,
                reg_lambda=1.0,
                objective="multi:softprob",
                num_class=len(CLASS_LABELS),
                eval_metric="mlogloss",
                random_state=42,
                n_jobs=-1,
            ),
            "Boosting",
            "All 16 features",
        ),
        (
            "Extra Trees",
            ExtraTreesClassifier(n_estimators=250, random_state=42, n_jobs=-1),
            "Bagging",
            "All 16 features",
        ),
        (
            "Random Forest",
            RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1),
            "Bagging",
            "All 16 features",
        ),
        (
            "Decision Tree",
            DecisionTreeClassifier(max_depth=14, min_samples_leaf=2, random_state=42),
            "Tree",
            "All 16 features",
        ),
        (
            "Logistic Regression",
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, C=2.0, random_state=42))]),
            "Linear",
            "All 16 features (scaled)",
        ),
        (
            "K-Nearest Neighbors",
            Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5, weights="distance"))]),
            "Instance",
            "All 16 features (scaled)",
        ),
    ]

    benchmarks = []
    full_xgb = None
    full_preds = None

    for name, clf, mtype, fdesc in candidates:
        res, preds = evaluate_model(name, clf, X_train, y_train, X_test, y_test, cv, mtype, fdesc)
        benchmarks.append(res)
        print(f"  {name:28s}  Test={res['test_accuracy']:5.2f}%  CV={res['cv_accuracy_mean']:5.2f}%±{res['cv_accuracy_std']:.2f}%  MacroF1={res['macro_f1']:5.2f}%")
        if name == "XGBoost (16 Features)":
            full_xgb = clf
            full_preds = preds

    # 2. Train Lifestyle-Only XGBoost (NO Height, NO Weight) — genuine risk screening!
    life_xgb = xgb.XGBClassifier(
        n_estimators=220,
        max_depth=5,
        learning_rate=0.07,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=2,
        reg_alpha=0.1,
        reg_lambda=1.5,
        objective="multi:softprob",
        num_class=len(CLASS_LABELS),
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )
    life_res, life_preds = evaluate_model(
        "XGBoost (Lifestyle-Only)",
        life_xgb,
        X_train[LIFESTYLE_FEATURES],
        y_train,
        X_test[LIFESTYLE_FEATURES],
        y_test,
        cv,
        "Boosting",
        "14 lifestyle features (no height/weight)",
    )
    benchmarks.append(life_res)
    print(f"  {'XGBoost (Lifestyle-Only)':28s}  Test={life_res['test_accuracy']:5.2f}%  CV={life_res['cv_accuracy_mean']:5.2f}%±{life_res['cv_accuracy_std']:.2f}%  MacroF1={life_res['macro_f1']:5.2f}%")

    # Save native XGBoost boosters (zero pickle dependency)
    full_booster = full_xgb.get_booster()
    full_booster.save_model(str(MODELS_DIR / "xgb_full.json"))
    life_booster = life_xgb.get_booster()
    life_booster.save_model(str(MODELS_DIR / "xgb_lifestyle.json"))

    # Detailed classification report & confusion matrix for full model
    report_dict = classification_report(
        y_test, full_preds, target_names=CLASS_LABELS, output_dict=True, zero_division=0
    )
    per_class = [
        {
            "key": c,
            "precision": round(report_dict[c]["precision"] * 100, 1),
            "recall": round(report_dict[c]["recall"] * 100, 1),
            "f1": round(report_dict[c]["f1-score"] * 100, 1),
            "support": int(report_dict[c]["support"]),
        }
        for c in CLASS_LABELS
    ]
    cm = confusion_matrix(y_test, full_preds).tolist()
    cm_life = confusion_matrix(y_test, life_preds).tolist()

    # Real dataset feature statistics (medians/mins/maxs for validation & honest imputation disclosure)
    medians = {col: round(float(X_all[col].median()), 2) for col in FULL_FEATURES}
    ranges = {
        col: {"min": round(float(X_all[col].min()), 2), "max": round(float(X_all[col].max()), 2)}
        for col in NUMERIC_COLS
    }
    class_counts = {c: int((df["NObeyesdad"] == c).sum()) for c in CLASS_LABELS}

    schema = {
        "class_labels": CLASS_LABELS,
        "full_features": FULL_FEATURES,
        "lifestyle_features": LIFESTYLE_FEATURES,
        "binary_maps": BINARY_MAPS,
        "ordinal_maps": ORDINAL_MAPS,
        "mtrans_values": MTRANS_VALUES,
        "medians": medians,
        "numeric_ranges": ranges,
    }
    (MODELS_DIR / "feature_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    # Sort benchmarks by test accuracy descending
    benchmarks.sort(key=lambda b: b["test_accuracy"], reverse=True)

    # Feature importance helper
    def extract_imp(booster, feat_list):
        gain = booster.get_score(importance_type="gain")
        splits = booster.get_score(importance_type="weight")
        tg = sum(gain.values()) or 1.0
        ts = sum(splits.values()) or 1.0
        out = []
        for f in feat_list:
            g = float(gain.get(f, 0.0))
            w = float(splits.get(f, 0.0))
            out.append({
                "feature": f,
                "gain": round(g, 3),
                "gain_pct": round((g / tg) * 100, 1),
                "splits": int(w),
                "splits_pct": round((w / ts) * 100, 1),
            })
        out.sort(key=lambda x: x["gain"], reverse=True)
        return out

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "UCI Estimation of Obesity Levels (ID #544)",
            "source": "Palechor & de la Hoz Manotas (2019), Data in Brief",
            "rows_raw": n_raw,
            "duplicates_removed": n_dups,
            "rows_clean": n_clean,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "num_features": len(FULL_FEATURES),
            "class_counts": class_counts,
            "note": "Exact duplicates removed before stratified 80/20 split and 5-fold cross-validation to prevent data leakage. All metrics below are freshly computed on held-out data.",
        },
        "full_model": {
            **next(b for b in benchmarks if b["model"] == "XGBoost (16 Features)"),
            "num_trees": int(full_booster.num_boosted_rounds()),
            "confusion_matrix": cm,
            "per_class": per_class,
            "feature_importances": extract_imp(full_booster, FULL_FEATURES),
        },
        "lifestyle_model": {
            **life_res,
            "num_trees": int(life_booster.num_boosted_rounds()),
            "confusion_matrix": cm_life,
            "feature_importances": extract_imp(life_booster, LIFESTYLE_FEATURES),
        },
        "benchmarks": benchmarks,
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\nSaved native models, schema, and genuine evaluation metrics to models/.")


if __name__ == "__main__":
    main()
