"""
========================================================
  Diagnostic Test 4: Leak-Free Pipeline & Feature Ablation
  ElephantSense — Conflict Prediction Model
========================================================
  Objective:
    Evaluate XGBoost when:
    1) Target encoding (estate_conflict_rate) is computed STRICTLY
       within training folds (no pre-CV global leakage).
    2) Target-derived features (is_high_risk_herd) are removed.
    3) Comparing baseline vs strict leak-free models.
========================================================
"""

import sys
import os
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
import xgboost as xgb

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_PATH = os.path.join(PARENT_DIR, "valparai_cleaned.csv")

if not os.path.exists(DATA_PATH):
    DATA_PATH = "valparai_cleaned.csv"

def run_test():
    print("=" * 60)
    print("  DIAGNOSTIC TEST 4: Leak-Free Pipeline & Feature Ablation")
    print("=" * 60)

    if not os.path.exists(DATA_PATH):
        print(f"  ❌ Error: Dataset not found at '{DATA_PATH}'")
        return

    df = pd.read_csv(DATA_PATH, parse_dates=["date"])

    MONICA_MAP = {
        "Monica Herd 5": "Monica Herd",
        "Monica Herd 6": "Monica Herd",
        "Monica Herd 7": "Monica Herd",
        "Monica Haerd 8": "Monica Herd 8",
    }
    df["elephant_id"] = df["elephant_id"].replace(MONICA_MAP)
    df = df[df["status"] != "Unknown"].reset_index(drop=True)
    df["target"] = (df["status"] == "Conflict").astype(int)

    MONTH_NUM = {
        "January":1,"February":2,"March":3,"April":4,"May":5,"June":6,
        "July":7,"August":8,"September":9,"October":10,"November":11,"December":12
    }
    df["month_num"] = df["month"].map(MONTH_NUM)
    df["month_sin"] = np.sin(2 * np.pi * df["month_num"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month_num"] / 12)
    df["is_night"]  = (df["day_night"] == "Night").astype(int)

    def get_season(m):
        if m in [3, 4, 5]:   return "DryHot"
        if m in [6, 7, 8]:   return "Monsoon"
        if m in [9, 10, 11]: return "PostMonsoon"
        return "Winter"
    df["season"] = df["month_num"].apply(get_season)

    le_estate = LabelEncoder()
    le_season = LabelEncoder()
    df["estate_enc"] = le_estate.fit_transform(df["estate"])
    df["season_enc"] = le_season.fit_transform(df["season"])

    # 1. Baseline Features (with pre-computed LOO leakage + high_risk_herd flag)
    df["pre_cv_estate_rate"] = np.nan
    for idx, row in df.iterrows():
        others = df[(df["estate"] == row["estate"]) & (df.index != idx)]
        df.at[idx, "pre_cv_estate_rate"] = others["target"].mean() if len(others) > 0 else 0.0

    HIGH_RISK_HERDS = {
        "Monica Herd", "Ig", "Tusker", "Stepear",
        "Step Ear Pachamalai", "Step Ear Herd Pachamalai"
    }
    df["is_high_risk_herd"] = df["elephant_id"].isin(HIGH_RISK_HERDS).astype(int)

    BASELINE_FEATURES = [
        "estate_enc", "is_night", "month_num", "month_sin", "month_cos",
        "year", "latitude", "longitude", "season_enc",
        "pre_cv_estate_rate", "is_high_risk_herd"
    ]

    # 2. Pure Raw Features (No estate rate, no high risk herd flag)
    PURE_FEATURES = [
        "estate_enc", "is_night", "month_num", "month_sin", "month_cos",
        "year", "latitude", "longitude", "season_enc"
    ]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # --- Run Baseline Evaluation ---
    X_base = df[BASELINE_FEATURES].values
    y = df["target"].values
    spw = (y == 0).sum() / (y == 1).sum()

    base_probs = np.zeros(len(y))
    for tr_idx, va_idx in cv.split(X_base, y):
        X_tr, y_tr = X_base[tr_idx], y[tr_idx]
        X_va       = X_base[va_idx]
        model = xgb.XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
            use_label_encoder=False, eval_metric="aucpr", random_state=42, n_jobs=-1, verbosity=0
        )
        model.fit(X_tr, y_tr)
        base_probs[va_idx] = model.predict_proba(X_va)[:, 1]

    base_roc = roc_auc_score(y, base_probs)
    base_pr  = average_precision_score(y, base_probs)
    base_f1  = f1_score(y, (base_probs >= 0.35).astype(int))

    # --- Run Pure Features (No Leakage) ---
    X_pure = df[PURE_FEATURES].values
    pure_probs = np.zeros(len(y))
    for tr_idx, va_idx in cv.split(X_pure, y):
        X_tr, y_tr = X_pure[tr_idx], y[tr_idx]
        X_va       = X_pure[va_idx]
        model = xgb.XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
            use_label_encoder=False, eval_metric="aucpr", random_state=42, n_jobs=-1, verbosity=0
        )
        model.fit(X_tr, y_tr)
        pure_probs[va_idx] = model.predict_proba(X_va)[:, 1]

    pure_roc = roc_auc_score(y, pure_probs)
    pure_pr  = average_precision_score(y, pure_probs)
    pure_f1  = f1_score(y, (pure_probs >= 0.35).astype(int))

    # --- Run In-Fold Target Encoded Features ---
    infold_probs = np.zeros(len(y))
    for tr_idx, va_idx in cv.split(df, y):
        df_tr = df.iloc[tr_idx].copy()
        df_va = df.iloc[va_idx].copy()

        # Compute estate rates STRICTLY inside training fold
        estate_means = df_tr.groupby("estate")["target"].mean().to_dict()
        global_mean  = df_tr["target"].mean()

        df_tr["in_fold_estate_rate"] = df_tr["estate"].map(estate_means).fillna(global_mean)
        df_va["in_fold_estate_rate"] = df_va["estate"].map(estate_means).fillna(global_mean)

        INFOLD_FEATURES = PURE_FEATURES + ["in_fold_estate_rate"]

        X_tr = df_tr[INFOLD_FEATURES].values
        y_tr = df_tr["target"].values
        X_va = df_va[INFOLD_FEATURES].values

        model = xgb.XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
            use_label_encoder=False, eval_metric="aucpr", random_state=42, n_jobs=-1, verbosity=0
        )
        model.fit(X_tr, y_tr)
        infold_probs[va_idx] = model.predict_proba(X_va)[:, 1]

    infold_roc = roc_auc_score(y, infold_probs)
    infold_pr  = average_precision_score(y, infold_probs)
    infold_f1  = f1_score(y, (infold_probs >= 0.35).astype(int))

    print(f"\n  Pipeline Variant                           ROC-AUC    PR-AUC (Key)   F1-Score")
    print(f"  -----------------------------------------------------------------------------")
    print(f"  1. Original Baseline (With Pre-CV Leakage) : {base_roc:.4f}     {base_pr:.4f}         {base_f1:.4f}")
    print(f"  2. Pure Features (No Rate / No Herd Flag)  : {pure_roc:.4f}     {pure_pr:.4f}         {pure_f1:.4f}")
    print(f"  3. Strict In-Fold Target Encoding          : {infold_roc:.4f}     {infold_pr:.4f}         {infold_f1:.4f}")
    print(f"  -----------------------------------------------------------------------------")

    drop = base_pr - pure_pr
    print(f"\n  Impact Analysis:")
    print(f"  • Removing pre-CV leakage and herd flags shifts PR-AUC by {drop*100:.2f}%.")
    print(f"  • Strict In-Fold Target Encoding yields PR-AUC of {infold_pr:.4f}.")

if __name__ == "__main__":
    run_test()
