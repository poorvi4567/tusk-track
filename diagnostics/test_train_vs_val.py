"""
========================================================
  Diagnostic Test 1: Train vs. Validation Gap
  ElephantSense — Conflict Prediction Model
========================================================
  Objective:
    Compare XGBoost performance on the training set versus
    out-of-fold validation sets to check if the model is
    memorizing training samples (overfitting).
========================================================
"""

import sys
import os
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, f1_score
import xgboost as xgb

warnings.filterwarnings("ignore")

# Find dataset relative to script or parent directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_PATH = os.path.join(PARENT_DIR, "valparai_cleaned.csv")

if not os.path.exists(DATA_PATH):
    DATA_PATH = "valparai_cleaned.csv"

def run_test():
    print("=" * 60)
    print("  DIAGNOSTIC TEST 1: Train vs. Validation Performance Gap")
    print("=" * 60)
    
    if not os.path.exists(DATA_PATH):
        print(f"  ❌ Error: Dataset not found at '{DATA_PATH}'")
        return

    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    
    # Monica consolidation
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

    # Historical estate conflict rate (LOO mean)
    df["estate_conflict_rate"] = np.nan
    for idx, row in df.iterrows():
        others = df[(df["estate"] == row["estate"]) & (df.index != idx)]
        df.at[idx, "estate_conflict_rate"] = others["target"].mean() if len(others) > 0 else 0.0

    HIGH_RISK_HERDS = {
        "Monica Herd", "Ig", "Tusker", "Stepear",
        "Step Ear Pachamalai", "Step Ear Herd Pachamalai"
    }
    df["is_high_risk_herd"] = df["elephant_id"].isin(HIGH_RISK_HERDS).astype(int)

    le_estate = LabelEncoder()
    le_season = LabelEncoder()
    df["estate_enc"] = le_estate.fit_transform(df["estate"])
    df["season_enc"] = le_season.fit_transform(df["season"])

    FEATURES = [
        "estate_enc", "is_night", "month_num", "month_sin", "month_cos",
        "year", "latitude", "longitude", "season_enc",
        "estate_conflict_rate", "is_high_risk_herd"
    ]

    X = df[FEATURES].values
    y = df["target"].values
    scale_pos_weight = (y == 0).sum() / (y == 1).sum()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    train_roc, val_roc = [], []
    train_pr, val_pr   = [], []
    train_f1, val_f1   = [], []
    train_acc, val_acc = [], []

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), 1):
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val     = X[val_idx], y[val_idx]

        model = xgb.XGBClassifier(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            use_label_encoder=False,
            eval_metric="aucpr",
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
        model.fit(X_train, y_train)

        # Training evaluation
        p_tr_prob = model.predict_proba(X_train)[:, 1]
        p_tr_pred = (p_tr_prob >= 0.35).astype(int)
        train_roc.append(roc_auc_score(y_train, p_tr_prob))
        train_pr.append(average_precision_score(y_train, p_tr_prob))
        train_f1.append(f1_score(y_train, p_tr_pred))
        train_acc.append(accuracy_score(y_train, p_tr_pred))

        # Validation evaluation
        p_va_prob = model.predict_proba(X_val)[:, 1]
        p_va_pred = (p_va_prob >= 0.35).astype(int)
        val_roc.append(roc_auc_score(y_val, p_va_prob))
        val_pr.append(average_precision_score(y_val, p_va_prob))
        val_f1.append(f1_score(y_val, p_va_pred))
        val_acc.append(accuracy_score(y_val, p_va_pred))

    print(f"\n  Metric              Training Avg    Validation Avg     Overfitting Gap")
    print(f"  ----------------------------------------------------------------------")
    print(f"  ROC-AUC           : {np.mean(train_roc):.4f}          {np.mean(val_roc):.4f}             {np.mean(train_roc)-np.mean(val_roc):+.4f}")
    print(f"  PR-AUC (Key)      : {np.mean(train_pr):.4f}          {np.mean(val_pr):.4f}             {np.mean(train_pr)-np.mean(val_pr):+.4f}")
    print(f"  F1-Score (Conflict): {np.mean(train_f1):.4f}          {np.mean(val_f1):.4f}             {np.mean(train_f1)-np.mean(val_f1):+.4f}")
    print(f"  Accuracy          : {np.mean(train_acc):.4f}          {np.mean(val_acc):.4f}             {np.mean(train_acc)-np.mean(val_acc):+.4f}")
    print(f"  ----------------------------------------------------------------------")

    gap_pr = np.mean(train_pr) - np.mean(val_pr)
    if gap_pr > 0.05:
        print(f"  ⚠️ FINDING: Moderate-to-high overfitting detected (PR-AUC gap: {gap_pr*100:.2f}%).")
    elif gap_pr > 0.01:
        print(f"  ℹ️ FINDING: Slight gap observed between training and validation scores.")
    else:
        print(f"  ✅ FINDING: Training and validation scores are tightly aligned.")

if __name__ == "__main__":
    run_test()
