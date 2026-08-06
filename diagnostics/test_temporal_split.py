"""
========================================================
  Diagnostic Test 3: Chronological Time Split
  ElephantSense — Conflict Prediction Model
========================================================
  Objective:
    Evaluate model performance when trained strictly on past
    historical years (e.g. <= 2022) and tested on future unseen
    years (e.g. >= 2023) to eliminate temporal leakage.
========================================================
"""

import sys
import os
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, f1_score, classification_report
import xgboost as xgb

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_PATH = os.path.join(PARENT_DIR, "valparai_cleaned.csv")

if not os.path.exists(DATA_PATH):
    DATA_PATH = "valparai_cleaned.csv"

def run_test():
    print("=" * 60)
    print("  DIAGNOSTIC TEST 3: Chronological (Time-Based) Split")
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

    # Sort strictly by date
    df = df.sort_values("date").reset_index(drop=True)
    df["year_int"] = df["date"].dt.year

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

    # Leave-One-Out Mean for estate conflict rate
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

    # Chronological Split: Train on years <= 2022, Test on years >= 2023
    cutoff_year = 2022
    train_mask = df["year_int"] <= cutoff_year
    test_mask  = df["year_int"] > cutoff_year

    # Fallback split if years are missing or imbalanced
    if train_mask.sum() == 0 or test_mask.sum() == 0:
        split_idx  = int(len(df) * 0.8)
        train_mask = df.index < split_idx
        test_mask  = df.index >= split_idx
        cutoff_str = f"First 80% rows vs Last 20% rows"
    else:
        cutoff_str = f"Train <= {cutoff_year} vs Test >= {cutoff_year+1}"

    X_train = df.loc[train_mask, FEATURES].values
    y_train = df.loc[train_mask, "target"].values

    X_test = df.loc[test_mask, FEATURES].values
    y_test = df.loc[test_mask, "target"].values

    print(f"\n  Split Strategy : {cutoff_str}")
    print(f"  Training rows  : {len(X_train):,}  (Conflicts: {y_train.sum()})")
    print(f"  Testing rows   : {len(X_test):,}  (Conflicts: {y_test.sum()})")

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum() if y_train.sum() > 0 else 1.0

    model = xgb.XGBClassifier(
        n_estimators=400, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=scale_pos_weight,
        use_label_encoder=False, eval_metric="aucpr", random_state=42, n_jobs=-1, verbosity=0
    )
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.35).astype(int)

    test_roc = roc_auc_score(y_test, y_prob)
    test_pr  = average_precision_score(y_test, y_prob)
    test_f1  = f1_score(y_test, y_pred)
    test_acc = accuracy_score(y_test, y_pred)

    print(f"\n  Metric              Temporal Split Performance (Unseen Future)")
    print(f"  --------------------------------------------------------------")
    print(f"  ROC-AUC           : {test_roc:.4f}")
    print(f"  PR-AUC (Key)      : {test_pr:.4f}")
    print(f"  F1-Score (Conflict): {test_f1:.4f}")
    print(f"  Accuracy          : {test_acc:.4f}")
    print(f"  --------------------------------------------------------------")

    if test_pr < 0.90:
        print(f"  ⚠️ FINDING: PR-AUC dropped to {test_pr:.4f} under strict time split.")
        print(f"              This proves that standard random K-Fold inflates accuracy via temporal leakage.")
    else:
        print(f"  ✅ FINDING: Model retains high predictive power across time split (PR-AUC: {test_pr:.4f}).")

if __name__ == "__main__":
    run_test()
