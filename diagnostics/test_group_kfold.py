"""
========================================================
  Diagnostic Test 2: Unseen Herd Generalization (GroupKFold)
  ElephantSense — Conflict Prediction Model
========================================================
  Objective:
    Evaluate how well the model predicts conflict risk when
    tested on completely UNSEEN elephant herds by using GroupKFold
    grouped by 'elephant_id'.
========================================================
"""

import sys
import os
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, f1_score
import xgboost as xgb

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_PATH = os.path.join(PARENT_DIR, "valparai_cleaned.csv")

if not os.path.exists(DATA_PATH):
    DATA_PATH = "valparai_cleaned.csv"

def run_test():
    print("=" * 60)
    print("  DIAGNOSTIC TEST 2: Generalization to Unseen Herds (GroupKFold)")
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
    groups = df["elephant_id"].values

    # Standard StratifiedKFold (Baseline)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    skf_probs = np.zeros(len(y))
    for tr_idx, va_idx in skf.split(X, y):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va       = X[va_idx]
        spw = (y_tr == 0).sum() / (y_tr == 1).sum()
        model = xgb.XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
            use_label_encoder=False, eval_metric="aucpr", random_state=42, n_jobs=-1, verbosity=0
        )
        model.fit(X_tr, y_tr)
        skf_probs[va_idx] = model.predict_proba(X_va)[:, 1]

    skf_roc = roc_auc_score(y, skf_probs)
    skf_pr  = average_precision_score(y, skf_probs)
    skf_f1  = f1_score(y, (skf_probs >= 0.35).astype(int))

    # GroupKFold by elephant_id
    gkf = GroupKFold(n_splits=5)
    gkf_probs = np.zeros(len(y))
    valid_mask = np.zeros(len(y), dtype=bool)

    for tr_idx, va_idx in gkf.split(X, y, groups):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]

        # Avoid fold failure if validation fold has 0 positive targets
        if len(np.unique(y_tr)) < 2 or len(np.unique(y_va)) < 2:
            continue

        spw = (y_tr == 0).sum() / (y_tr == 1).sum()
        model = xgb.XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
            use_label_encoder=False, eval_metric="aucpr", random_state=42, n_jobs=-1, verbosity=0
        )
        model.fit(X_tr, y_tr)
        gkf_probs[va_idx] = model.predict_proba(X_va)[:, 1]
        valid_mask[va_idx] = True

    y_eval = y[valid_mask]
    gkf_eval_probs = gkf_probs[valid_mask]

    gkf_roc = roc_auc_score(y_eval, gkf_eval_probs)
    gkf_pr  = average_precision_score(y_eval, gkf_eval_probs)
    gkf_f1  = f1_score(y_eval, (gkf_eval_probs >= 0.35).astype(int))

    print(f"\n  Metric              Standard Stratified K-Fold    GroupKFold (Unseen Herds)    Difference")
    print(f"  -----------------------------------------------------------------------------------------")
    print(f"  ROC-AUC           : {skf_roc:.4f}                        {gkf_roc:.4f}                   {gkf_roc-skf_roc:+.4f}")
    print(f"  PR-AUC (Key)      : {skf_pr:.4f}                        {gkf_pr:.4f}                   {gkf_pr-skf_pr:+.4f}")
    print(f"  F1-Score (Conflict): {skf_f1:.4f}                        {gkf_f1:.4f}                   {gkf_f1-skf_f1:+.4f}")
    print(f"  -----------------------------------------------------------------------------------------")

    diff_pr = skf_pr - gkf_pr
    if diff_pr > 0.05:
        print(f"  ⚠️ FINDING: Performance drops by {diff_pr*100:.2f}% PR-AUC when evaluating on unseen herds.")
        print(f"              This indicates the model relies significantly on memorizing specific herd identities.")
    else:
        print(f"  ✅ FINDING: Model generalizes well to unseen elephant herds (PR-AUC drop < 5%).")

if __name__ == "__main__":
    run_test()
