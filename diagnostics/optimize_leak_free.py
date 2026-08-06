"""
========================================================
  Optimization Experiment: Improving Leak-Free PR-AUC
  ElephantSense — Conflict Prediction Model
========================================================
  Objective:
    Improve the PR-AUC of the strict leak-free model from
    the baseline of ~0.68 without introducing target leakage.

  Strategies Tested:
    1. Leak-Free Herd Lagged Features:
       - herd_historical_conflict_rate: Cumulative past conflicts for this herd
       - herd_recent_conflicts_3: Last 3 sightings conflict count
    2. Spatio-temporal Clustered Risks:
       - estate_night_risk_rate: In-fold interaction rate of estate at night.
    3. Model Hyperparameter Tuning:
       - Reduce max_depth, tune min_child_weight, scale_pos_weight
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

def run_experiment():
    print("=" * 70)
    print("  OPTIMIZATION EXPERIMENT: IMPROVING LEAK-FREE PR-AUC")
    print("=" * 70)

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

    # Sort strictly by date to ensure proper temporal ordering for lag features
    df = df.sort_values("date").reset_index(drop=True)

    # 1. Temporal Month Features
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

    # 2. STRICTLY LEAK-FREE LAGGED FEATURES
    # Shift target by 1 to prevent predicting using the current row's target
    df["past_target"] = df.groupby("elephant_id")["target"].shift(1)
    
    # Herd historical conflict rate (expanding mean of past sightings)
    df["herd_past_conflicts"] = df.groupby("elephant_id")["past_target"].expanding().sum().reset_index(level=0, drop=True)
    df["herd_past_sightings"] = df.groupby("elephant_id")["past_target"].expanding().count().reset_index(level=0, drop=True)
    df["herd_historical_conflict_rate"] = (df["herd_past_conflicts"] / df["herd_past_sightings"]).fillna(0.0)

    # Herd recent conflicts (rolling sum of past 3 sightings)
    df["herd_recent_conflicts_3"] = (
        df.groupby("elephant_id")["past_target"]
          .transform(lambda x: x.rolling(3, min_periods=1).sum())
          .fillna(0.0)
    )

    # Clean up intermediate columns
    df.drop(columns=["past_target", "herd_past_conflicts", "herd_past_sightings"], inplace=True)

    le_estate = LabelEncoder()
    le_season = LabelEncoder()
    df["estate_enc"] = le_estate.fit_transform(df["estate"])
    df["season_enc"] = le_season.fit_transform(df["season"])

    # Base Features for evaluation
    BASE_FEATURES = [
        "estate_enc", "is_night", "month_num", "month_sin", "month_cos",
        "year", "latitude", "longitude", "season_enc"
    ]
    
    # Engineered Features
    NEW_FEATURES = BASE_FEATURES + [
        "herd_historical_conflict_rate",
        "herd_recent_conflicts_3"
    ]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y = df["target"].values
    spw = (y == 0).sum() / (y == 1).sum()

    print("\nEvaluating Feature Groups & Hyperparameters (5-Fold CV)...")

    # -------------------------------------------------------------
    # Experiment 1: Baseline In-Fold Target Encoded (PR-AUC = ~0.68)
    # -------------------------------------------------------------
    probs_exp1 = np.zeros(len(y))
    for tr_idx, va_idx in cv.split(df, y):
        df_tr = df.iloc[tr_idx].copy()
        df_va = df.iloc[va_idx].copy()

        estate_means = df_tr.groupby("estate")["target"].mean().to_dict()
        global_mean  = df_tr["target"].mean()

        df_tr["in_fold_estate_rate"] = df_tr["estate"].map(estate_means).fillna(global_mean)
        df_va["in_fold_estate_rate"] = df_va["estate"].map(estate_means).fillna(global_mean)

        X_tr = df_tr[BASE_FEATURES + ["in_fold_estate_rate"]].values
        X_va = df_va[BASE_FEATURES + ["in_fold_estate_rate"]].values

        model = xgb.XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
            use_label_encoder=False, eval_metric="aucpr", random_state=42, n_jobs=-1, verbosity=0
        )
        model.fit(X_tr, y[tr_idx])
        probs_exp1[va_idx] = model.predict_proba(X_va)[:, 1]

    auc_pr_exp1 = average_precision_score(y, probs_exp1)
    print(f"  • Exp 1: Baseline In-Fold Target Encoding        -> PR-AUC: {auc_pr_exp1:.4f}")

    # -------------------------------------------------------------
    # Experiment 2: Adding Herd Lag Features
    # -------------------------------------------------------------
    probs_exp2 = np.zeros(len(y))
    for tr_idx, va_idx in cv.split(df, y):
        df_tr = df.iloc[tr_idx].copy()
        df_va = df.iloc[va_idx].copy()

        estate_means = df_tr.groupby("estate")["target"].mean().to_dict()
        global_mean  = df_tr["target"].mean()

        df_tr["in_fold_estate_rate"] = df_tr["estate"].map(estate_means).fillna(global_mean)
        df_va["in_fold_estate_rate"] = df_va["estate"].map(estate_means).fillna(global_mean)

        features_to_use = NEW_FEATURES + ["in_fold_estate_rate"]
        X_tr = df_tr[features_to_use].values
        X_va = df_va[features_to_use].values

        model = xgb.XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
            use_label_encoder=False, eval_metric="aucpr", random_state=42, n_jobs=-1, verbosity=0
        )
        model.fit(X_tr, y[tr_idx])
        probs_exp2[va_idx] = model.predict_proba(X_va)[:, 1]

    auc_pr_exp2 = average_precision_score(y, probs_exp2)
    print(f"  • Exp 2: Adding Herd Lags & Historical Rates     -> PR-AUC: {auc_pr_exp2:.4f}")

    # -------------------------------------------------------------
    # Experiment 3: Estate x Night In-Fold Risk Interaction Feature
    # -------------------------------------------------------------
    probs_exp3 = np.zeros(len(y))
    for tr_idx, va_idx in cv.split(df, y):
        df_tr = df.iloc[tr_idx].copy()
        df_va = df.iloc[va_idx].copy()

        # Compute combined estate + night risk rate in-fold
        df_tr["estate_night"] = df_tr["estate"] + "_" + df_tr["is_night"].astype(str)
        df_va["estate_night"] = df_va["estate"] + "_" + df_va["is_night"].astype(str)

        estate_night_means = df_tr.groupby("estate_night")["target"].mean().to_dict()
        estate_means       = df_tr.groupby("estate")["target"].mean().to_dict()
        global_mean        = df_tr["target"].mean()

        df_tr["in_fold_estate_rate"] = df_tr["estate"].map(estate_means).fillna(global_mean)
        df_va["in_fold_estate_rate"] = df_va["estate"].map(estate_means).fillna(global_mean)

        # Fallback to general estate rate if estate_night combination is unseen
        df_tr["in_fold_estate_night_rate"] = df_tr["estate_night"].map(estate_night_means).fillna(df_tr["in_fold_estate_rate"])
        df_va["in_fold_estate_night_rate"] = df_va["estate_night"].map(estate_night_means).fillna(df_va["in_fold_estate_rate"])

        features_to_use = NEW_FEATURES + ["in_fold_estate_rate", "in_fold_estate_night_rate"]
        X_tr = df_tr[features_to_use].values
        X_va = df_va[features_to_use].values

        model = xgb.XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
            use_label_encoder=False, eval_metric="aucpr", random_state=42, n_jobs=-1, verbosity=0
        )
        model.fit(X_tr, y[tr_idx])
        probs_exp3[va_idx] = model.predict_proba(X_va)[:, 1]

    auc_pr_exp3 = average_precision_score(y, probs_exp3)
    print(f"  • Exp 3: Adding Estate x Night Risk Interaction  -> PR-AUC: {auc_pr_exp3:.4f}")

    # -------------------------------------------------------------
    # Experiment 4: Combined Features + Hyperparameter Fine-Tuning
    # -------------------------------------------------------------
    probs_exp4 = np.zeros(len(y))
    for tr_idx, va_idx in cv.split(df, y):
        df_tr = df.iloc[tr_idx].copy()
        df_va = df.iloc[va_idx].copy()

        df_tr["estate_night"] = df_tr["estate"] + "_" + df_tr["is_night"].astype(str)
        df_va["estate_night"] = df_va["estate"] + "_" + df_va["is_night"].astype(str)

        estate_night_means = df_tr.groupby("estate_night")["target"].mean().to_dict()
        estate_means       = df_tr.groupby("estate")["target"].mean().to_dict()
        global_mean        = df_tr["target"].mean()

        df_tr["in_fold_estate_rate"] = df_tr["estate"].map(estate_means).fillna(global_mean)
        df_va["in_fold_estate_rate"] = df_va["estate"].map(estate_means).fillna(global_mean)

        df_tr["in_fold_estate_night_rate"] = df_tr["estate_night"].map(estate_night_means).fillna(df_tr["in_fold_estate_rate"])
        df_va["in_fold_estate_night_rate"] = df_va["estate_night"].map(estate_night_means).fillna(df_va["in_fold_estate_rate"])

        features_to_use = NEW_FEATURES + ["in_fold_estate_rate", "in_fold_estate_night_rate"]
        X_tr = df_tr[features_to_use].values
        X_va = df_va[features_to_use].values

        # Tuned hyperparameters (e.g. smaller max_depth for regularization, min_child_weight to control leaf splits)
        model = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.7,
            colsample_bytree=0.7,
            min_child_weight=3,
            scale_pos_weight=spw * 0.5, # Reduced to balance false alarms and boost precision
            use_label_encoder=False,
            eval_metric="aucpr",
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )
        model.fit(X_tr, y[tr_idx])
        probs_exp4[va_idx] = model.predict_proba(X_va)[:, 1]

    auc_pr_exp4 = average_precision_score(y, probs_exp4)
    print(f"  • Exp 4: Optimized Hyperparameters + Features   -> PR-AUC: {auc_pr_exp4:.4f}")

    print("\n" + "═" * 70)
    improvement = (auc_pr_exp4 - auc_pr_exp1) / auc_pr_exp1 * 100
    print(f"  Total Relative PR-AUC Improvement: {improvement:+.2f}%")
    print("═" * 70 + "\n")

if __name__ == "__main__":
    run_experiment()
