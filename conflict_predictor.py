"""
========================================================
  ElephantSense — Conflict Probability Prediction
  Model: XGBoost Binary Classifier

  Why XGBoost?
    • 10,243 rows — right size for tree ensembles,
      too small for deep learning (LSTMs need 100k+)
    • 4.71% conflict rate → severe class imbalance;
      XGBoost's scale_pos_weight handles this natively
    • Mixed features (categorical estate/month +
      numeric lat/lon/year) — trees handle both without
      manual scaling unlike SVM or Logistic Regression
    • Captures non-linear interactions e.g.
      "Thaimudi + Night + November" is far riskier
      than any single factor alone — logistic regression
      would miss this without manual feature crosses
    • SHAP-compatible: explainable predictions per row

  Features used:
    estate, day_night, month, year,
    latitude, longitude,
    + engineered: season, is_night,
      estate_conflict_rate (historical, leak-safe),
      month_sin/cos (cyclic)

  Output:
    • model_results.txt       — full evaluation report
    • chart_feature_importance.png
    • chart_confusion_matrix.png
    • chart_roc_curve.png
    • chart_conflict_probability_by_estate.png
    • predict_conflict(...)   — callable inference function
========================================================
"""

import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, average_precision_score,
    precision_recall_curve, ConfusionMatrixDisplay
)
from sklearn.calibration import CalibratedClassifierCV
import xgboost as xgb

warnings.filterwarnings("ignore")

# ── Style ────────────────────────────────────────────────────────────────────
C_BG       = "#F5F3EF"
C_CONFLICT = "#A32D2D"
C_SAFE     = "#3B6D11"
C_NEUTRAL  = "#888780"
C_AMBER    = "#c8832a"
C_MUTED    = "#6b5a42"
C_GRID     = "#E0D8C8"

plt.rcParams.update({
    "figure.facecolor": C_BG, "axes.facecolor": C_BG,
    "axes.edgecolor": C_NEUTRAL, "axes.labelcolor": C_MUTED,
    "xtick.color": C_MUTED, "ytick.color": C_MUTED,
    "text.color": "#1a1209", "grid.color": C_GRID,
    "grid.linestyle": "--", "grid.alpha": 0.7,
    "font.family": "serif", "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.titlepad": 10,
})

INPUT = sys.argv[1] if len(sys.argv) > 1 else "valparai_cleaned.csv"
log   = []

def out(msg=""):
    print(msg)
    log.append(str(msg))


# ════════════════════════════════════════════════════════════════════════════
# 1. LOAD + CONSOLIDATE
# ════════════════════════════════════════════════════════════════════════════
df = pd.read_csv(INPUT, parse_dates=["date"])

# Monica consolidation (same as EDA script)
MONICA_MAP = {
    "Monica Herd 5": "Monica Herd",
    "Monica Herd 6": "Monica Herd",
    "Monica Herd 7": "Monica Herd",
    "Monica Haerd 8": "Monica Herd 8",
}
df["elephant_id"] = df["elephant_id"].replace(MONICA_MAP)

# Drop the 3 'Unknown' status rows — not useful for training
df = df[df["status"] != "Unknown"].reset_index(drop=True)

# Binary target: 1 = Conflict, 0 = Not conflict
df["target"] = (df["status"] == "Conflict").astype(int)

out("=" * 56)
out("  ElephantSense — Conflict Prediction Model")
out("=" * 56)
out(f"\n  Total rows          : {len(df):,}")
out(f"  Conflict (1)        : {df['target'].sum():,}  ({df['target'].mean()*100:.2f}%)")
out(f"  Non-conflict (0)    : {(df['target']==0).sum():,}  ({(df['target']==0).mean()*100:.2f}%)")
out(f"  scale_pos_weight    : {(df['target']==0).sum() / df['target'].sum():.1f}  (auto-set)")


# ════════════════════════════════════════════════════════════════════════════
# 2. FEATURE ENGINEERING
# ════════════════════════════════════════════════════════════════════════════

# Sort strictly by date to ensure proper chronological order for lag calculations
df = df.sort_values("date").reset_index(drop=True)

# Month → integer
MONTH_NUM = {
    "January":1,"February":2,"March":3,"April":4,
    "May":5,"June":6,"July":7,"August":8,
    "September":9,"October":10,"November":11,"December":12
}
df["month_num"] = df["month"].map(MONTH_NUM)

# Cyclic month encoding — captures Jan≈Dec proximity
df["month_sin"] = np.sin(2 * np.pi * df["month_num"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month_num"] / 12)

# Binary day/night
df["is_night"] = (df["day_night"] == "Night").astype(int)

# Season (dry seasons = higher conflict)
def get_season(m):
    if m in [3, 4, 5]:   return "DryHot"
    if m in [6, 7, 8]:   return "Monsoon"
    if m in [9, 10, 11]: return "PostMonsoon"
    return "Winter"

df["season"] = df["month_num"].apply(get_season)

# Strict Leak-Free Herd Lag Features
df["past_target"] = df.groupby("elephant_id")["target"].shift(1)
df["herd_past_conflicts"] = df.groupby("elephant_id")["past_target"].expanding().sum().reset_index(level=0, drop=True)
df["herd_past_sightings"] = df.groupby("elephant_id")["past_target"].expanding().count().reset_index(level=0, drop=True)
df["herd_historical_conflict_rate"] = (df["herd_past_conflicts"] / df["herd_past_sightings"]).fillna(0.0)
df["herd_recent_conflicts_3"] = df.groupby("elephant_id")["past_target"].transform(lambda x: x.rolling(3, min_periods=1).sum()).fillna(0.0)

# Drop temporary columns
df.drop(columns=["past_target", "herd_past_conflicts", "herd_past_sightings"], inplace=True)

# Pre-compute LOO estate conflict rate globally (for final model fit only)
df["estate_conflict_rate"] = np.nan
for idx, row in df.iterrows():
    others = df[(df["estate"] == row["estate"]) & (df.index != idx)]
    df.at[idx, "estate_conflict_rate"] = (
        others["target"].mean() if len(others) > 0 else 0.0
    )

out(f"\n  Features engineered : month_sin/cos, is_night, season,")
out(f"                        herd_historical_conflict_rate (leak-free),")
out(f"                        herd_recent_conflicts_3 (leak-free),")
out(f"                        estate_conflict_rate (LOO mean)")


# ════════════════════════════════════════════════════════════════════════════
# 3. ENCODE CATEGORICALS
# ════════════════════════════════════════════════════════════════════════════
le_estate = LabelEncoder()
le_season = LabelEncoder()

df["estate_enc"] = le_estate.fit_transform(df["estate"])
df["season_enc"] = le_season.fit_transform(df["season"])

# Features used for the final model training
FEATURES = [
    "estate_enc",           # which estate
    "is_night",             # day or night
    "month_num",            # raw month
    "month_sin",            # cyclic month
    "month_cos",            # cyclic month
    "year",                 # year trend
    "latitude",             # exact location
    "longitude",
    "season_enc",           # ecological season
    "herd_historical_conflict_rate", # leak-free herd history
    "herd_recent_conflicts_3",       # leak-free herd recent activity
    "estate_conflict_rate", # estate conflict rate (LOO)
]

X = df[FEATURES].values
y = df["target"].values

scale_pos_weight = (y == 0).sum() / (y == 1).sum()


# ════════════════════════════════════════════════════════════════════════════
# 4. MODEL — XGBoost with StratifiedKFold CV
# ════════════════════════════════════════════════════════════════════════════
out("\n" + "─" * 56)
out("  Training XGBoost (5-fold stratified CV — LEAK-FREE)")
out("─" * 56)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
y_prob_oof = np.zeros(len(y))

# Compute in-fold estate conflict rates to prevent data leakage during CV evaluation
for train_idx, val_idx in cv.split(df, y):
    df_tr = df.iloc[train_idx].copy()
    df_va = df.iloc[val_idx].copy()

    estate_means = df_tr.groupby("estate")["target"].mean().to_dict()
    global_mean  = df_tr["target"].mean()

    df_tr["in_fold_estate_rate"] = df_tr["estate"].map(estate_means).fillna(global_mean)
    df_va["in_fold_estate_rate"] = df_va["estate"].map(estate_means).fillna(global_mean)

    # Temporary feature matrices for CV fold
    cv_features = FEATURES[:-1] + ["in_fold_estate_rate"]
    X_tr = df_tr[cv_features].values
    X_va = df_va[cv_features].values

    fold_model = xgb.XGBClassifier(
        n_estimators        = 400,
        max_depth           = 5,
        learning_rate       = 0.05,
        subsample           = 0.8,
        colsample_bytree    = 0.8,
        scale_pos_weight    = scale_pos_weight,
        use_label_encoder   = False,
        eval_metric         = "aucpr",
        random_state        = 42,
        n_jobs              = -1,
        verbosity           = 0,
    )
    fold_model.fit(X_tr, y[train_idx])
    y_prob_oof[val_idx] = fold_model.predict_proba(X_va)[:, 1]

y_pred_oof = (y_prob_oof >= 0.35).astype(int)

# ── Metrics ──────────────────────────────────────────────────────────────────
roc_auc  = roc_auc_score(y, y_prob_oof)
pr_auc   = average_precision_score(y, y_prob_oof)

out(f"\n  ROC-AUC (OOF)       : {roc_auc:.4f}")
out(f"  PR-AUC  (OOF)       : {pr_auc:.4f}  ← key metric for imbalanced data")
out(f"\n  Classification report (threshold=0.35):")
report = classification_report(y, y_pred_oof, target_names=["Non-conflict","Conflict"])
out(report)

cm = confusion_matrix(y, y_pred_oof)
tn, fp, fn, tp = cm.ravel()
out(f"  Confusion matrix:")
out(f"    True Negatives  (correctly safe)     : {tn}")
out(f"    False Positives (false alarm)         : {fp}")
out(f"    False Negatives (missed conflicts)    : {fn}  ← want this low")
out(f"    True Positives  (caught conflicts)    : {tp}")


# ── Fit final model on all data for inference ─────────────────────────────
model = xgb.XGBClassifier(
    n_estimators        = 400,
    max_depth           = 5,
    learning_rate       = 0.05,
    subsample           = 0.8,
    colsample_bytree    = 0.8,
    scale_pos_weight    = scale_pos_weight,
    use_label_encoder   = False,
    eval_metric         = "aucpr",
    random_state        = 42,
    n_jobs              = -1,
    verbosity           = 0,
)
model.fit(X, y)


# ════════════════════════════════════════════════════════════════════════════
# 5. PLOTS
# ════════════════════════════════════════════════════════════════════════════

def save(fig, name):
    import os
    fig.savefig(name, dpi=150, bbox_inches="tight", facecolor=C_BG)
    # Also save to graphs/models/ for the frontend dashboard
    dest_path = os.path.join("graphs", "models", name)
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    fig.savefig(dest_path, dpi=150, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)
    out(f"  Saved → {name} (and graphs/models/{name})")

# ── 5a. Feature importance ───────────────────────────────────────────────────
feat_imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()

fig, ax = plt.subplots(figsize=(8, 5.5), facecolor=C_BG)
colors_fi = [C_CONFLICT if v > feat_imp.median() else C_NEUTRAL for v in feat_imp.values]
bars = ax.barh(feat_imp.index, feat_imp.values, color=colors_fi, height=0.6, zorder=2)
ax.xaxis.grid(True, zorder=0); ax.set_axisbelow(True)
ax.set_xlabel("Feature importance (XGBoost gain)")
ax.set_title("What drives conflict prediction?\nFeature importance")
for bar in bars:
    w = bar.get_width()
    ax.text(w + 0.001, bar.get_y() + bar.get_height()/2,
            f"{w:.3f}", va="center", fontsize=8.5, color=C_MUTED)
ax.set_facecolor(C_BG)
# Readable labels
readable = {
    "estate_enc": "Estate",
    "is_night": "Night (0/1)",
    "month_num": "Month (number)",
    "month_sin": "Month (cyclic sin)",
    "month_cos": "Month (cyclic cos)",
    "year": "Year",
    "latitude": "Latitude",
    "longitude": "Longitude",
    "season_enc": "Season",
    "estate_conflict_rate": "Estate historical\nconflict rate",
    "herd_historical_conflict_rate": "Herd historical\nconflict rate",
    "herd_recent_conflicts_3": "Herd recent conflicts\n(past 3 sightings)",
}
ax.set_yticklabels([readable.get(l.get_text(), l.get_text())
                    for l in ax.get_yticklabels()], fontsize=9)
fig.tight_layout()
save(fig, "chart_feature_importance.png")

# ── 5b. Confusion matrix ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5.5, 4.5), facecolor=C_BG)
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=["Non-conflict","Conflict"])
disp.plot(ax=ax, colorbar=False, cmap="Reds")
ax.set_title("Confusion matrix (5-fold OOF, threshold=0.35)")
ax.set_facecolor(C_BG)
fig.patch.set_facecolor(C_BG)
fig.tight_layout()
save(fig, "chart_confusion_matrix.png")

# ── 5c. ROC + PR curves ──────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5), facecolor=C_BG)
fig.suptitle("Model evaluation curves", fontsize=13, fontweight="bold")

# ROC
fpr, tpr, _ = roc_curve(y, y_prob_oof)
ax1.plot(fpr, tpr, color=C_CONFLICT, lw=2, label=f"ROC (AUC={roc_auc:.3f})")
ax1.plot([0,1],[0,1], color=C_NEUTRAL, lw=1, ls="--", label="Random")
ax1.set_xlabel("False positive rate"); ax1.set_ylabel("True positive rate")
ax1.set_title("ROC curve")
ax1.legend(fontsize=9, framealpha=0.4)
ax1.yaxis.grid(True); ax1.set_axisbelow(True)
ax1.set_facecolor(C_BG)

# Precision-Recall
prec, rec, _ = precision_recall_curve(y, y_prob_oof)
ax2.plot(rec, prec, color=C_AMBER, lw=2, label=f"PR (AUC={pr_auc:.3f})")
baseline = y.mean()
ax2.axhline(baseline, color=C_NEUTRAL, lw=1, ls="--",
            label=f"Baseline ({baseline:.3f})")
ax2.set_xlabel("Recall"); ax2.set_ylabel("Precision")
ax2.set_title("Precision-recall curve\n(key metric for imbalanced data)")
ax2.legend(fontsize=9, framealpha=0.4)
ax2.yaxis.grid(True); ax2.set_axisbelow(True)
ax2.set_facecolor(C_BG)

fig.tight_layout()
save(fig, "chart_roc_pr_curves.png")

# ── 5d. Predicted conflict probability by estate (top 20) ────────────────────
estate_probs = df.copy()
estate_probs["predicted_prob"] = y_prob_oof
estate_avg = (estate_probs.groupby("estate")["predicted_prob"]
                           .mean()
                           .sort_values(ascending=False)
                           .head(20))

fig, ax = plt.subplots(figsize=(9, 6), facecolor=C_BG)
bar_colors = [C_CONFLICT if v > 0.15 else
              C_AMBER    if v > 0.08 else
              C_NEUTRAL  for v in estate_avg.values[::-1]]
bars = ax.barh(estate_avg.index[::-1], estate_avg.values[::-1],
               color=bar_colors, height=0.65, zorder=2)
ax.axvline(0.10, color=C_CONFLICT, lw=1, ls="--", alpha=0.6,
           label="10% threshold")
ax.xaxis.grid(True, zorder=0); ax.set_axisbelow(True)
ax.set_xlabel("Mean predicted conflict probability")
ax.set_title("Top 20 estates by predicted conflict probability")
for bar in bars:
    w = bar.get_width()
    ax.text(w + 0.002, bar.get_y() + bar.get_height()/2,
            f"{w*100:.1f}%", va="center", fontsize=8.5, color=C_MUTED)
ax.legend(fontsize=9, framealpha=0.4)
ax.set_xlim(0, estate_avg.max() * 1.25)
ax.set_facecolor(C_BG)
legend_patches = [
    mpatches.Patch(color=C_CONFLICT, label="High risk  (>15%)"),
    mpatches.Patch(color=C_AMBER,    label="Medium risk (8–15%)"),
    mpatches.Patch(color=C_NEUTRAL,  label="Lower risk  (<8%)"),
]
ax.legend(handles=legend_patches, fontsize=9, framealpha=0.4)
fig.tight_layout()
save(fig, "chart_conflict_prob_by_estate.png")

# ── 5e. Probability distribution: conflict vs non-conflict ───────────────────
fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=C_BG)
ax.hist(y_prob_oof[y==0], bins=40, color=C_SAFE,     alpha=0.65,
        label="Non-conflict", density=True)
ax.hist(y_prob_oof[y==1], bins=40, color=C_CONFLICT, alpha=0.75,
        label="Conflict",     density=True)
ax.axvline(0.35, color=C_AMBER, lw=1.5, ls="--", label="Decision threshold (0.35)")
ax.set_xlabel("Predicted conflict probability")
ax.set_ylabel("Density")
ax.set_title("Predicted probability distribution\nConflict vs Non-conflict")
ax.legend(fontsize=9, framealpha=0.4)
ax.yaxis.grid(True); ax.set_axisbelow(True)
ax.set_facecolor(C_BG)
fig.tight_layout()
save(fig, "chart_probability_distribution.png")


# ════════════════════════════════════════════════════════════════════════════
# 6. INTERACTIVE PREDICTOR FUNCTION
# ════════════════════════════════════════════════════════════════════════════

# Pre-compute estate conflict rates from the full dataset for inference
estate_rate_lookup = (
    df.groupby("estate")["target"].mean().to_dict()
)

# Pre-compute herd rates lookup from the last record of each herd to represent their current state in 2024
herd_rate_lookup = (
    df.groupby("elephant_id")["herd_historical_conflict_rate"].last().to_dict()
)
herd_recent_3_lookup = (
    df.groupby("elephant_id")["herd_recent_conflicts_3"].last().to_dict()
)

def predict_conflict(
    estate: str,
    month: str,
    day_night: str,
    year: int = 2024,
    latitude: float = None,
    longitude: float = None,
    elephant_id: str = None,
):
    """
    Predict conflict probability for a given scenario.

    Parameters
    ----------
    estate     : str  — estate name, e.g. "Thaimudi"
    month      : str  — full month name, e.g. "November"
    day_night  : str  — "Day" or "Night"
    year       : int  — year (default 2024)
    latitude   : float — optional; uses estate median if None
    longitude  : float — optional; uses estate median if None
    elephant_id: str  — optional herd name for risk flag

    Returns
    -------
    dict with probability, risk_level, and key drivers
    """
    # Encode estate
    if estate in le_estate.classes_:
        estate_enc = le_estate.transform([estate])[0]
    else:
        estate_enc = 0
        print(f"  ⚠ Unknown estate '{estate}', using default encoding")

    month_num = MONTH_NUM.get(month, 6)
    month_sin = np.sin(2 * np.pi * month_num / 12)
    month_cos = np.cos(2 * np.pi * month_num / 12)
    is_night  = 1 if day_night.strip().lower() == "night" else 0
    season    = get_season(month_num)
    season_enc = le_season.transform([season])[0] if season in le_season.classes_ else 0

    # Use estate medians for lat/lon if not provided
    if latitude is None or longitude is None:
        estate_df = df[df["estate"] == estate]
        latitude  = estate_df["latitude"].median()  if latitude  is None else latitude
        longitude = estate_df["longitude"].median() if longitude is None else longitude

    est_conflict_rate = estate_rate_lookup.get(estate, df["target"].mean())

    # Look up herd features for inference
    herd_rate = herd_rate_lookup.get(elephant_id, 0.0) if elephant_id else 0.0
    herd_recent_3 = herd_recent_3_lookup.get(elephant_id, 0.0) if elephant_id else 0.0

    row = np.array([[
        estate_enc, is_night, month_num, month_sin, month_cos,
        year, latitude, longitude, season_enc,
        herd_rate, herd_recent_3, est_conflict_rate
    ]])

    prob = model.predict_proba(row)[0][1]

    if prob >= 0.35:   risk = "HIGH"
    elif prob >= 0.15: risk = "MEDIUM"
    elif prob >= 0.07: risk = "LOW"
    else:              risk = "VERY LOW"

    result = {
        "estate":       estate,
        "month":        month,
        "day_night":    day_night,
        "year":         year,
        "elephant_id":  elephant_id or "Not specified",
        "conflict_prob": f"{prob*100:.1f}%",
        "risk_level":   risk,
        "season":       season,
        "estate_historical_conflict_rate": f"{est_conflict_rate*100:.1f}%",
    }
    return result


# ── Demo predictions ─────────────────────────────────────────────────────────
out("\n" + "═" * 56)
out("  DEMO PREDICTIONS")
out("═" * 56)

scenarios = [
    ("Thaimudi",      "November",  "Night", 2024, "Monica Herd"),
    ("Thaimudi",      "November",  "Day",   2024, "Monica Herd"),
    ("Velonie",       "June",      "Day",   2024, None),
    ("Cinchona",      "September", "Night", 2024, "Ig"),
    ("Varatuparai",   "January",   "Night", 2024, "Tusker"),
    ("Lower Paralai", "March",     "Day",   2024, None),
    ("Pannimedu",     "October",   "Night", 2023, "Stepear"),
]

for estate, month, dn, year, herd in scenarios:
    r = predict_conflict(estate, month, dn, year, elephant_id=herd)
    herd_str = herd or "—"
    out(f"\n  {estate:<18} | {month:<10} | {dn:<5} | {herd_str:<28}")
    out(f"  → Conflict probability : {r['conflict_prob']}")
    out(f"  → Risk level           : {r['risk_level']}")
    out(f"  → Estate historical    : {r['estate_historical_conflict_rate']}")


# ── Save report ───────────────────────────────────────────────────────────────
out("\n" + "═" * 56)
out("  OUTPUT FILES")
out("═" * 56)
outputs = [
    "chart_feature_importance.png",
    "chart_confusion_matrix.png",
    "chart_roc_pr_curves.png",
    "chart_conflict_prob_by_estate.png",
    "chart_probability_distribution.png",
]
for o in outputs:
    out(f"  {o}")

with open("model_results.txt", "w") as f:
    f.write("\n".join(log))
out("\n  model_results.txt saved.")
out("\n  predict_conflict() is ready — import and call directly.")