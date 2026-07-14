"""
========================================================
  ElephantSense — Movement Prediction Model
  XGBoost next-region multi-class classifier

  What this predicts:
    Given an elephant is currently in region X at a
    certain time, predict which region it moves to next.

  Features: current region, month, season, year,
            day/night, coordinates, herd identity,
            current event type, historical conflict
            rate of both current and candidate regions.

  Markov Chain is run separately and used ONLY for
  cross-validation — NOT as training features.
  The two models are compared head-to-head after.

  Outputs:
    • movement_model_report.txt
    • chart_mv_feature_importance.png
    • chart_mv_topk_accuracy.png
    • chart_mv_mc_comparison.png
    • chart_mv_confusion_top15.png
    • chart_mv_prediction_confidence.png
========================================================
"""

import sys, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    classification_report, top_k_accuracy_score,
    confusion_matrix, ConfusionMatrixDisplay
)
import xgboost as xgb
warnings.filterwarnings("ignore")

# ── Style ────────────────────────────────────────────────────────────────────
C_BG      = "#F5F3EF"
C_ACCENT  = "#185FA5"
C_AMBER   = "#c8832a"
C_CONFLICT= "#A32D2D"
C_STAY    = "#3B6D11"
C_NEUTRAL = "#888780"
C_GRID    = "#E0D8C8"
C_MUTED   = "#6b5a42"

plt.rcParams.update({
    "figure.facecolor": C_BG, "axes.facecolor": C_BG,
    "axes.edgecolor": C_NEUTRAL, "axes.labelcolor": C_MUTED,
    "xtick.color": C_MUTED, "ytick.color": C_MUTED,
    "text.color": "#1a1209", "grid.color": C_GRID,
    "grid.linestyle": "--", "grid.alpha": 0.7,
    "font.family": "serif", "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False,
    "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.titlepad": 10,
})

INPUT = sys.argv[1] if len(sys.argv) > 1 else "valparai_cleaned.csv"
log   = []
def out(msg=""):
    print(msg)
    log.append(str(msg))

def save_fig(fig, name):
    fig.savefig(name, dpi=150, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)
    out(f"  Saved → {name}")


# ════════════════════════════════════════════════════════════════════════════
# 1. LOAD & PREPARE
# ════════════════════════════════════════════════════════════════════════════
df_raw = pd.read_csv(INPUT, parse_dates=["date"])
df_raw.columns = df_raw.columns.str.strip().str.lower().str.replace(" ","_")
df_raw.rename(columns={"estate":"region","status":"event_type",
                        "day_night":"time_of_day"}, inplace=True)

MONTH_NUM = {"January":1,"February":2,"March":3,"April":4,"May":5,"June":6,
             "July":7,"August":8,"September":9,"October":10,
             "November":11,"December":12}
df_raw["month"]       = df_raw["month"].map(MONTH_NUM)
df_raw["is_conflict"] = df_raw["event_type"].str.lower().str.contains("conflict", na=False)
df_raw["is_night"]    = df_raw["time_of_day"].str.lower().str.contains("night", na=False)
MONICA_MAP = {"Monica Herd 5":"Monica Herd","Monica Herd 6":"Monica Herd",
              "Monica Herd 7":"Monica Herd","Monica Haerd 8":"Monica Herd 8"}
df_raw["elephant_id"] = df_raw["elephant_id"].replace(MONICA_MAP)

df = (df_raw[df_raw["elephant_id"] != "Unknown"]
      .sort_values(["elephant_id","date"])
      .reset_index(drop=True)
      .copy())

out("=" * 58)
out("  ElephantSense — Movement Prediction Model")
out("=" * 58)
out(f"\n  Named rows     : {len(df):,}")
out(f"  Elephants      : {df['elephant_id'].nunique()}")
out(f"  Unique regions : {df['region'].nunique()}")

# ════════════════════════════════════════════════════════════════════════════
# 1.5. DEFINE GEOGRAPHIC ZONES (Option 3)
# ════════════════════════════════════════════════════════════════════════════
out("\n[1.5] Grouping regions into 8 geographic zones...")
from sklearn.cluster import KMeans

region_coords = df.groupby("region")[["latitude", "longitude"]].median().dropna()
kmeans = KMeans(n_clusters=8, random_state=42, n_init=10)
region_coords["zone"] = kmeans.fit_predict(region_coords[["latitude", "longitude"]])

# Name each KMeans cluster after its most-visited estate
sighting_counts = df["region"].value_counts().to_dict()

zone_to_top_estate = {}
for zone_id in range(8):
    estates_in_zone = [r for r, z in zip(region_coords.index,
                                          region_coords["zone"])
                       if z == zone_id]
    top_estate = max(estates_in_zone,
                     key=lambda r: sighting_counts.get(r, 0))
    zone_to_top_estate[zone_id] = f"{top_estate} Zone"

REGION_TO_ZONE = {r: zone_to_top_estate[z]
                  for r, z in region_coords["zone"].items()}
df["zone"] = df["region"].map(REGION_TO_ZONE)
df = df.dropna(subset=["zone"]).copy()

out(f"  Regions mapped to zones: {len(REGION_TO_ZONE)}")
out(f"  Rows after mapping zones: {len(df):,}")


# ════════════════════════════════════════════════════════════════════════════
# 2. BUILD MARKOV CHAIN  (for comparison only — not used as features)
# ════════════════════════════════════════════════════════════════════════════
out("\n[2] Building Markov Chain (for comparison, not training)...")

zones     = sorted(df["zone"].dropna().unique())
N         = len(zones)
idx       = {z: i for i, z in enumerate(zones)}
region_idx = {r: i for i, r in enumerate(sorted(df["region"].dropna().unique()))}

agg_counts    = np.zeros((N, N), dtype=float)
eleph_counts  = {}

for eid, grp in df.groupby("elephant_id"):
    seq_regions = grp["region"].dropna()
    seq_regions = seq_regions.loc[seq_regions.ne(seq_regions.shift())].tolist()
    seq_zones   = [REGION_TO_ZONE[r] for r in seq_regions if r in REGION_TO_ZONE]

    if len(seq_zones) < 2:
        continue
    mat = np.zeros((N, N), dtype=float)
    for a, b in zip(seq_zones[:-1], seq_zones[1:]):
        if a in idx and b in idx:
            mat[idx[a], idx[b]] += 1
            agg_counts[idx[a], idx[b]] += 1
    eleph_counts[eid] = mat

def normalise(mat):
    s = mat.sum(axis=1, keepdims=True)
    s[s == 0] = 1
    return mat / s

agg_probs = normalise(agg_counts)

# Stationary distribution
pi = np.ones(N) / N
for _ in range(10_000):
    pi_new = pi @ agg_probs
    if np.allclose(pi_new, pi, atol=1e-10):
        break
    pi = pi_new
stationary = {zones[i]: pi[i] for i in range(N)}

out(f"  MC built: {N} zones, {len(eleph_counts)} elephants with transitions")


# ════════════════════════════════════════════════════════════════════════════
# 3. BUILD TRANSITION DATASET  (XGBoost features only — no MC probabilities)
# ════════════════════════════════════════════════════════════════════════════
out("\n[2] Building transition dataset...")

HIGH_RISK_HERDS = {"Monica Herd","Ig","Tusker","Stepear",
                   "Step Ear Pachamalai","Step Ear Herd Pachamalai"}

# Historical conflict rate per region (leak-safe: full dataset average,
# not from the transition rows themselves — no target leakage here since
# conflict rate is a property of the region, not the next_region label)
region_conf_rate = (df.groupby("region")["is_conflict"]
                      .mean().to_dict())

def get_season(m):
    if m in [3,4,5]:    return 0   # Summer / Dry
    if m in [6,7,8]:    return 1   # SW Monsoon
    if m in [9,10,11]:  return 2   # NE Monsoon / Post-Monsoon
    return 3                        # Winter

records = []
for eid, grp in df.groupby("elephant_id"):
    grp = grp.reset_index(drop=True)
    for i in range(len(grp) - 1):
        curr = grp.iloc[i]
        nxt  = grp.iloc[i + 1]
        curr_r = curr["region"]
        next_r = nxt["region"]

        if curr_r == next_r:          # not a real move
            continue
        if curr_r not in REGION_TO_ZONE or next_r not in REGION_TO_ZONE:
            continue
            
        curr_z = REGION_TO_ZONE[curr_r]
        next_z = REGION_TO_ZONE[next_r]

        month_num = int(curr["month"]) if pd.notna(curr["month"]) else 6
        records.append({
            # identifiers
            "elephant_id":      eid,
            "current_region":   curr_r,
            "current_zone":     curr_z,
            "next_zone":        next_z,        # TARGET
            # features
            "curr_zone_enc":    idx[curr_z],   # which zone (integer)
            "curr_region_enc":  region_idx[curr_r], # which estate the elephant is currently in
            "prev_region_enc":  region_idx.get(grp.iloc[i-1]["region"], -1) if i > 0 else -1,
            "prev_prev_region_enc": region_idx.get(grp.iloc[i-2]["region"], -1) if i > 1 else -1,
            "month_num":        month_num,
            "month_sin":        np.sin(2 * np.pi * month_num / 12),
            "month_cos":        np.cos(2 * np.pi * month_num / 12),
            "season":           get_season(month_num),
            "is_night":         int(curr["is_night"]),
            "year":             int(curr["year"]) if pd.notna(curr["year"]) else 2020,
            "curr_lat":         curr["latitude"],
            "curr_lon":         curr["longitude"],
            "is_conflict_curr": int(curr["is_conflict"]),  # current event is conflict
            "is_high_risk":     int(eid in HIGH_RISK_HERDS),
            "curr_conf_rate":   region_conf_rate.get(curr_r, 0.0),
        })

tdf = pd.DataFrame(records)

# Filter rare next_zone classes (< 5 samples) — can't learn from them
freq          = tdf["next_zone"].value_counts()
valid_targets = freq[freq >= 5].index
tdf           = tdf[tdf["next_zone"].isin(valid_targets)].reset_index(drop=True)

out(f"  Transition rows (after filtering rare classes): {len(tdf):,}")
out(f"  Target classes (next zones): {tdf['next_zone'].nunique()}")
out(f"  Random baseline (top-1): {1/tdf['next_zone'].nunique()*100:.1f}%")


# ════════════════════════════════════════════════════════════════════════════
# 4. ENCODE + SPLIT
# ════════════════════════════════════════════════════════════════════════════
le_target = LabelEncoder()
tdf["target"] = le_target.fit_transform(tdf["next_zone"])
n_classes     = len(le_target.classes_)

FEATURE_COLS = [
    "curr_zone_enc",     # which zone the elephant is currently in
    "curr_region_enc",   # which estate the elephant is currently in
    "prev_region_enc",   # previous region
    "prev_prev_region_enc", # region before that
    "month_num",         # month as integer
    "month_sin",         # cyclic month
    "month_cos",         # cyclic month
    "season",            # ecological season
    "is_night",          # day or night
    "year",              # year (captures long-term trend)
    "curr_lat",          # latitude of current estate
    "curr_lon",          # longitude of current estate
    "is_conflict_curr",  # was the current event already a conflict?
    "is_high_risk",      # is this a known high-conflict herd?
    "curr_conf_rate",    # historical conflict rate of current estate
]

X = tdf[FEATURE_COLS].values
y = tdf["target"].values

out(f"\n  Features used ({len(FEATURE_COLS)}): {FEATURE_COLS}")


# ════════════════════════════════════════════════════════════════════════════
# 5. TRAIN XGBOOST
# ════════════════════════════════════════════════════════════════════════════
out("\n[3] Training XGBoost multi-class classifier...")

model = xgb.XGBClassifier(
    n_estimators      = 500,
    max_depth         = 6,
    learning_rate     = 0.05,
    subsample         = 0.8,
    colsample_bytree  = 0.8,
    objective         = "multi:softprob",
    num_class         = n_classes,
    eval_metric       = "mlogloss",
    use_label_encoder = False,
    random_state      = 42,
    n_jobs            = -1,
    verbosity         = 0,
)

cv           = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
y_prob_oof   = cross_val_predict(model, X, y, cv=cv, method="predict_proba")
y_pred_oof   = y_prob_oof.argmax(axis=1)

top1_acc = (y_pred_oof == y).mean()
top3_acc = top_k_accuracy_score(y, y_prob_oof, k=3)
top5_acc = top_k_accuracy_score(y, y_prob_oof, k=5)
baseline = 1 / n_classes

out(f"\n  Top-1 accuracy : {top1_acc*100:.1f}%   (random baseline: {baseline*100:.1f}%)")
out(f"  Top-3 accuracy : {top3_acc*100:.1f}%")
out(f"  Top-5 accuracy : {top5_acc*100:.1f}%")

# Fit on full data for inference
model.fit(X, y)


# ════════════════════════════════════════════════════════════════════════════
# 6. MARKOV CHAIN PREDICTIONS (separate evaluation, same test set)
# ════════════════════════════════════════════════════════════════════════════
out("\n[4] Evaluating Markov Chain on same transition rows...")

mc_top1_correct = 0
mc_top3_correct = 0
mc_top5_correct = 0
mc_pred_list    = []   # top-1 MC prediction per row

for _, row in tdf.iterrows():
    curr_z = row["current_zone"]
    next_z = row["next_zone"]
    eid    = row["elephant_id"]

    if curr_z not in idx:
        mc_pred_list.append("Unknown")
        continue

    ci = idx[curr_z]

    # Use per-elephant MC if available, else aggregate
    if eid in eleph_counts:
        mat = normalise(eleph_counts[eid])
    else:
        mat = agg_probs

    row_probs = mat[ci]                           # prob over all N zones
    ranked    = np.argsort(row_probs)[::-1]       # descending

    mc_top1 = zones[ranked[0]]
    mc_pred_list.append(mc_top1)

    if mc_top1 == next_z:
        mc_top1_correct += 1
    if next_z in [zones[ranked[k]] for k in range(min(3, N))]:
        mc_top3_correct += 1
    if next_z in [zones[ranked[k]] for k in range(min(5, N))]:
        mc_top5_correct += 1

n = len(tdf)
mc_top1_acc = mc_top1_correct / n
mc_top3_acc = mc_top3_correct / n
mc_top5_acc = mc_top5_correct / n

out(f"\n  MC Top-1 accuracy : {mc_top1_acc*100:.1f}%")
out(f"  MC Top-3 accuracy : {mc_top3_acc*100:.1f}%")
out(f"  MC Top-5 accuracy : {mc_top5_acc*100:.1f}%")


# ════════════════════════════════════════════════════════════════════════════
# 7. CROSS-VALIDATION — WHERE DO THEY AGREE / DISAGREE?
# ════════════════════════════════════════════════════════════════════════════
out("\n[5] Cross-validating ML vs MC predictions...")

tdf["ml_pred"]    = le_target.inverse_transform(y_pred_oof)
tdf["mc_pred"]    = mc_pred_list
tdf["actual"]     = tdf["next_zone"]
tdf["ml_correct"] = tdf["ml_pred"] == tdf["actual"]
tdf["mc_correct"] = tdf["mc_pred"] == tdf["actual"]

# Agreement categories
both_right   = (tdf["ml_correct"] & tdf["mc_correct"]).sum()
ml_only      = (tdf["ml_correct"] & ~tdf["mc_correct"]).sum()
mc_only      = (~tdf["ml_correct"] & tdf["mc_correct"]).sum()
both_wrong   = (~tdf["ml_correct"] & ~tdf["mc_correct"]).sum()
both_agree   = (tdf["ml_pred"] == tdf["mc_pred"]).sum()

out(f"\n  Agreement analysis (n={n}):")
out(f"    Both correct              : {both_right:4d}  ({both_right/n*100:.1f}%)")
out(f"    ML correct, MC wrong      : {ml_only:4d}  ({ml_only/n*100:.1f}%)")
out(f"    MC correct, ML wrong      : {mc_only:4d}  ({mc_only/n*100:.1f}%)")
out(f"    Both wrong                : {both_wrong:4d}  ({both_wrong/n*100:.1f}%)")
out(f"    Both predict same zone    : {both_agree:4d}  ({both_agree/n*100:.1f}%)")
out(f"\n  → When both agree: use as high-confidence prediction")
out(f"  → When only ML correct: temporal/herd context mattered")
out(f"  → When only MC correct: transition history dominated")

# Where both are wrong — most common actual destinations missed
missed = tdf[~tdf["ml_correct"] & ~tdf["mc_correct"]]["actual"].value_counts().head(8)
out(f"\n  Most-missed zones (both models wrong):")
for reg, cnt in missed.items():
    out(f"    {reg:<30} {cnt} times missed")


# ════════════════════════════════════════════════════════════════════════════
# 8. CLASSIFICATION REPORT — TOP 15 CLASSES
# ════════════════════════════════════════════════════════════════════════════
out("\n[6] Classification reports — top 15 destinations...")

top15_classes = tdf["target"].value_counts().head(15).index.tolist()
mask15        = np.isin(y, top15_classes) & np.isin(y_pred_oof, top15_classes)

out("\n  XGBoost report (top 15 destinations):")
out(classification_report(
    y[mask15], y_pred_oof[mask15],
    labels=top15_classes,
    target_names=[le_target.classes_[c] for c in top15_classes],
    zero_division=0
))

# MC report on same subset
mc_encoded = tdf["mc_pred"].map(
    lambda x: le_target.transform([x])[0] if x in le_target.classes_ else -1
).values
mc_mask = (mc_encoded != -1) & np.isin(y, top15_classes) & np.isin(mc_encoded, top15_classes)

out("  Markov Chain report (top 15 destinations):")
out(classification_report(
    y[mc_mask], mc_encoded[mc_mask],
    labels=top15_classes,
    target_names=[le_target.classes_[c] for c in top15_classes],
    zero_division=0
))


# ════════════════════════════════════════════════════════════════════════════
# 9. INFERENCE FUNCTION
# ════════════════════════════════════════════════════════════════════════════
def predict_movement(
    current_region: str,
    month,
    day_night: str  = "Night",
    year: int       = 2024,
    elephant_id: str = None,
    top_k: int      = 5,
    prev_region: str = None,
    prev_prev_region: str = None,
) -> pd.DataFrame:
    """
    Predict top-K most likely next zones.
    Returns ML predictions and MC predictions side by side.

    Parameters
    ----------
    current_region : e.g. "Thaimudi"
    month          : "November" or 11
    day_night      : "Day" or "Night"
    year           : int
    elephant_id    : optional herd name
    top_k          : number of predictions to return
    prev_region    : optional previous region name
    prev_prev_region : optional region name before that

    Returns
    -------
    DataFrame with ML rank, MC rank, and confidence for each region
    """
    if current_region not in region_idx:
        print(f"  Region '{current_region}' not in dataset.")
        return pd.DataFrame()

    # Look up previous regions if not explicitly provided
    if elephant_id and elephant_id != "Unknown":
        eleph_df = df[df["elephant_id"] == elephant_id].sort_values("date")
        if not eleph_df.empty:
            path = eleph_df["region"].loc[eleph_df["region"].ne(eleph_df["region"].shift())].tolist()
            if len(path) > 0:
                if path[-1] == current_region:
                    if prev_region is None and len(path) > 1:
                        prev_region = path[-2]
                    if prev_prev_region is None and len(path) > 2:
                        prev_prev_region = path[-3]
                else:
                    if prev_region is None:
                        prev_region = path[-1]
                    if prev_prev_region is None and len(path) > 1:
                        prev_prev_region = path[-2]

    prev_reg_enc = region_idx.get(prev_region, -1) if prev_region in region_idx else -1
    prev_prev_reg_enc = region_idx.get(prev_prev_region, -1) if prev_prev_region in region_idx else -1

    curr_z = REGION_TO_ZONE.get(current_region)
    month_num = MONTH_NUM.get(month, month) if isinstance(month, str) else int(month)

    feat = np.array([[
        idx[curr_z],
        region_idx[current_region],
        prev_reg_enc,
        prev_prev_reg_enc,
        month_num,
        np.sin(2 * np.pi * month_num / 12),
        np.cos(2 * np.pi * month_num / 12),
        get_season(month_num),
        1 if "night" in str(day_night).lower() else 0,
        year,
        df[df["region"]==current_region]["latitude"].median(),
        df[df["region"]==current_region]["longitude"].median(),
        0,   # is_conflict_curr unknown at prediction time
        1 if elephant_id in HIGH_RISK_HERDS else 0,
        region_conf_rate.get(current_region, 0.0),
    ]])

    ml_probs  = model.predict_proba(feat)[0]        # shape: (n_classes,)
    ml_top_k  = np.argsort(ml_probs)[::-1][:top_k]

    # MC predictions
    ci = idx[curr_z]
    if elephant_id and elephant_id in eleph_counts:
        mc_mat = normalise(eleph_counts[elephant_id])
    else:
        mc_mat = agg_probs
    mc_row    = mc_mat[ci]
    mc_ranked = np.argsort(mc_row)[::-1]

    # Build MC rank lookup
    mc_rank_lookup = {zones[mc_ranked[k]]: k+1 for k in range(N)}

    results = []
    for rank, cls_idx in enumerate(ml_top_k, 1):
        zone_name = le_target.classes_[cls_idx]
        ml_prob   = ml_probs[cls_idx]
        # MC prob for this same zone
        mc_prob   = mc_row[idx[zone_name]] if zone_name in idx else 0.0
        mc_rank   = mc_rank_lookup.get(zone_name, N)
        agreement = "✓ Both agree" if mc_rank <= top_k else "— ML only"

        results.append({
            "ML Rank":       rank,
            "Next Zone":     zone_name,
            "ML Prob":       f"{ml_prob*100:.1f}%",
            "MC Rank":       mc_rank,
            "MC Prob":       f"{mc_prob*100:.1f}%",
            "Agreement":     agreement,
        })

    return pd.DataFrame(results)


# ════════════════════════════════════════════════════════════════════════════
# 10. DEMO PREDICTIONS
# ════════════════════════════════════════════════════════════════════════════
out("\n" + "═"*58)
out("  DEMO PREDICTIONS — ML vs MC side by side")
out("═"*58)

demos = [
    ("Thaimudi",      "November",  "Night", 2024, "Monica Herd"),
    ("Cinchona",      "September", "Night", 2024, "Ig"),
    ("Velonie",       "June",      "Day",   2024, None),
    ("Pannimedu",     "October",   "Night", 2023, "Stepear"),
    ("Lower Paralai", "January",   "Night", 2024, "Tusker"),
]

for curr_r, month, dn, year, eid in demos:
    out(f"\n  🐘 {eid or 'Unknown'} | {curr_r} | {month} | {dn}")
    result = predict_movement(curr_r, month, dn, year, eid, top_k=5)
    if not result.empty:
        out(result.to_string(index=False))


# ════════════════════════════════════════════════════════════════════════════
# 11. PLOTS
# ════════════════════════════════════════════════════════════════════════════
out("\n[7] Generating charts...")

# ── Feature importance ────────────────────────────────────────────────────────
FEAT_LABELS = {
    "curr_zone_enc":    "Current zone",
    "curr_region_enc":  "Current region",
    "prev_region_enc":  "Previous region",
    "prev_prev_region_enc": "Prev prev region",
    "month_num":        "Month (number)",
    "month_sin":        "Month (sin)",
    "month_cos":        "Month (cos)",
    "season":           "Season",
    "is_night":         "Night flag",
    "year":             "Year",
    "curr_lat":         "Latitude",
    "curr_lon":         "Longitude",
    "is_conflict_curr": "Currently in conflict",
    "is_high_risk":     "High-risk herd",
    "curr_conf_rate":   "Estate conflict rate",
}
fi = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values()
fi.index = [FEAT_LABELS[f] for f in fi.index]

fig, ax = plt.subplots(figsize=(8, 5.5), facecolor=C_BG)
colors = [C_CONFLICT if v >= fi.quantile(0.75) else
          C_AMBER    if v >= fi.median()        else
          C_NEUTRAL  for v in fi.values]
bars = ax.barh(fi.index, fi.values, color=colors, height=0.65, zorder=2)
ax.xaxis.grid(True, zorder=0); ax.set_axisbelow(True)
ax.set_xlabel("Feature importance (XGBoost gain)")
ax.set_title("Movement model — feature importance")
for bar in bars:
    w = bar.get_width()
    ax.text(w + 0.0005, bar.get_y() + bar.get_height()/2,
            f"{w:.4f}", va="center", fontsize=8, color=C_MUTED)
ax.set_facecolor(C_BG)
fig.tight_layout()
save_fig(fig, "chart_mv_feature_importance.png")

# ── Top-K accuracy: ML vs MC vs baseline ─────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5), facecolor=C_BG)
x   = np.arange(3)
w   = 0.25
ks  = ["Top-1", "Top-3", "Top-5"]
ml_accs = [top1_acc*100, top3_acc*100, top5_acc*100]
mc_accs = [mc_top1_acc*100, mc_top3_acc*100, mc_top5_acc*100]
bl_accs = [baseline*100, min(baseline*3*100,100), min(baseline*5*100,100)]

ax.bar(x - w,   ml_accs, width=w, color=C_ACCENT,   label="XGBoost",       zorder=2)
ax.bar(x,       mc_accs, width=w, color=C_AMBER,    label="Markov Chain",  zorder=2)
ax.bar(x + w,   bl_accs, width=w, color=C_NEUTRAL,  label="Random baseline", zorder=2, alpha=0.6)

for i, (ml, mc, bl) in enumerate(zip(ml_accs, mc_accs, bl_accs)):
    ax.text(i-w,   ml+0.5, f"{ml:.1f}%", ha="center", fontsize=9, color=C_MUTED)
    ax.text(i,     mc+0.5, f"{mc:.1f}%", ha="center", fontsize=9, color=C_MUTED)
    ax.text(i+w,   bl+0.5, f"{bl:.1f}%", ha="center", fontsize=9, color=C_MUTED)

ax.set_xticks(x); ax.set_xticklabels(ks)
ax.set_ylabel("Accuracy (%)")
ax.set_title("XGBoost vs Markov Chain vs Baseline\nnext-zone prediction accuracy")
ax.legend(fontsize=9, framealpha=0.4)
ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True)
ax.set_ylim(0, 110)
ax.set_facecolor(C_BG)
fig.tight_layout()
save_fig(fig, "chart_mv_topk_accuracy.png")

# ── Agreement breakdown (stacked bar) ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4.5), facecolor=C_BG)
cats   = ["Both correct", "ML only", "MC only", "Both wrong"]
vals   = [both_right, ml_only, mc_only, both_wrong]
colors = [C_STAY, C_ACCENT, C_AMBER, C_CONFLICT]
bars   = ax.bar(cats, vals, color=colors, width=0.5, zorder=2)
for bar, val in zip(bars, vals):
    pct = val/n*100
    ax.text(bar.get_x()+bar.get_width()/2, val+10,
            f"{val}\n({pct:.1f}%)", ha="center", fontsize=10, color=C_MUTED)
ax.set_ylabel("Number of transitions")
ax.set_title("XGBoost vs Markov Chain\nprediction agreement breakdown")
ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True)
ax.set_facecolor(C_BG)
fig.tight_layout()
save_fig(fig, "chart_mv_mc_comparison.png")

# ── Confusion matrix: top 10 classes ─────────────────────────────────────────
top10_cls   = tdf["target"].value_counts().head(10).index.tolist()
mask10      = np.isin(y, top10_cls) & np.isin(y_pred_oof, top10_cls)
cm          = confusion_matrix(y[mask10], y_pred_oof[mask10], labels=top10_cls)
cm_labels   = [le_target.classes_[c][:10] for c in top10_cls]

fig, ax = plt.subplots(figsize=(10, 8), facecolor=C_BG)
sns.heatmap(cm, xticklabels=cm_labels, yticklabels=cm_labels,
            annot=True, fmt="d", cmap="Blues",
            linewidths=0.4, linecolor=C_GRID,
            ax=ax, cbar_kws={"shrink":0.8})
ax.set_title("Confusion matrix — XGBoost\n(top 10 most common next zones)")
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.xticks(rotation=35, ha="right", fontsize=9)
plt.yticks(rotation=0, fontsize=9)
ax.set_facecolor(C_BG)
fig.patch.set_facecolor(C_BG)
fig.tight_layout()
save_fig(fig, "chart_mv_confusion_top10.png")

# ── ML confidence distribution ────────────────────────────────────────────────
top1_conf = y_prob_oof.max(axis=1)   # confidence of ML's top-1 prediction
correct   = y_pred_oof == y

fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=C_BG)
ax.hist(top1_conf[correct],  bins=30, color=C_STAY,    alpha=0.75,
        label="Correct prediction",   density=True)
ax.hist(top1_conf[~correct], bins=30, color=C_CONFLICT, alpha=0.75,
        label="Wrong prediction",     density=True)
ax.set_xlabel("ML confidence (max probability)")
ax.set_ylabel("Density")
ax.set_title("ML prediction confidence distribution\nCorrect vs incorrect predictions")
ax.legend(fontsize=9, framealpha=0.4)
ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True)
ax.set_facecolor(C_BG)
fig.tight_layout()
save_fig(fig, "chart_mv_confidence.png")

# ════════════════════════════════════════════════════════════════════════════
# 12. FINAL SUMMARY
# ════════════════════════════════════════════════════════════════════════════
out("\n" + "═"*58)
out("  FINAL SUMMARY")
out("═"*58)
out(f"\n  Training rows      : {len(tdf):,}")
out(f"  Target classes     : {n_classes}")
out(f"  Random baseline    : {baseline*100:.1f}%")
out(f"\n               Top-1    Top-3    Top-5")
out(f"  XGBoost  :  {top1_acc*100:5.1f}%  {top3_acc*100:5.1f}%  {top5_acc*100:5.1f}%")
out(f"  Markov   :  {mc_top1_acc*100:5.1f}%  {mc_top3_acc*100:5.1f}%  {mc_top5_acc*100:5.1f}%")
out(f"\n  Agreement (both right) : {both_right/n*100:.1f}% of transitions")
out(f"  XGBoost-only correct   : {ml_only/n*100:.1f}%")
out(f"  Markov-only correct    : {mc_only/n*100:.1f}%")

with open("movement_model_report.txt","w") as f:
    f.write("\n".join(log))
out("\n  movement_model_report.txt saved.")
out("  predict_movement(region, month, day_night) ready to call.")