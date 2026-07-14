# """
# ========================================================
#   ElephantSense — Phase 1: Exploratory Data Analysis
#   Dataset: valparai_merged_cleaned.csv (or your file)
#   Columns: Elephant id, Date, Month, Year, Day/Night,
#            decidegla (lat), decideglo (lon), Estate, Status
# ========================================================
# """

# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import matplotlib.gridspec as gridspec
# import seaborn as sns
# from matplotlib.colors import LinearSegmentedColormap
# import warnings
# warnings.filterwarnings("ignore")

# # ── Aesthetic config ────────────────────────────────────────────────────────
# PALETTE = {
#     "conflict":  "#c0392b",
#     "movement":  "#c8832a",
#     "stay":      "#6b8c5e",
#     "night":     "#2c3e6b",
#     "day":       "#e6a94a",
#     "neutral":   "#5a5244",
#     "bg":        "#f5eedf",
#     "grid":      "#e0d8c8",
# }
# EVENT_COLORS   = {"Conflict": PALETTE["conflict"],
#                   "Movement": PALETTE["movement"],
#                   "Stay":     PALETTE["stay"]}
# DAYNIGHT_COLORS = {"Night": PALETTE["night"], "Day": PALETTE["day"]}

# plt.rcParams.update({
#     "figure.facecolor":  PALETTE["bg"],
#     "axes.facecolor":    PALETTE["bg"],
#     "axes.edgecolor":    PALETTE["neutral"],
#     "axes.labelcolor":   PALETTE["neutral"],
#     "xtick.color":       PALETTE["neutral"],
#     "ytick.color":       PALETTE["neutral"],
#     "text.color":        "#1a1209",
#     "grid.color":        PALETTE["grid"],
#     "grid.linestyle":    "--",
#     "grid.alpha":        0.6,
#     "font.family":       "serif",
#     "axes.spines.top":   False,
#     "axes.spines.right": False,
# })

# # ── 0. LOAD & VALIDATE ──────────────────────────────────────────────────────
# def load_data(path="valparai_cleaned.csv"):
#     df = pd.read_csv(path, parse_dates=["date"])

#     # Month name → number
#     MONTH_TO_NUM = {
#         "January": 1, "February": 2, "March": 3, "April": 4,
#         "May": 5, "June": 6, "July": 7, "August": 8,
#         "September": 9, "October": 10, "November": 11, "December": 12
#     }
#     df["month"] = df["month"].map(MONTH_TO_NUM)
#     df["year"]  = df["year"].astype(int)

#     # Standardise Status capitalisation (just in case)
#     df["status"] = df["status"].str.strip().str.title()

#     print("=" * 55)
#     print("  Dataset loaded successfully")
#     print("=" * 55)
#     print(f"  Rows          : {len(df):,}")
#     print(f"  Elephants     : {df['elephant_id'].nunique()}")
#     print(f"  Date range    : {df['date'].min().date()} → {df['date'].max().date()}")
#     print(f"  Estates       : {df['estate'].nunique()} unique")
#     print(f"  Status types  : {sorted(df['status'].dropna().unique())}")
#     print(f"  Null counts   :\n{df.isnull().sum()}")
#     print("=" * 55)
#     return df


# # ── 1. SUMMARY STATISTICS ───────────────────────────────────────────────────
# def summary_stats(df):
#     """Print key EDA statistics."""
#     print("\n── Event Type Distribution ──")
#     print(df["status"].value_counts(normalize=True).mul(100).round(1)
#           .to_string())

#     print("\n── Day/Night Split ──")
#     print(df["day_night"].value_counts(normalize=True).mul(100).round(1)
#           .to_string())

#     print("\n── Conflict Rate by Estate (Top 10) ──")
#     conflict_rate = (df.groupby("estate")["status"]
#                        .apply(lambda x: (x == "Conflict").mean() * 100)
#                        .round(1)
#                        .sort_values(ascending=False))
#     print(conflict_rate.head(10).to_string())

#     print("\n── Conflict Rate by Day/Night ──")
#     dn = (df.groupby("day_night")["status"]
#             .apply(lambda x: (x == "Conflict").mean() * 100)
#             .round(1))
#     print(dn.to_string())

#     print("\n── Sightings per Elephant (top 10) ──")
#     print(df["elephant_id"].value_counts().head(10).to_string())

#     return conflict_rate


# # ── 2. TEMPORAL PLOTS ───────────────────────────────────────────────────────
# def plot_temporal(df, save=True):
#     """4-panel temporal EDA figure."""
#     fig = plt.figure(figsize=(20, 14), facecolor=PALETTE["bg"])
#     fig.suptitle("Temporal Pattern Analysis — Elephant Events",
#                  fontsize=18, fontweight="bold", y=0.98, color="#1a1209")
#     gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.55, wspace=0.40)

#     month_names = ["Jan","Feb","Mar","Apr","May","Jun",
#                    "Jul","Aug","Sep","Oct","Nov","Dec"]

#     # ── 2a. Monthly conflict count ──
#     ax1 = fig.add_subplot(gs[0, 0])
#     conflict_monthly = (df[df["status"] == "Conflict"]
#                           .groupby("month").size()
#                           .reindex(range(1, 13), fill_value=0))
#     bars = ax1.bar(range(1, 13), conflict_monthly.values,
#                    color=PALETTE["conflict"], alpha=0.85, width=0.7,
#                    edgecolor="white", linewidth=0.5)
#     ax1.set_xticks(range(1, 13))
#     ax1.set_xticklabels(month_names, fontsize=9)
#     ax1.set_title("Conflict Events by Month", fontsize=12, fontweight="bold")
#     ax1.set_ylabel("Count")
#     ax1.yaxis.grid(True); ax1.set_axisbelow(True)
#     # Annotate peak
#     peak_m = conflict_monthly.idxmax()
#     ax1.bar(peak_m, conflict_monthly[peak_m],
#             color=PALETTE["conflict"], edgecolor="#7a1818", linewidth=1.5)
#     ax1.text(peak_m, conflict_monthly[peak_m] + 0.5,
#              f"Peak\n{month_names[peak_m-1]}",
#              ha="center", fontsize=8, color=PALETTE["conflict"])

#     # ── 2b. Year-over-year stacked bar ──
#     ax2 = fig.add_subplot(gs[0, 1])
#     yoy = (df.groupby(["year", "status"])
#              .size()
#              .unstack(fill_value=0))
#     # Ensure all statuses present
#     for s in ["Stay", "Movement", "Conflict"]:
#         if s not in yoy.columns:
#             yoy[s] = 0
#     yoy = yoy[["Stay", "Movement", "Conflict"]]
#     bottom_s = np.zeros(len(yoy))
#     bottom_m = yoy["Stay"].values
#     bottom_c = yoy["Stay"].values + yoy["Movement"].values
#     ax2.bar(yoy.index, yoy["Stay"],     color=PALETTE["stay"],
#             label="Stay",     alpha=0.9, edgecolor="white", linewidth=0.3)
#     ax2.bar(yoy.index, yoy["Movement"], bottom=bottom_m,
#             color=PALETTE["movement"], label="Movement", alpha=0.9,
#             edgecolor="white", linewidth=0.3)
#     ax2.bar(yoy.index, yoy["Conflict"], bottom=bottom_c,
#             color=PALETTE["conflict"], label="Conflict", alpha=0.9,
#             edgecolor="white", linewidth=0.3)
#     ax2.set_title("Year-over-Year Event Breakdown", fontsize=12, fontweight="bold")
#     ax2.set_ylabel("Count")
#     ax2.legend(fontsize=9, framealpha=0.3)
#     ax2.yaxis.grid(True); ax2.set_axisbelow(True)
#     ax2.set_xticks(yoy.index)
#     ax2.set_xticklabels(yoy.index, rotation=45, fontsize=9)

#     # ── 2c. Day/Night event proportions ──
#     ax3 = fig.add_subplot(gs[1, 0])
#     dn_cross = pd.crosstab(df["day_night"], df["status"], normalize="index") * 100
#     for s in ["Stay", "Movement", "Conflict"]:
#         if s not in dn_cross.columns:
#             dn_cross[s] = 0
#     dn_cross = dn_cross[["Stay", "Movement", "Conflict"]]
#     x = np.arange(len(dn_cross))
#     w = 0.25
#     for i, (col, color) in enumerate(zip(dn_cross.columns,
#                                           [PALETTE["stay"],
#                                            PALETTE["movement"],
#                                            PALETTE["conflict"]])):
#         ax3.bar(x + i*w, dn_cross[col], width=w, color=color,
#                 label=col, alpha=0.9, edgecolor="white", linewidth=0.3)
#     ax3.set_xticks(x + w)
#     ax3.set_xticklabels(dn_cross.index, fontsize=10)
#     ax3.set_title("Event Proportions: Day vs. Night", fontsize=12, fontweight="bold")
#     ax3.set_ylabel("% of sightings")
#     ax3.legend(fontsize=9, framealpha=0.3)
#     ax3.yaxis.grid(True); ax3.set_axisbelow(True)

#     # ── 2d. Monthly seasonal heatmap ──
#     ax4 = fig.add_subplot(gs[1, 1])
#     heat = (df.groupby(["year", "month"])["status"]
#               .apply(lambda x: (x == "Conflict").mean() * 100)
#               .unstack(fill_value=0))
#     heat.columns = [month_names[m-1] for m in heat.columns]
#     cmap = LinearSegmentedColormap.from_list(
#         "elephant", ["#f5eedf", "#e6a94a", "#c0392b"])
#     sns.heatmap(heat, ax=ax4, cmap=cmap, linewidths=0.4,
#                 linecolor=PALETTE["grid"], annot=True, fmt=".0f",
#                 annot_kws={"size": 7},
#                 cbar_kws={"label": "Conflict %", "shrink": 0.8})
#     ax4.set_title("Conflict Rate (%) — Year × Month Heatmap",
#                   fontsize=12, fontweight="bold")
#     ax4.set_xlabel("Month"); ax4.set_ylabel("Year")
#     ax4.tick_params(axis="x", rotation=45)

#     fig.subplots_adjust(top=0.92, bottom=0.08, left=0.06, right=0.96)
#     plt.savefig("eda_temporal.png", dpi=150, bbox_inches="tight",
#                 facecolor=PALETTE["bg"])
#     print("Saved → eda_temporal.png")
#     plt.show()


# # ── 3. SPATIAL PLOTS ────────────────────────────────────────────────────────
# def plot_spatial(df, save=True):
#     """Scatter map + region bar chart."""
#     fig, axes = plt.subplots(1, 2, figsize=(20, 9),
#                              facecolor=PALETTE["bg"],
#                              gridspec_kw={"width_ratios": [1.6, 1],
#                                           "wspace": 0.35})
#     fig.suptitle("Spatial Distribution — Elephant Sightings & Conflicts",
#                  fontsize=16, fontweight="bold", color="#1a1209", y=0.98)

#     # ── 3a. Geo scatter ──
#     ax = axes[0]
#     status_order = ["Stay", "Movement", "Conflict"]
#     zorder_map   = {"Stay": 1, "Movement": 2, "Conflict": 3}
#     size_map     = {"Stay": 12, "Movement": 16, "Conflict": 30}
#     alpha_map    = {"Stay": 0.35, "Movement": 0.5, "Conflict": 0.85}

#     for status in status_order:
#         sub = df[df["status"] == status]
#         ax.scatter(sub["longitude"], sub["latitude"],
#                    c=EVENT_COLORS.get(status, PALETTE["neutral"]),
#                    s=size_map[status], alpha=alpha_map[status],
#                    label=status, zorder=zorder_map[status],
#                    edgecolors="none")

#     # Estate labels at centroid
#     estate_centroids = df.groupby("estate")[["latitude", "longitude"]].mean()
#     for estate, row in estate_centroids.iterrows():
#         ax.text(row["longitude"], row["latitude"], estate,
#                 fontsize=7.5, ha="center", va="bottom",
#                 color="#1a1209", fontweight="bold",
#                 bbox=dict(boxstyle="round,pad=0.2", fc="white",
#                           alpha=0.6, ec="none"))

#     ax.set_title("Geo-scatter: All Sightings", fontsize=12, fontweight="bold")
#     ax.set_xlabel("Longitude (decideglo)")
#     ax.set_ylabel("Latitude (decidegla)")
#     ax.legend(title="Status", fontsize=9, title_fontsize=9, framealpha=0.4)
#     ax.grid(True, alpha=0.4)

#     # ── 3b. Conflict rate per estate (top 10) ──
#     ax2 = axes[1]
#     estate_stats_all = (df.groupby("estate")["status"]
#                           .apply(lambda x: (x == "Conflict").mean() * 100)
#                           .sort_values(ascending=False))
#     overall_mean = estate_stats_all.mean()
#     estate_stats = estate_stats_all.head(10).sort_values(ascending=True)
#     colors = [PALETTE["conflict"] if v > overall_mean
#               else PALETTE["neutral"] for v in estate_stats]
#     bars = ax2.barh(estate_stats.index, estate_stats.values,
#                     color=colors, alpha=0.85, edgecolor="white", height=0.6)
#     ax2.axvline(overall_mean, color=PALETTE["conflict"],
#                 linestyle="--", linewidth=1, alpha=0.7,
#                 label=f"Overall Mean: {overall_mean:.1f}%")
#     for bar, val in zip(bars, estate_stats.values):
#         ax2.text(val + 0.3, bar.get_y() + bar.get_height()/2,
#                  f"{val:.1f}%", va="center", fontsize=9)
#     ax2.set_title("Conflict Rate — Top 10 Estates", fontsize=12, fontweight="bold")
#     ax2.set_xlabel("Conflict %")
#     ax2.legend(fontsize=9, framealpha=0.3)
#     ax2.grid(axis="x", alpha=0.4); ax2.set_axisbelow(True)

#     fig.subplots_adjust(top=0.90, bottom=0.10, left=0.06, right=0.96)
#     plt.savefig("eda_spatial.png", dpi=150, bbox_inches="tight",
#                 facecolor=PALETTE["bg"])
#     print("Saved → eda_spatial.png")
#     plt.show()


# # ── 4. INDIVIDUAL ELEPHANT ANALYSIS ────────────────────────────────────────
# def plot_individual(df, top_n=8, save=True):
#     """Per-elephant sighting counts + conflict rate."""
#     fig, axes = plt.subplots(1, 2, figsize=(18, 8), facecolor=PALETTE["bg"],
#                              gridspec_kw={"wspace": 0.35})
#     fig.suptitle("Per-Elephant Analysis", fontsize=16,
#                  fontweight="bold", color="#1a1209", y=0.98)

#     # ── 4a. Top elephants by sightings ──
#     ax1 = axes[0]
#     top = df["elephant_id"].value_counts().head(top_n)
#     ax1.bar(top.index.astype(str), top.values,
#             color=PALETTE["movement"], alpha=0.85,
#             edgecolor="white", linewidth=0.5)
#     ax1.set_title(f"Top {top_n} Elephants by Sightings", fontsize=12,
#                   fontweight="bold")
#     ax1.set_xlabel("Elephant ID")
#     ax1.set_ylabel("Count")
#     ax1.tick_params(axis="x", rotation=45)
#     ax1.yaxis.grid(True); ax1.set_axisbelow(True)

#     # ── 4b. Per-elephant conflict rate (top 15) ──
#     ax2 = axes[1]
#     eleph_conflict = (df.groupby("elephant_id")["status"]
#                         .apply(lambda x: (x == "Conflict").mean() * 100)
#                         .sort_values(ascending=False)
#                         .head(15))
#     colors = [PALETTE["conflict"] if v > eleph_conflict.mean()
#               else PALETTE["neutral"] for v in eleph_conflict]
#     ax2.bar(eleph_conflict.index.astype(str), eleph_conflict.values,
#             color=colors, alpha=0.85, edgecolor="white", linewidth=0.5)
#     ax2.axhline(eleph_conflict.mean(), color="#c8832a",
#                 linestyle="--", linewidth=1,
#                 label=f"Mean: {eleph_conflict.mean():.1f}%")
#     ax2.set_title("Conflict Rate by Elephant ID (Top 15)", fontsize=12,
#                   fontweight="bold")
#     ax2.set_xlabel("Elephant ID")
#     ax2.set_ylabel("Conflict %")
#     ax2.tick_params(axis="x", rotation=45)
#     ax2.legend(fontsize=9, framealpha=0.3)
#     ax2.yaxis.grid(True); ax2.set_axisbelow(True)

#     fig.subplots_adjust(top=0.90, bottom=0.15, left=0.08, right=0.96)
#     plt.savefig("eda_individual.png", dpi=150, bbox_inches="tight",
#                 facecolor=PALETTE["bg"])
#     print("Saved → eda_individual.png")
#     plt.show()


# # ── 5. STATUS DISTRIBUTION OVERVIEW ────────────────────────────────────────
# def plot_status_overview(df, save=True):
#     """Donut + estate × status heatmap."""
#     fig, axes = plt.subplots(1, 2, figsize=(18, 8), facecolor=PALETTE["bg"],
#                              gridspec_kw={"wspace": 0.35})
#     fig.suptitle("Event Status Overview", fontsize=16,
#                  fontweight="bold", color="#1a1209", y=0.98)

#     # ── 5a. Donut chart ──
#     ax1 = axes[0]
#     counts = df["status"].value_counts()
#     ordered = counts.reindex(["Stay", "Movement", "Conflict"],
#                               fill_value=0)
#     colors  = [EVENT_COLORS.get(s, PALETTE["neutral"]) for s in ordered.index]
#     wedges, texts, autotexts = ax1.pie(
#         ordered.values, labels=ordered.index, autopct="%1.1f%%",
#         colors=colors, startangle=90,
#         wedgeprops={"width": 0.5, "edgecolor": PALETTE["bg"], "linewidth": 2},
#         pctdistance=0.75,
#         textprops={"fontsize": 11})
#     for at in autotexts:
#         at.set_color("white"); at.set_fontweight("bold"); at.set_fontsize(10)
#     ax1.set_title("Event Type Distribution", fontsize=12, fontweight="bold")

#     # ── 5b. Estate × Status heatmap (top 10 by conflict %) ──
#     ax2 = axes[1]
#     cross = pd.crosstab(df["estate"], df["status"], normalize="index") * 100
#     for s in ["Stay", "Movement", "Conflict"]:
#         if s not in cross.columns:
#             cross[s] = 0
#     cross = cross[["Stay", "Movement", "Conflict"]]
#     # Keep only top 10 estates by conflict rate
#     top_estates = cross["Conflict"].sort_values(ascending=False).head(10).index
#     cross = cross.loc[top_estates]
#     cmap = LinearSegmentedColormap.from_list(
#         "warm", ["#f5eedf", "#c8832a", "#c0392b"])
#     sns.heatmap(cross, ax=ax2, cmap=cmap, annot=True, fmt=".1f",
#                 linewidths=0.5, linecolor=PALETTE["grid"],
#                 cbar_kws={"label": "% of estate events", "shrink": 0.8},
#                 annot_kws={"size": 9})
#     ax2.set_title("Event Mix — Top 10 Estates by Conflict (%)", fontsize=12, fontweight="bold")
#     ax2.set_xlabel("Status"); ax2.set_ylabel("Estate")
#     ax2.tick_params(axis="x", rotation=0)

#     fig.subplots_adjust(top=0.90, bottom=0.10, left=0.08, right=0.96)
#     plt.savefig("eda_status_overview.png", dpi=150, bbox_inches="tight",
#                 facecolor=PALETTE["bg"])
#     print("Saved → eda_status_overview.png")
#     plt.show()


# # ── 6. FEATURE ENGINEERING (for Phase 3 ML) ────────────────────────────────
# def engineer_features(df):
#     """Add derived columns useful for ML later."""
#     from math import radians, sin, cos, sqrt, atan2

#     df = df.sort_values(["elephant_id", "date"]).copy()

#     # Cyclic month & binary day/night
#     df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
#     df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
#     df["is_night"]  = (df["day_night"].str.lower() == "night").astype(int)

#     # Haversine displacement (km) from previous sighting per elephant
#     def haversine(lat1, lon1, lat2, lon2):
#         R = 6371
#         dlat = radians(lat2 - lat1); dlon = radians(lon2 - lon1)
#         a = sin(dlat/2)**2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon/2)**2
#         return R * 2 * atan2(sqrt(a), sqrt(1 - a))

#     df["prev_lat"] = df.groupby("elephant_id")["latitude"].shift(1)
#     df["prev_lon"] = df.groupby("elephant_id")["longitude"].shift(1)
#     df["dist_km"]  = df.apply(
#         lambda r: haversine(r.prev_lat, r.prev_lon, r.latitude, r.longitude)
#         if pd.notna(r.prev_lat) else 0.0, axis=1)
#     df.drop(columns=["prev_lat", "prev_lon"], inplace=True)

#     # Season label
#     df["season"] = pd.cut(
#         df["month"],
#         bins=[0, 2, 5, 8, 11, 12],
#         labels=["Winter", "DrySeason", "Monsoon", "PostMonsoon", "Winter"],
#         ordered=False)

#     # Rolling 30-sighting conflict density per elephant
#     df["is_conflict"] = (df["status"] == "Conflict").astype(int)
#     df["rolling_conflict_30"] = (
#         df.groupby("elephant_id")["is_conflict"]
#           .transform(lambda x: x.rolling(30, min_periods=1).mean() * 100))

#     print("\nEngineered features added:")
#     new_cols = ["month_sin", "month_cos", "is_night", "dist_km",
#                 "season", "is_conflict", "rolling_conflict_30"]
#     print(df[new_cols].describe().round(2))
#     return df


# # ── 7. CORRELATION HEATMAP ──────────────────────────────────────────────────
# def plot_correlation(df, save=True):
#     """Correlation heatmap of numeric features."""
#     num_cols = df.select_dtypes(include=np.number).columns.tolist()
#     # Drop redundant
#     drop = [c for c in ["is_conflict"] if c in num_cols]
#     num_cols = [c for c in num_cols if c not in drop]

#     corr = df[num_cols].corr()

#     fig, ax = plt.subplots(figsize=(10, 8), facecolor=PALETTE["bg"])
#     cmap = sns.diverging_palette(30, 220, s=80, l=55, as_cmap=True)
#     mask = np.triu(np.ones_like(corr, dtype=bool))
#     sns.heatmap(corr, ax=ax, mask=mask, cmap=cmap, center=0,
#                 annot=True, fmt=".2f", linewidths=0.4,
#                 linecolor=PALETTE["grid"],
#                 annot_kws={"size": 8},
#                 cbar_kws={"shrink": 0.8})
#     ax.set_title("Correlation Heatmap — Numeric Features",
#                  fontsize=13, fontweight="bold")
#     plt.tight_layout()
#     plt.savefig("eda_correlation.png", dpi=150, bbox_inches="tight",
#                 facecolor=PALETTE["bg"])
#     print("Saved → eda_correlation.png")
#     plt.show()


# # ── MAIN RUNNER ─────────────────────────────────────────────────────────────
# def run_full_eda(path="valparai_merged_cleaned.csv"):
#     print("\n🐘  ElephantSense — Full EDA Pipeline\n")

#     # 1. Load
#     df = load_data(path)

#     # 2. Stats
#     summary_stats(df)

#     # 3. Plots
#     plot_temporal(df)
#     plot_spatial(df)
#     plot_individual(df)
#     plot_status_overview(df)

#     # 4. Feature engineering
#     df_feat = engineer_features(df)

#     # 5. Correlation (after feature engineering)
#     plot_correlation(df_feat)

#     # 6. Save enriched dataset
#     df_feat.to_csv("elephant_eda_features.csv", index=False)
#     print("\nEnriched dataset saved → elephant_eda_features.csv")
#     print("EDA complete. Outputs: 5 PNG plots + 1 feature CSV.")
#     return df_feat


# # ── ENTRY POINT ─────────────────────────────────────────────────────────────
# if __name__ == "__main__":
#     import sys
#     csv_path = sys.argv[1] if len(sys.argv) > 1 else "valparai_merged_cleaned.csv"
#     df_final = run_full_eda(csv_path)

# ========================================================
# ElephantSense — Clean Executive EDA Dashboard (Improved)
# Redesigned based on cleaner storytelling + decision focus
# ========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# --------------------------------------------------------
# THEME
# --------------------------------------------------------
PALETTE = {
    "conflict": "#d64b3b",
    "movement": "#d79a33",
    "stay": "#5f8d4e",
    "night": "#283d63",
    "day": "#e6a94a",
    "text": "#222222",
    "grid": "#dddddd",
    "bg": "white"
}

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#cccccc",
    "axes.labelcolor": PALETTE["text"],
    "xtick.color": PALETTE["text"],
    "ytick.color": PALETTE["text"],
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False
})

# --------------------------------------------------------
# LOAD DATA
# --------------------------------------------------------
def load_data(path="valparai_merged_cleaned.csv"):
    df = pd.read_csv(path, parse_dates=["date"])

    month_map = {
        "January":1,"February":2,"March":3,"April":4,
        "May":5,"June":6,"July":7,"August":8,
        "September":9,"October":10,"November":11,"December":12
    }

    df["month"] = df["month"].map(month_map)
    df["status"] = df["status"].str.title().str.strip()
    df["day_night"] = df["day_night"].str.title().str.strip()

    return df


# --------------------------------------------------------
# KPI SUMMARY
# --------------------------------------------------------
def print_summary(df):
    total = len(df)
    conflict = (df["status"]=="Conflict").sum()
    conflict_rate = conflict/total*100

    night_conflict = df[df["status"]=="Conflict"]["day_night"].value_counts(normalize=True).get("Night",0)*100

    peak_month = df[df["status"]=="Conflict"]["month"].value_counts().idxmax()

    top_estate = (
        df.groupby("estate")["status"]
        .apply(lambda x:(x=="Conflict").mean()*100)
        .sort_values(ascending=False)
        .index[0]
    )

    print("="*50)
    print("ELEPHANTSENSE DASHBOARD SUMMARY")
    print("="*50)
    print("Total Events:", total)
    print("Conflict Events:", conflict)
    print("Conflict Rate: %.2f%%" % conflict_rate)
    print("Night Conflicts: %.2f%%" % night_conflict)
    print("Peak Conflict Month:", peak_month)
    print("Top Risk Estate:", top_estate)
    print("="*50)


# --------------------------------------------------------
# EXECUTIVE DASHBOARD
# --------------------------------------------------------
def executive_dashboard(df):

    fig = plt.figure(figsize=(20,12))
    gs = fig.add_gridspec(2,2,hspace=0.35,wspace=0.25)

    fig.suptitle(
        "ElephantSense — Conflict Monitoring Dashboard",
        fontsize=20,
        fontweight="bold"
    )

    # ----------------------------------------------------
    # 1. Monthly Conflict Trend
    # ----------------------------------------------------
    ax1 = fig.add_subplot(gs[0,0])

    monthly = (
        df[df["status"]=="Conflict"]
        .groupby("month")
        .size()
        .reindex(range(1,13),fill_value=0)
    )

    rolling = monthly.rolling(3,min_periods=1).mean()

    ax1.plot(monthly.index, monthly.values,
             marker="o",
             linewidth=2,
             color=PALETTE["conflict"],
             label="Monthly")

    ax1.plot(rolling.index, rolling.values,
             linestyle="--",
             linewidth=2,
             color="black",
             label="3-Month Avg")

    ax1.set_title("Conflict Trend by Month")
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Count")
    ax1.grid(True, alpha=0.3)
    ax1.legend()


    # ----------------------------------------------------
    # 2. Top Estates by Conflict Count
    # ----------------------------------------------------
    ax2 = fig.add_subplot(gs[0,1])

    estate_counts = (
        df[df["status"]=="Conflict"]["estate"]
        .value_counts()
        .head(10)
        .sort_values()
    )

    ax2.barh(
        estate_counts.index,
        estate_counts.values,
        color=PALETTE["conflict"]
    )

    ax2.set_title("Top 10 Estates by Conflict Count")
    ax2.set_xlabel("Conflict Events")


    # ----------------------------------------------------
    # 3. Day vs Night Event Mix
    # ----------------------------------------------------
    ax3 = fig.add_subplot(gs[1,0])

    dn = pd.crosstab(df["day_night"], df["status"], normalize="index")*100

    for col in ["Stay","Movement","Conflict"]:
        if col not in dn.columns:
            dn[col]=0

    dn = dn[["Stay","Movement","Conflict"]]

    bottom = np.zeros(len(dn))

    for col,color in zip(
        ["Stay","Movement","Conflict"],
        [PALETTE["stay"],PALETTE["movement"],PALETTE["conflict"]]
    ):
        ax3.bar(
            dn.index,
            dn[col],
            bottom=bottom,
            label=col,
            color=color
        )
        bottom += dn[col].values

    ax3.set_title("Day vs Night Event Mix")
    ax3.set_ylabel("%")
    ax3.legend()


    # ----------------------------------------------------
    # 4. Status Distribution Donut
    # ----------------------------------------------------
    ax4 = fig.add_subplot(gs[1,1])

    status_counts = df["status"].value_counts()

    labels = ["Stay","Movement","Conflict"]
    values = [status_counts.get(x,0) for x in labels]

    colors = [
        PALETTE["stay"],
        PALETTE["movement"],
        PALETTE["conflict"]
    ]

    wedges, texts, autotexts = ax4.pie(
        values,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90,
        colors=colors,
        wedgeprops=dict(width=0.45, edgecolor="white")
    )

    ax4.set_title("Overall Event Distribution")

    plt.tight_layout()
    plt.savefig("clean_dashboard.png", dpi=200)
    plt.show()


    # ----------------------------------------------------
    # 2. Top Estates by Conflict Count
    # ----------------------------------------------------
    ax2 = fig.add_subplot(gs[0,1])

    estate_counts = (
        df[df["status"]=="Conflict"]["estate"]
        .value_counts()
        .head(10)
        .sort_values()
    )

    ax2.barh(
        estate_counts.index,
        estate_counts.values,
        color=PALETTE["conflict"]
    )

    ax2.set_title("Top 10 Estates by Conflict Count")
    ax2.set_xlabel("Conflict Events")


    # ----------------------------------------------------
    # 3. Day vs Night
    # ----------------------------------------------------
    ax3 = fig.add_subplot(gs[1,0])

    dn = pd.crosstab(df["day_night"], df["status"], normalize="index")*100

    for col in ["Stay","Movement","Conflict"]:
        if col not in dn.columns:
            dn[col]=0

    dn = dn[["Stay","Movement","Conflict"]]

    bottom = np.zeros(len(dn))

    for col,color in zip(
        ["Stay","Movement","Conflict"],
        [PALETTE["stay"],PALETTE["movement"],PALETTE["conflict"]]
    ):
        ax3.bar(
            dn.index,
            dn[col],
            bottom=bottom,
            label=col,
            color=color
        )
        bottom += dn[col].values

    ax3.set_title("Day vs Night Event Mix")
    ax3.set_ylabel("%")
    ax3.legend()


    # ----------------------------------------------------
    # 4. Estate Risk Matrix
    # ----------------------------------------------------
    ax4 = fig.add_subplot(gs[1,1])

    estate = df.groupby("estate").agg(
        total_events=("status","count"),
        conflict_rate=("status",lambda x:(x=="Conflict").mean()*100)
    )

    estate = estate[estate["total_events"]>=10]

    sns.scatterplot(
        data=estate,
        x="total_events",
        y="conflict_rate",
        s=120,
        color=PALETTE["conflict"],
        ax=ax4
    )

    for i,row in estate.nlargest(10,"conflict_rate").iterrows():
        ax4.text(
            row["total_events"]+1,
            row["conflict_rate"],
            i,
            fontsize=8
        )

    ax4.set_title("Estate Risk Matrix")
    ax4.set_xlabel("Total Events")
    ax4.set_ylabel("Conflict %")
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("clean_dashboard.png", dpi=200)
    plt.show()


# --------------------------------------------------------
# HOTSPOT MAP (NO LABEL CLUTTER)
# --------------------------------------------------------
def hotspot_map(df):

    plt.figure(figsize=(12,8))

    conflict = df[df["status"]=="Conflict"]

    plt.hexbin(
        conflict["longitude"],
        conflict["latitude"],
        gridsize=25,
        cmap="Reds",
        mincnt=1
    )

    plt.colorbar(label="Conflict Density")

    plt.title("Conflict Hotspot Map")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")

    plt.tight_layout()
    plt.savefig("hotspot_map.png", dpi=200)
    plt.show()


# --------------------------------------------------------
# ELEPHANT ANALYSIS CLEANED
# --------------------------------------------------------
def elephant_dashboard(df):

    known = df[df["elephant_id"].str.lower()!="unknown"]

    stats = known.groupby("elephant_id").agg(
        sightings=("status","count"),
        conflict_rate=("status",lambda x:(x=="Conflict").mean()*100)
    )

    stats = stats[stats["sightings"]>=10]
    stats = stats.sort_values("conflict_rate",ascending=False).head(15)

    plt.figure(figsize=(14,7))

    sns.barplot(
        data=stats.reset_index(),
        y="elephant_id",
        x="conflict_rate",
        color=PALETTE["conflict"]
    )

    plt.title("Repeat Conflict Elephants")
    plt.xlabel("Conflict %")
    plt.ylabel("Elephant ID")

    plt.tight_layout()
    plt.savefig("repeat_elephants.png", dpi=200)
    plt.show()


# --------------------------------------------------------
# MAIN
# --------------------------------------------------------
def run(path="valparai_cleaned.csv"):

    df = load_data(path)

    print_summary(df)

    executive_dashboard(df)

    hotspot_map(df)

    elephant_dashboard(df)

    print("Saved:")
    print("clean_dashboard.png")
    print("hotspot_map.png")
    print("repeat_elephants.png")


# --------------------------------------------------------
if __name__ == "__main__":
    run()