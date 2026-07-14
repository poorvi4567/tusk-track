"""
========================================================
  ElephantSense — EDA Charts + Metadata
  Input : valparai_cleaned.csv
  Output: 7 PNG charts + metadata printed to console
========================================================
  Charts:
    1. Top 10 estates by conflict count
    2. Conflict by time of day (day vs night)
    3. Month-wise breakdown (conflict / movement / stay)
    4. Herds causing most conflicts  ← after Monica consolidation
    5. Year-wise conflict cases
    6. Estate conflict rate vs sighting volume
    7. Monica Herd consolidated conflict comparison

  Run:
    python elephant_eda_charts.py [path/to/valparai_cleaned.csv]
"""

import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import warnings
warnings.filterwarnings("ignore")

# ── Input ────────────────────────────────────────────────────────────────────
INPUT = sys.argv[1] if len(sys.argv) > 1 else "valparai_cleaned.csv"
df_raw = pd.read_csv(INPUT, parse_dates=["date"])

# ── Palette ──────────────────────────────────────────────────────────────────
C_CONFLICT  = "#A32D2D"
C_CONFLICT2 = "#E24B4A"
C_CONFLICT3 = "#F09595"
C_MOVEMENT  = "#185FA5"
C_STAY      = "#3B6D11"
C_NIGHT     = "#2c3e6b"
C_DAY       = "#e6a94a"
C_NEUTRAL   = "#888780"
C_BG        = "#F5F3EF"
C_GRID      = "#E0D8C8"
C_TEXT      = "#1a1209"
C_MUTED     = "#6b5a42"

plt.rcParams.update({
    "figure.facecolor":   C_BG,
    "axes.facecolor":     C_BG,
    "axes.edgecolor":     C_NEUTRAL,
    "axes.labelcolor":    C_MUTED,
    "xtick.color":        C_MUTED,
    "ytick.color":        C_MUTED,
    "text.color":         C_TEXT,
    "grid.color":         C_GRID,
    "grid.linestyle":     "--",
    "grid.alpha":         0.7,
    "font.family":        "serif",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.spines.left":   False,
    "axes.titlesize":     13,
    "axes.titleweight":   "bold",
    "axes.titlepad":      12,
})


# ════════════════════════════════════════════════════════════════════════════
# STEP 1 — MONICA HERD CONSOLIDATION
# Merge "Monica Herd", "Monica Herd 5", "Monica Herd 6", "Monica Herd 7"
# into a single "Monica Herd" label.
# Also fix the typo: "Monica Haerd 8" → "Monica Herd 8"
# ════════════════════════════════════════════════════════════════════════════
MONICA_CONSOLIDATE = {
    "Monica Herd 5": "Monica Herd",
    "Monica Herd 6": "Monica Herd",
    "Monica Herd 7": "Monica Herd",
    # typo fix
    "Monica Haerd 8": "Monica Herd 8",
}

df = df_raw.copy()
df["elephant_id"] = df["elephant_id"].replace(MONICA_CONSOLIDATE)

# ── log what changed ─────────────────────────────────────────────────────────
changed = sum(df_raw["elephant_id"].isin(MONICA_CONSOLIDATE.keys()))
print(f"[CONSOLIDATION] {changed} rows reassigned:")
for orig, new in MONICA_CONSOLIDATE.items():
    n = (df_raw["elephant_id"] == orig).sum()
    if n:
        print(f"  '{orig}' ({n} rows) → '{new}'")

# ════════════════════════════════════════════════════════════════════════════
# STEP 2 — METADATA LOG
# ════════════════════════════════════════════════════════════════════════════
conflicts   = df[df["status"] == "Conflict"]
movements   = df[df["status"] == "Movement"]
stays       = df[df["status"] == "Stay"]
named       = df[df["elephant_id"] != "Unknown"]

print("\n" + "═" * 52)
print("  DATASET METADATA")
print("═" * 52)
print(f"  Total rows            : {len(df):,}")
print(f"  Date range            : {df['date'].min().date()} → {df['date'].max().date()}")
print(f"  Years covered         : {df['year'].nunique()} ({df['year'].min()}–{df['year'].max()})")
print()
print(f"  ── Events ────────────────────────────────")
print(f"  Conflict events       : {len(conflicts):,}  ({len(conflicts)/len(df)*100:.1f}%)")
print(f"  Movement events       : {len(movements):,}  ({len(movements)/len(df)*100:.1f}%)")
print(f"  Stay events           : {len(stays):,}  ({len(stays)/len(df)*100:.1f}%)")
print()
print(f"  ── Herds ─────────────────────────────────")
print(f"  Total unique herds    : {df['elephant_id'].nunique():,}")
print(f"  Named herds           : {named['elephant_id'].nunique():,}")
print(f"  Unknown rows          : {(df['elephant_id']=='Unknown').sum():,}")
print()
print(f"  ── Estates ───────────────────────────────")
print(f"  Unique estates        : {df['estate'].nunique():,}")
print(f"  Estates with conflicts: {conflicts['estate'].nunique():,}")
print(f"  Highest conflict rate : {(conflicts['estate'].value_counts().idxmax())} "
      f"({conflicts['estate'].value_counts().max()} events)")
print()
print(f"  ── Time of day ───────────────────────────")
print(f"  Night conflicts       : {(conflicts['day_night']=='Night').sum():,} "
      f"({(conflicts['day_night']=='Night').mean()*100:.1f}%)")
print(f"  Day conflicts         : {(conflicts['day_night']=='Day').sum():,} "
      f"({(conflicts['day_night']=='Day').mean()*100:.1f}%)")
print()
print(f"  ── Post-consolidation Monica ─────────────")
monica_total = df[df["elephant_id"].str.contains("Monica", case=False, na=False)]
print(f"  Monica Herd (merged)  : {(df['elephant_id']=='Monica Herd').sum():,} rows, "
      f"{(conflicts[conflicts['elephant_id']=='Monica Herd'].shape[0])} conflicts")
print(f"  All Monica variants   : {monica_total['elephant_id'].nunique()} unique labels remain")
print("═" * 52 + "\n")


# ════════════════════════════════════════════════════════════════════════════
# SHARED HELPERS
# ════════════════════════════════════════════════════════════════════════════
def annotate_bars_h(ax, bars, fmt="{:.0f}", pad=2, fontsize=10):
    """Value labels on horizontal bars."""
    for bar in bars:
        w = bar.get_width()
        ax.text(w + pad, bar.get_y() + bar.get_height() / 2,
                fmt.format(w), va="center", ha="left",
                fontsize=fontsize, color=C_MUTED)

def annotate_bars_v(ax, bars, fmt="{:.0f}", pad=1, fontsize=10):
    """Value labels on vertical bars."""
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + pad,
                fmt.format(h), va="bottom", ha="center",
                fontsize=fontsize, color=C_MUTED)

def save(fig, name):
    fig.savefig(name, dpi=150, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)
    print(f"  Saved → {name}")


# ════════════════════════════════════════════════════════════════════════════
# CHART 1 — Top 10 estates by conflict count
# ════════════════════════════════════════════════════════════════════════════
print("Generating charts...")

estate_conflicts = conflicts["estate"].value_counts().head(10).sort_values()

# Color gradient: darker = more conflicts
n = len(estate_conflicts)
bar_colors = [C_CONFLICT3, C_CONFLICT3, C_CONFLICT2, C_CONFLICT2,
              C_CONFLICT2, C_CONFLICT2, C_CONFLICT, C_CONFLICT,
              "#791F1F", "#501313"][:n]

fig, ax = plt.subplots(figsize=(9, 5.5), facecolor=C_BG)
bars = ax.barh(estate_conflicts.index, estate_conflicts.values,
               color=bar_colors, height=0.65, zorder=2)
ax.xaxis.grid(True, zorder=0)
ax.set_axisbelow(True)
ax.set_xlabel("Number of conflict events")
ax.set_title("Top 10 estates by conflict count")
annotate_bars_h(ax, bars, pad=0.4)
ax.set_xlim(0, estate_conflicts.max() * 1.18)
ax.spines["bottom"].set_visible(True)
fig.tight_layout()
save(fig, "chart1_top10_estates_conflict.png")


# ════════════════════════════════════════════════════════════════════════════
# CHART 2 — Conflict by time of day (donut + bar side by side)
# ════════════════════════════════════════════════════════════════════════════
dn_counts = conflicts["day_night"].value_counts()
night_n = dn_counts.get("Night", 0)
day_n   = dn_counts.get("Day", 0)
total   = night_n + day_n

fig, (ax_donut, ax_bar) = plt.subplots(1, 2, figsize=(9, 4.5),
                                        facecolor=C_BG,
                                        gridspec_kw={"width_ratios": [1, 1.4]})
fig.suptitle("Conflict by time of day", fontsize=13, fontweight="bold", y=1.01)

# Donut
wedge_colors = [C_NIGHT, C_DAY]
wedges, texts, autotexts = ax_donut.pie(
    [night_n, day_n], labels=["Night", "Day"],
    colors=wedge_colors, autopct="%1.1f%%",
    startangle=90,
    wedgeprops={"width": 0.52, "edgecolor": C_BG, "linewidth": 2},
    pctdistance=0.75,
    textprops={"fontsize": 11},
)
for at in autotexts:
    at.set_color("white"); at.set_fontweight("bold"); at.set_fontsize(10)
ax_donut.set_facecolor(C_BG)

# Bar breakdown with rate
ax_bar.bar(["Night", "Day"], [night_n, day_n],
           color=[C_NIGHT, C_DAY], width=0.45, zorder=2)
ax_bar.yaxis.grid(True, zorder=0); ax_bar.set_axisbelow(True)
ax_bar.set_ylabel("Conflict events")
ax_bar.text(0, night_n + 2, f"{night_n}\n({night_n/total*100:.1f}%)",
            ha="center", fontsize=10, color=C_MUTED)
ax_bar.text(1, day_n + 2, f"{day_n}\n({day_n/total*100:.1f}%)",
            ha="center", fontsize=10, color=C_MUTED)
ax_bar.set_ylim(0, night_n * 1.25)
ax_bar.spines["bottom"].set_visible(True)
ax_bar.set_facecolor(C_BG)

fig.tight_layout()
save(fig, "chart2_day_night_conflict.png")


# ════════════════════════════════════════════════════════════════════════════
# CHART 3 — Month-wise breakdown (conflict / movement / stay)
# ════════════════════════════════════════════════════════════════════════════
MONTH_ORDER = ["January","February","March","April","May","June",
               "July","August","September","October","November","December"]
MONTH_SHORT = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]

monthly = df.groupby(["month","status"]).size().unstack(fill_value=0)
monthly = monthly.reindex(MONTH_ORDER).fillna(0)
for col in ["Conflict", "Movement", "Stay"]:
    if col not in monthly.columns:
        monthly[col] = 0

x = np.arange(len(MONTH_ORDER))
w = 0.26

fig, ax = plt.subplots(figsize=(12, 5), facecolor=C_BG)
b1 = ax.bar(x - w, monthly["Conflict"], width=w, color=C_CONFLICT,
            label="Conflict", zorder=2)
b2 = ax.bar(x,      monthly["Movement"], width=w, color=C_MOVEMENT,
            label="Movement", zorder=2)
b3 = ax.bar(x + w,  monthly["Stay"],     width=w, color=C_STAY,
            label="Stay", zorder=2)

ax.set_xticks(x); ax.set_xticklabels(MONTH_SHORT)
ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True)
ax.set_ylabel("Number of events")
ax.set_title("Month-wise breakdown — conflict, movement and stay")
ax.legend(framealpha=0.4, fontsize=10)
ax.spines["bottom"].set_visible(True)
ax.set_facecolor(C_BG)

# Annotate only Conflict bars (the small ones worth reading)
for bar in b1:
    h = bar.get_height()
    if h > 0:
        ax.text(bar.get_x() + bar.get_width() / 2, h + 3,
                str(int(h)), ha="center", va="bottom",
                fontsize=7.5, color=C_CONFLICT)

fig.tight_layout()
save(fig, "chart3_monthly_breakdown.png")


# ════════════════════════════════════════════════════════════════════════════
# CHART 4 — Herds causing most conflicts (post-consolidation, top 12)
# ════════════════════════════════════════════════════════════════════════════
herd_conf = (
    conflicts[conflicts["elephant_id"] != "Unknown"]["elephant_id"]
    .value_counts()
    .head(12)
    .sort_values()
)

n = len(herd_conf)
bar_colors_h = []
for v in herd_conf.values:
    if v >= 40:   bar_colors_h.append("#501313")
    elif v >= 25: bar_colors_h.append("#791F1F")
    elif v >= 15: bar_colors_h.append(C_CONFLICT)
    elif v >= 10: bar_colors_h.append(C_CONFLICT2)
    else:         bar_colors_h.append(C_CONFLICT3)

fig, ax = plt.subplots(figsize=(9, 6), facecolor=C_BG)
bars = ax.barh(herd_conf.index, herd_conf.values,
               color=bar_colors_h, height=0.65, zorder=2)
ax.xaxis.grid(True, zorder=0); ax.set_axisbelow(True)
ax.set_xlabel("Number of conflict events")
ax.set_title("Herds causing most conflicts (named herds, post-consolidation)")
annotate_bars_h(ax, bars, pad=0.3, fontsize=9.5)
ax.set_xlim(0, herd_conf.max() * 1.2)
ax.spines["bottom"].set_visible(True)
ax.set_facecolor(C_BG)

# Note the consolidated herds
ax.annotate("Monica Herd 5, 6, 7\nmerged into 'Monica Herd'",
            xy=(herd_conf["Monica Herd"], herd_conf.index.get_loc("Monica Herd")),
            xytext=(herd_conf.max() * 0.6, herd_conf.index.get_loc("Monica Herd") - 1.8),
            arrowprops=dict(arrowstyle="->", color=C_MUTED, lw=0.8),
            fontsize=8.5, color=C_MUTED,
            bbox=dict(boxstyle="round,pad=0.3", fc=C_BG, ec=C_NEUTRAL, lw=0.5))

fig.tight_layout()
save(fig, "chart4_herd_conflicts.png")


# ════════════════════════════════════════════════════════════════════════════
# CHART 5 — Year-wise conflict cases
# ════════════════════════════════════════════════════════════════════════════
yearly = conflicts["year"].value_counts().sort_index()

bar_colors_y = []
for v in yearly.values:
    if v >= 100:  bar_colors_y.append("#501313")
    elif v >= 60: bar_colors_y.append(C_CONFLICT)
    elif v >= 30: bar_colors_y.append(C_CONFLICT2)
    else:         bar_colors_y.append(C_CONFLICT3)

fig, ax = plt.subplots(figsize=(9, 4.5), facecolor=C_BG)
bars = ax.bar(yearly.index.astype(str), yearly.values,
              color=bar_colors_y, width=0.6, zorder=2)
ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True)
ax.set_xlabel("Year")
ax.set_ylabel("Conflict events")
ax.set_title("Year-wise conflict cases")
annotate_bars_v(ax, bars, fontsize=10)

# 2020 annotation (COVID dip)
idx_2020 = list(yearly.index).index(2020)
ax.annotate("COVID lockdown\n↓ fewer encounters",
            xy=(idx_2020, yearly[2020]),
            xytext=(idx_2020 + 1.2, yearly[2020] + 18),
            arrowprops=dict(arrowstyle="->", color=C_MUTED, lw=0.8),
            fontsize=8.5, color=C_MUTED,
            bbox=dict(boxstyle="round,pad=0.3", fc=C_BG, ec=C_NEUTRAL, lw=0.5))

ax.set_ylim(0, yearly.max() * 1.25)
ax.spines["bottom"].set_visible(True)
ax.set_facecolor(C_BG)
fig.tight_layout()
save(fig, "chart5_yearly_conflicts.png")


# ════════════════════════════════════════════════════════════════════════════
# CHART 6 — Estate conflict rate vs sighting volume (bubble chart)
# ════════════════════════════════════════════════════════════════════════════
estate_stats = df.groupby("estate").agg(
    total=("status", "count"),
    conflict_count=("status", lambda x: (x == "Conflict").sum()),
).assign(conflict_rate=lambda x: x["conflict_count"] / x["total"] * 100)

# Only estates with ≥10 sightings for meaningful rates
estate_stats = estate_stats[estate_stats["total"] >= 10].copy()

# Quadrant labels
q_median_vol  = estate_stats["total"].median()
q_median_rate = estate_stats["conflict_rate"].median()

fig, ax = plt.subplots(figsize=(10, 6.5), facecolor=C_BG)

# Quadrant shading
ax.axvline(q_median_vol,  color=C_NEUTRAL, lw=0.8, ls="--", alpha=0.5, zorder=1)
ax.axhline(q_median_rate, color=C_NEUTRAL, lw=0.8, ls="--", alpha=0.5, zorder=1)

# Scatter — bubble size = conflict count
sc = ax.scatter(
    estate_stats["total"],
    estate_stats["conflict_rate"],
    s=estate_stats["conflict_count"].clip(lower=1) * 18,
    c=estate_stats["conflict_rate"],
    cmap="RdYlGn_r",
    alpha=0.75,
    edgecolors=C_BG,
    linewidths=0.8,
    zorder=3,
)

# Label the most notable estates
LABEL_THESE = ["Thaimudi", "Cinchona", "Pannimedu", "Murugali",
               "Velonie", "Varatuparai", "Kanjamalai", "Korangumudi",
               "Navamalai", "Thaimudi LD", "Lower Paralai", "Sholayar"]
for estate, row in estate_stats.iterrows():
    if estate in LABEL_THESE:
        ax.annotate(
            estate,
            xy=(row["total"], row["conflict_rate"]),
            xytext=(6, 4), textcoords="offset points",
            fontsize=8, color=C_TEXT,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.6, ec="none"),
        )

# Quadrant annotations
xmax = estate_stats["total"].max()
ymax = estate_stats["conflict_rate"].max()
ax.text(q_median_vol * 0.05, ymax * 0.95,
        "Low volume\nHigh conflict rate", fontsize=8, color=C_MUTED,
        va="top", style="italic")
ax.text(xmax * 0.7, ymax * 0.95,
        "High volume\nHigh conflict rate", fontsize=8, color=C_CONFLICT,
        va="top", style="italic", fontweight="bold")
ax.text(xmax * 0.7, q_median_rate * 0.1,
        "High volume\nLow conflict rate", fontsize=8, color=C_STAY,
        va="bottom", style="italic")

cb = fig.colorbar(sc, ax=ax, shrink=0.7, pad=0.02)
cb.set_label("Conflict rate (%)", fontsize=9, color=C_MUTED)
cb.ax.tick_params(labelsize=8, colors=C_MUTED)

ax.set_xlabel("Total sightings (volume)")
ax.set_ylabel("Conflict rate (%)")
ax.set_title("Estate conflict rate vs sighting volume\n"
             "Bubble size = absolute number of conflict events")
ax.yaxis.grid(True, zorder=0); ax.xaxis.grid(True, zorder=0)
ax.set_axisbelow(True)
ax.set_facecolor(C_BG)
fig.tight_layout()
save(fig, "chart6_estate_conflict_vs_volume.png")


# ════════════════════════════════════════════════════════════════════════════
# CHART 7 — Monica Herd: before vs after consolidation
# ════════════════════════════════════════════════════════════════════════════
monica_variants_before = {
    "Monica Herd":   (df_raw[df_raw["elephant_id"]=="Monica Herd"]["status"]=="Conflict").sum(),
    "Monica Herd 5": (df_raw[df_raw["elephant_id"]=="Monica Herd 5"]["status"]=="Conflict").sum(),
    "Monica Herd 6": (df_raw[df_raw["elephant_id"]=="Monica Herd 6"]["status"]=="Conflict").sum(),
    "Monica Herd 7": (df_raw[df_raw["elephant_id"]=="Monica Herd 7"]["status"]=="Conflict").sum(),
}
monica_after_total = sum(monica_variants_before.values())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5), facecolor=C_BG)
fig.suptitle("Monica Herd — consolidation effect on conflict count",
             fontsize=13, fontweight="bold")

# Before: stacked breakdown
labels_b = list(monica_variants_before.keys())
vals_b   = list(monica_variants_before.values())
colors_b = ["#501313", C_CONFLICT3, C_CONFLICT2, C_CONFLICT]
bars_b   = ax1.bar(labels_b, vals_b, color=colors_b, width=0.55, zorder=2)
ax1.yaxis.grid(True, zorder=0); ax1.set_axisbelow(True)
ax1.set_title("Before — 4 separate labels", fontsize=11)
ax1.set_ylabel("Conflict events")
ax1.tick_params(axis="x", rotation=15)
annotate_bars_v(ax1, bars_b, fontsize=10)
ax1.set_ylim(0, max(vals_b) * 1.3)
ax1.set_facecolor(C_BG)

# After: single bar
bars_a = ax2.bar(["Monica Herd\n(merged)"], [monica_after_total],
                 color="#501313", width=0.4, zorder=2)
ax2.yaxis.grid(True, zorder=0); ax2.set_axisbelow(True)
ax2.set_title("After — 1 unified label", fontsize=11)
ax2.set_ylabel("Conflict events")
ax2.set_ylim(0, monica_after_total * 1.3)
annotate_bars_v(ax2, bars_a, fontsize=11)
ax2.text(0, monica_after_total * 0.5,
         f"Total: {monica_after_total}\nevents",
         ha="center", va="center", fontsize=10,
         color="white", fontweight="bold")
ax2.set_facecolor(C_BG)

fig.tight_layout()
save(fig, "chart7_monica_consolidation.png")


print("\nAll done. Charts saved:")
for i, name in enumerate([
    "chart1_top10_estates_conflict.png",
    "chart2_day_night_conflict.png",
    "chart3_monthly_breakdown.png",
    "chart4_herd_conflicts.png",
    "chart5_yearly_conflicts.png",
    "chart6_estate_conflict_vs_volume.png",
    "chart7_monica_consolidation.png",
], 1):
    print(f"  {i}. {name}")