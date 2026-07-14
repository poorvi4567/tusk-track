"""
=============================================================================
  Spatiotemporal Modeling of Elephant Movement and Conflict Dynamics
  Markov Chain Migration Model + Movement & Sighting Pattern Analysis
=============================================================================
  Dataset columns expected:
    Elephant ID, Date, Month, Year, Time of Day, Latitude, Longitude,
    Region, Type of Event
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

# ── Matplotlib style ──────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor":   "#1a1d2e",
    "axes.edgecolor":   "#3a3f5c",
    "axes.labelcolor":  "#c8cfe8",
    "xtick.color":      "#8890b5",
    "ytick.color":      "#8890b5",
    "text.color":       "#c8cfe8",
    "grid.color":       "#2a2f4a",
    "grid.alpha":       0.6,
    "font.family":      "DejaVu Sans",
    "axes.titlesize":   13,
    "axes.titleweight": "bold",
    "axes.labelsize":   11,
})

ACCENT   = "#4fc3f7"
CONFLICT = "#ff6b6b"
MOVE     = "#69f0ae"
STAY     = "#ffd54f"
PALETTE  = [ACCENT, CONFLICT, MOVE, STAY, "#ce93d8", "#80cbc4", "#ffcc02", "#ef9a9a"]


# =============================================================================
# 1. DATA LOADING & PREPROCESSING
# =============================================================================

def load_and_preprocess(filepath: str) -> pd.DataFrame:
    """
    Load the Valparai elephant dataset and engineer useful features.
    Adjust column names below if your CSV header differs slightly.
    """
    df = pd.read_csv(filepath)

    # ── Normalise column names ──────────────────────────────────────────────
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    # Common alternate spellings → canonical names
    rename_map = {
        # elephant identifier
        "elephant_id":  "elephant_id",
        "elephant_ids": "elephant_id",
        "id":           "elephant_id",
        "herd":         "elephant_id",
        # temporal
        "date":         "date",
        "month":        "month",
        "year":         "year",
        # time of day  ← your column is "day_night"
        "day_night":    "time_of_day",
        "time_of_day":  "time_of_day",
        "time":         "time_of_day",
        "daytime":      "time_of_day",
        # coordinates
        "latitude":     "latitude",
        "lat":          "latitude",
        "longitude":    "longitude",
        "lon":          "longitude",
        "long":         "longitude",
        # region  ← your column is "estate"
        "estate":       "region",
        "region":       "region",
        "location":     "region",
        "area":         "region",
        "place":        "region",
        "forest_range": "region",
        "division":     "region",
        # event type  ← your column is "status"
        "status":       "event_type",
        "type_of_event":"event_type",
        "event_type":   "event_type",
        "event":        "event_type",
        "type":         "event_type",
    }
    df.rename(columns={c: rename_map[c] for c in df.columns if c in rename_map},
              inplace=True)

    # ── Date engineering ────────────────────────────────────────────────────
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
        if "year" not in df.columns:
            df["year"]  = df["date"].dt.year
        if "month" not in df.columns:
            df["month"] = df["date"].dt.month
        df["day_of_week"] = df["date"].dt.day_name()
        df["week"]        = df["date"].dt.isocalendar().week.astype(int)

    # Month may be text ("May","June") or numeric — handle both
    if "month" in df.columns:
        month_numeric = pd.to_numeric(df["month"], errors="coerce")
        if month_numeric.isna().all():
            df["month"] = pd.to_datetime(df["month"], format="%B", errors="coerce").dt.month
        else:
            df["month"] = month_numeric
        df["month"] = df["month"].fillna(0).astype(int)
    else:
        df["month"] = 0
    df["year"] = pd.to_numeric(df.get("year", 0), errors="coerce").fillna(0).astype(int)

    # ── Season mapping (South-India phenology) ──────────────────────────────
    season_map = {1:"Winter", 2:"Winter", 3:"Summer", 4:"Summer",
                  5:"Pre-Monsoon", 6:"SW Monsoon", 7:"SW Monsoon",
                  8:"SW Monsoon", 9:"NE Monsoon", 10:"NE Monsoon",
                  11:"NE Monsoon", 12:"Winter"}
    df["season"] = df["month"].map(season_map).fillna("Unknown")

    # ── Binary flags ────────────────────────────────────────────────────────
    if "event_type" in df.columns:
        df["event_type"] = df["event_type"].astype(str).str.strip()
        df["is_conflict"] = df["event_type"].str.lower().str.contains(
            "conflict|crop|attack|raid|intrusion", na=False)

    if "time_of_day" in df.columns:
        df["is_night"] = df["time_of_day"].astype(str).str.lower().str.contains(
            "night|nocturnal|dark", na=False)

    # ── Sort chronologically per elephant ───────────────────────────────────
    sort_cols = [c for c in ["elephant_id", "year", "month", "date"] if c in df.columns]
    df.sort_values(sort_cols, inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"[✓] Loaded {len(df):,} records | "
          f"{df['elephant_id'].nunique()} elephants | "
          f"{df['region'].nunique() if 'region' in df.columns else '?'} regions")
    print(f"    Years: {df['year'].min()}–{df['year'].max()}")
    print(f"    Event types: {sorted(df['event_type'].unique()) if 'event_type' in df.columns else 'N/A'}")
    return df


# =============================================================================
# 2. MARKOV CHAIN MIGRATION MODEL
# =============================================================================

class ElephantMarkovChain:
    """
    First-order Markov Chain over Region states.
    Each elephant / herd's ordered sequence of regions is treated as a chain.
    Computes:
      • Per-elephant transition matrices
      • Aggregate (population-level) transition matrix
      • Steady-state (stationary) distribution
      • Most-likely next region predictions
    """

    def __init__(self, df: pd.DataFrame, elephant_col="elephant_id", region_col="region"):
        self.df           = df
        self.elephant_col = elephant_col
        self.region_col   = region_col
        self.regions      = sorted(df[region_col].dropna().unique())
        self.idx          = {r: i for i, r in enumerate(self.regions)}
        self._canon       = {r.lower(): r for r in self.regions}
        self.n            = len(self.regions)

        self._transition_counts: dict[str, np.ndarray] = {}   # per elephant
        self._transition_probs:  dict[str, np.ndarray] = {}
        self._aggregate_counts   = np.zeros((self.n, self.n), dtype=float)
        self._aggregate_probs    = None

    # ── Build matrices ───────────────────────────────────────────────────────

    def fit(self):
        for eid, grp in self.df.groupby(self.elephant_col):
            seq = grp[self.region_col].dropna()
            seq = seq.loc[seq.ne(seq.shift())].tolist()  # deduplicate consecutive identical regions
            if len(seq) < 2:
                continue

            mat = np.zeros((self.n, self.n), dtype=float)
            for a, b in zip(seq[:-1], seq[1:]):
                if a in self.idx and b in self.idx:
                    mat[self.idx[a], self.idx[b]] += 1
                    self._aggregate_counts[self.idx[a], self.idx[b]] += 1

            self._transition_counts[eid] = mat
            self._transition_probs[eid]  = self._normalise(mat)

        self._aggregate_probs = self._normalise(self._aggregate_counts)
        print(f"[✓] Markov chains built for {len(self._transition_probs)} elephants "
              f"over {self.n} regions")
        return self

    @staticmethod
    def _normalise(mat: np.ndarray) -> np.ndarray:
        row_sums = mat.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1          # avoid div-by-zero
        return mat / row_sums

    # ── Query helpers ────────────────────────────────────────────────────────

    def _canonical_region(self, region: str) -> str | None:
        if not isinstance(region, str):
            return None
        candidate = region.strip()
        if candidate in self.idx:
            return candidate
        return self._canon.get(candidate.lower())

    def transition_prob(self, from_region: str, to_region: str,
                        elephant_id: str | None = None) -> float:
        """P(to | from) for a specific elephant or the aggregate."""
        from_region = self._canonical_region(from_region)
        to_region   = self._canonical_region(to_region)
        if from_region is None or to_region is None:
            return 0.0
        mat = (self._transition_probs.get(elephant_id, np.zeros((self.n, self.n)))
               if elephant_id else self._aggregate_probs)
        return round(float(mat[self.idx[from_region], self.idx[to_region]]), 4)

    def top_transitions(self, from_region: str, elephant_id: str | None = None,
                        top_k: int = 5) -> pd.DataFrame:
        """Return top-k next regions from a given region."""
        from_region = self._canonical_region(from_region)
        if from_region is None:
            return pd.DataFrame()
        mat = (self._transition_probs.get(elephant_id, np.zeros((self.n, self.n)))
               if elephant_id else self._aggregate_probs)
        row = mat[self.idx[from_region]]
        order = np.argsort(row)[::-1][:top_k]
        return pd.DataFrame({
            "From":        from_region,
            "To":          [self.regions[i] for i in order],
            "Probability": [round(row[i], 4) for i in order],
            "Percentage":  [f"{row[i]*100:.1f}%" for i in order],
        })

    def predict_next(self, current_region: str,
                     elephant_id: str | None = None) -> str:
        """Most-likely next region."""
        df = self.top_transitions(current_region, elephant_id, top_k=1)
        return df["To"].iloc[0] if not df.empty else "Unknown"

    def predict_from_region(self, current_region: str,
                            top_k: int = 5) -> pd.DataFrame:
        """Return the top destination predictions for a specific estate."""
        return self.top_transitions(current_region, elephant_id=None, top_k=top_k)

    def stationary_distribution(self) -> pd.Series:
        """Compute π such that π P = π (power-iteration)."""
        P  = self._aggregate_probs
        pi = np.ones(self.n) / self.n
        for _ in range(10_000):
            pi_new = pi @ P
            if np.allclose(pi_new, pi, atol=1e-10):
                break
            pi = pi_new
        return pd.Series(pi, index=self.regions).sort_values(ascending=False)

    # ── Conflict-weighted transitions ────────────────────────────────────────

    def conflict_transition_matrix(self) -> np.ndarray:
        """
        Subset the aggregate chain to transitions that END IN a conflict event.
        Rows = from-region, value = fraction of departures that led to conflict.
        """
        if "is_conflict" not in self.df.columns:
            return np.zeros((self.n, self.n))

        conflict_counts = np.zeros((self.n, self.n))
        for eid, grp in self.df.groupby(self.elephant_col):
            seq_df = grp[[self.region_col, "is_conflict"]].dropna()
            seq_df = seq_df.loc[seq_df[self.region_col].ne(seq_df[self.region_col].shift())]
            for (reg_a, _), (reg_b, conf_b) in zip(seq_df.values[:-1], seq_df.values[1:]):
                if reg_a in self.idx and reg_b in self.idx and conf_b:
                    conflict_counts[self.idx[reg_a], self.idx[reg_b]] += 1
        return self._normalise(conflict_counts)


# =============================================================================
# 3. MOVEMENT PATTERN ANALYSIS
# =============================================================================

def movement_pattern_analysis(df: pd.DataFrame) -> dict:
    """
    Computes:
      • Sightings per region          • Monthly activity index
      • Day vs Night sighting split   • Per-elephant region diversity
      • Conflict rate per region      • Top corridors (A→B pairs)
    """
    results = {}

    # Sightings per region
    results["sightings_by_region"] = (
        df["region"].value_counts().rename("count")
    )

    # Monthly activity
    results["monthly_activity"] = (
        df.groupby("month").size().rename("sightings")
    )

    # Seasonal activity
    results["seasonal_activity"] = (
        df.groupby("season").size().rename("sightings")
    )

    # Day vs Night
    if "time_of_day" in df.columns:
        results["day_night_split"] = (
            df["time_of_day"].str.lower()
              .map(lambda x: "Night" if "night" in str(x) else "Day")
              .value_counts()
        )

    # Event type distribution
    if "event_type" in df.columns:
        results["event_distribution"] = df["event_type"].value_counts()

    # Conflict rate per region
    if "is_conflict" in df.columns:
        conf = df.groupby("region")["is_conflict"].agg(["sum","count"])
        conf["conflict_rate"] = conf["sum"] / conf["count"]
        results["conflict_by_region"] = conf.sort_values("conflict_rate", ascending=False)

    # Per-elephant region diversity (how many distinct regions each visits)
    results["region_diversity"] = (
        df.groupby("elephant_id")["region"].nunique()
          .rename("unique_regions")
          .sort_values(ascending=False)
    )

    # Year-on-year sightings
    if "year" in df.columns and df["year"].nunique() > 1:
        results["yearly_trend"] = df.groupby("year").size().rename("sightings")

    # Top movement corridors (bigrams)
    corridors = []
    for eid, grp in df.groupby("elephant_id"):
        seq = grp["region"].dropna()
        seq = seq.loc[seq.ne(seq.shift())].tolist()
        for a, b in zip(seq[:-1], seq[1:]):
            if a != b:
                corridors.append((a, b))
    if corridors:
        from collections import Counter
        results["top_corridors"] = pd.Series(
            Counter(corridors)
        ).sort_values(ascending=False).head(15).rename("count")
        results["top_corridors"].index = [f"{a} → {b}" for a, b in results["top_corridors"].index]

    return results


# =============================================================================
# 4. VISUALISATION SUITE
# =============================================================================

def plot_all(df: pd.DataFrame, mc: ElephantMarkovChain,
             patterns: dict, output_prefix: str = "elephant"):
    """Generate and save all analysis figures."""

    _plot_transition_heatmap(mc, output_prefix)
    _plot_movement_patterns(patterns, output_prefix)
    _plot_sighting_dashboard(df, patterns, output_prefix)
    _plot_conflict_heatmap(mc, output_prefix)
    _plot_stationary_distribution(mc, output_prefix)
    print(f"[✓] All plots saved with prefix '{output_prefix}_'")


# ── 4a. Aggregate Transition Heatmap ─────────────────────────────────────────

def _plot_transition_heatmap(mc: ElephantMarkovChain, prefix: str):
    P = mc._aggregate_probs
    regions = mc.regions
    n = mc.n

    # Cap display to top-20 most-visited regions to keep readability
    visit_counts = mc._aggregate_counts.sum(axis=1)
    top_idx = np.argsort(visit_counts)[::-1][:min(20, n)]
    P_sub   = P[np.ix_(top_idx, top_idx)]
    labels  = [regions[i] for i in top_idx]

    fig, ax = plt.subplots(figsize=(14, 11))
    mask = P_sub == 0

    sns.heatmap(
        P_sub, xticklabels=labels, yticklabels=labels,
        annot=(n <= 15), fmt=".2f", mask=mask,
        cmap="YlOrRd", linewidths=0.3, linecolor="#0f1117",
        ax=ax, cbar_kws={"label": "Transition Probability", "shrink": 0.8},
        vmin=0, vmax=P_sub.max(),
    )
    ax.set_title("Markov Chain Transition Matrix — Elephant Region Migration",
                 pad=18, fontsize=14, color="#e0e6ff")
    ax.set_xlabel("Next Region  →", labelpad=10)
    ax.set_ylabel("Current Region", labelpad=10)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{prefix}_transition_heatmap.png", dpi=150,
                bbox_inches="tight", facecolor="#0f1117")
    plt.close()
    print(f"  → {prefix}_transition_heatmap.png")


# ── 4b. Movement Patterns Dashboard ──────────────────────────────────────────

def _plot_movement_patterns(patterns: dict, prefix: str):
    fig = plt.figure(figsize=(18, 12), facecolor="#0f1117")
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # Panel 1: Top regions by sightings
    ax1 = fig.add_subplot(gs[0, :2])
    top_regions = patterns["sightings_by_region"].head(15)
    colors = [CONFLICT if i == 0 else ACCENT for i in range(len(top_regions))]
    bars = ax1.barh(top_regions.index[::-1], top_regions.values[::-1],
                    color=colors[::-1], height=0.6, edgecolor="#0f1117", linewidth=0.5)
    for bar, val in zip(bars, top_regions.values[::-1]):
        ax1.text(val + top_regions.values.max() * 0.01, bar.get_y() + bar.get_height()/2,
                 f"{val:,}", va="center", fontsize=8, color="#c8cfe8")
    ax1.set_title("Top 15 Regions by Sighting Frequency", color="#e0e6ff")
    ax1.set_xlabel("Number of Sightings")
    ax1.grid(axis="x", alpha=0.4)
    ax1.tick_params(axis="y", labelsize=8)

    # Panel 2: Monthly activity
    ax2 = fig.add_subplot(gs[0, 2])
    months = patterns["monthly_activity"]
    month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]
    x = [month_names[m-1] for m in months.index]
    ax2.bar(x, months.values, color=MOVE, edgecolor="#0f1117", width=0.7)
    ax2.set_title("Monthly Sighting Activity", color="#e0e6ff")
    ax2.set_xlabel("Month"); ax2.set_ylabel("Sightings")
    ax2.tick_params(axis="x", labelsize=7, rotation=45)
    ax2.grid(axis="y", alpha=0.4)

    # Panel 3: Seasonal distribution (pie)
    ax3 = fig.add_subplot(gs[1, 0])
    seasonal = patterns.get("seasonal_activity", pd.Series())
    if not seasonal.empty:
        wedges, texts, autotexts = ax3.pie(
            seasonal.values, labels=seasonal.index,
            autopct="%1.1f%%", colors=PALETTE[:len(seasonal)],
            startangle=140, pctdistance=0.82,
            wedgeprops={"edgecolor": "#0f1117", "linewidth": 1.5},
        )
        for t in texts: t.set_fontsize(8)
        for at in autotexts: at.set_fontsize(7); at.set_color("white")
    ax3.set_title("Sightings by Season", color="#e0e6ff")

    # Panel 4: Event type distribution
    ax4 = fig.add_subplot(gs[1, 1])
    if "event_distribution" in patterns:
        ev = patterns["event_distribution"]
        wedges, texts, autotexts = ax4.pie(
            ev.values, labels=ev.index, autopct="%1.1f%%",
            colors=[CONFLICT, MOVE, STAY, ACCENT][:len(ev)],
            startangle=90,
            wedgeprops={"edgecolor": "#0f1117", "linewidth": 1.5},
        )
        for t in texts: t.set_fontsize(8)
        for at in autotexts: at.set_fontsize(7); at.set_color("white")
    ax4.set_title("Event Type Distribution", color="#e0e6ff")

    # Panel 5: Top movement corridors
    ax5 = fig.add_subplot(gs[1, 2])
    if "top_corridors" in patterns:
        corr = patterns["top_corridors"].head(10)
        ax5.barh(corr.index[::-1], corr.values[::-1],
                 color=ACCENT, height=0.6, edgecolor="#0f1117")
        ax5.set_title("Top 10 Movement Corridors", color="#e0e6ff")
        ax5.set_xlabel("Transition Count")
        ax5.tick_params(axis="y", labelsize=7)
        ax5.grid(axis="x", alpha=0.4)

    fig.suptitle("Elephant Movement Pattern Analysis — Valparai",
                 fontsize=16, color="#e0e6ff", y=1.01, fontweight="bold")
    plt.savefig(f"{prefix}_movement_patterns.png", dpi=150,
                bbox_inches="tight", facecolor="#0f1117")
    plt.close()
    print(f"  → {prefix}_movement_patterns.png")


# ── 4c. Sighting Dashboard (temporal + per-elephant) ─────────────────────────

def _plot_sighting_dashboard(df: pd.DataFrame, patterns: dict, prefix: str):
    fig = plt.figure(figsize=(18, 10), facecolor="#0f1117")
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # Year-on-year trend
    ax1 = fig.add_subplot(gs[0, :2])
    if "yearly_trend" in patterns:
        yt = patterns["yearly_trend"]
        ax1.plot(yt.index, yt.values, color=ACCENT, linewidth=2.5,
                 marker="o", markersize=6, markerfacecolor=CONFLICT)
        ax1.fill_between(yt.index, yt.values, alpha=0.15, color=ACCENT)
        ax1.set_title("Year-on-Year Sighting Trend (10 Years)", color="#e0e6ff")
        ax1.set_xlabel("Year"); ax1.set_ylabel("Total Sightings")
        ax1.grid(alpha=0.4)
        for x, y in zip(yt.index, yt.values):
            ax1.text(x, y + yt.values.max()*0.02, str(y),
                     ha="center", fontsize=8, color="#c8cfe8")

    # Per-elephant region diversity
    ax2 = fig.add_subplot(gs[0, 2])
    div = patterns["region_diversity"].head(12)
    ax2.barh(div.index[::-1], div.values[::-1], color=MOVE, height=0.6)
    ax2.set_title("Region Diversity per Elephant\n(Unique regions visited)", color="#e0e6ff")
    ax2.set_xlabel("Unique Regions")
    ax2.tick_params(axis="y", labelsize=8)
    ax2.grid(axis="x", alpha=0.4)

    # Conflict rate heatmap by region
    ax3 = fig.add_subplot(gs[1, :2])
    if "conflict_by_region" in patterns:
        conf = patterns["conflict_by_region"].head(15)
        x    = np.arange(len(conf))
        ax3.bar(x, conf["conflict_rate"] * 100,
                color=[CONFLICT if v > 0.3 else STAY for v in conf["conflict_rate"]],
                edgecolor="#0f1117", width=0.7)
        ax3.set_xticks(x)
        ax3.set_xticklabels(conf.index, rotation=45, ha="right", fontsize=8)
        ax3.set_title("Conflict Rate by Region  (%)", color="#e0e6ff")
        ax3.set_ylabel("Conflict %")
        ax3.axhline(conf["conflict_rate"].mean()*100, color=ACCENT,
                    linestyle="--", linewidth=1.2, label="Mean")
        ax3.legend(fontsize=9)
        ax3.grid(axis="y", alpha=0.4)

    # Day / Night split
    ax4 = fig.add_subplot(gs[1, 2])
    if "day_night_split" in patterns:
        dn = patterns["day_night_split"]
        ax4.pie(dn.values, labels=dn.index,
                autopct="%1.1f%%", colors=[STAY, "#5c6bc0"],
                startangle=90,
                wedgeprops={"edgecolor":"#0f1117","linewidth":1.5})
        ax4.set_title("Day vs Night Sightings", color="#e0e6ff")

    fig.suptitle("Elephant Sighting Patterns — Temporal & Behavioural Analysis",
                 fontsize=15, color="#e0e6ff", y=1.01, fontweight="bold")
    plt.savefig(f"{prefix}_sighting_dashboard.png", dpi=150,
                bbox_inches="tight", facecolor="#0f1117")
    plt.close()
    print(f"  → {prefix}_sighting_dashboard.png")


# ── 4d. Conflict-Weighted Transition Heatmap ─────────────────────────────────

def _plot_conflict_heatmap(mc: ElephantMarkovChain, prefix: str):
    C = mc.conflict_transition_matrix()
    regions = mc.regions
    visit_counts = mc._aggregate_counts.sum(axis=1)
    top_idx = np.argsort(visit_counts)[::-1][:min(15, mc.n)]
    C_sub   = C[np.ix_(top_idx, top_idx)]
    labels  = [regions[i] for i in top_idx]

    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(
        C_sub, xticklabels=labels, yticklabels=labels,
        annot=(mc.n <= 15), fmt=".2f",
        cmap="Reds", linewidths=0.3, linecolor="#0f1117",
        ax=ax, cbar_kws={"label": "Conflict Transition Probability", "shrink":0.8},
    )
    ax.set_title("Conflict-Weighted Transition Matrix\n"
                 "(Probability that a move FROM → TO ends in a conflict event)",
                 pad=15, fontsize=13, color="#e0e6ff")
    ax.set_xlabel("Destination Region  →", labelpad=10)
    ax.set_ylabel("Origin Region", labelpad=10)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{prefix}_conflict_transitions.png", dpi=150,
                bbox_inches="tight", facecolor="#0f1117")
    plt.close()
    print(f"  → {prefix}_conflict_transitions.png")


# ── 4e. Stationary Distribution ──────────────────────────────────────────────

def _plot_stationary_distribution(mc: ElephantMarkovChain, prefix: str):
    pi = mc.stationary_distribution().head(20)

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(pi.index, pi.values * 100,
                  color=[CONFLICT if v == pi.max() else ACCENT for v in pi.values],
                  edgecolor="#0f1117", linewidth=0.5, width=0.7)
    for bar, val in zip(bars, pi.values):
        ax.text(bar.get_x() + bar.get_width()/2, val*100 + 0.1,
                f"{val*100:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_title("Stationary Distribution  π — Long-Run Probability of Being in Each Region\n"
                 "(Where elephants spend most time in equilibrium)",
                 color="#e0e6ff", fontsize=13)
    ax.set_ylabel("Long-run Probability (%)")
    ax.set_xlabel("Region")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    plt.savefig(f"{prefix}_stationary_distribution.png", dpi=150,
                bbox_inches="tight", facecolor="#0f1117")
    plt.close()
    print(f"  → {prefix}_stationary_distribution.png")


# =============================================================================
# 5. SUMMARY REPORT
# =============================================================================

def print_summary_report(df: pd.DataFrame, mc: ElephantMarkovChain,
                         patterns: dict):
    sep = "=" * 70

    print(f"\n{sep}")
    print("  SPATIOTEMPORAL ELEPHANT MOVEMENT — MARKOV CHAIN REPORT")
    print(sep)

    print("\n── DATASET OVERVIEW ──────────────────────────────────────────────")
    print(f"  Total records      : {len(df):,}")
    print(f"  Unique elephants   : {df['elephant_id'].nunique()}")
    print(f"  Unique regions     : {df['region'].nunique()}")
    if "year" in df.columns:
        print(f"  Year range         : {df['year'].min()} – {df['year'].max()}")
    if "is_conflict" in df.columns:
        cr = df["is_conflict"].mean() * 100
        print(f"  Overall conflict % : {cr:.1f}%")

    print("\n── TOP 5 MOST VISITED REGIONS ───────────────────────────────────")
    for reg, cnt in patterns["sightings_by_region"].head(5).items():
        print(f"  {reg:<30} {cnt:>6,} sightings")

    print("\n── STATIONARY DISTRIBUTION (top 5 long-run regions) ────────────")
    pi = mc.stationary_distribution().head(5)
    for reg, prob in pi.items():
        print(f"  {reg:<30} {prob*100:.2f}%")

    print("\n── TOP MOVEMENT CORRIDORS ───────────────────────────────────────")
    if "top_corridors" in patterns:
        for corr, cnt in patterns["top_corridors"].head(8).items():
            print(f"  {corr:<45} {cnt:>5} transitions")

    print("\n── MARKOV CHAIN PREDICTION EXAMPLES ────────────────────────────")
    for region in patterns["sightings_by_region"].head(5).index:
        nxt = mc.predict_next(region)
        prob = mc.transition_prob(region, nxt)
        print(f"  After {region:<28} → most likely: {nxt}  ({prob*100:.1f}%)")

    print("\n── TOP CONFLICT-PRONE REGIONS ───────────────────────────────────")
    if "conflict_by_region" in patterns:
        for reg, row in patterns["conflict_by_region"].head(5).iterrows():
            print(f"  {reg:<30} conflict rate: {row['conflict_rate']*100:.1f}%"
                  f"  ({int(row['sum'])} events / {int(row['count'])} sightings)")

    print(f"\n{sep}\n")


# =============================================================================
# 6. MAIN ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    import sys

    # ── Dataset path ─────────────────────────────────────────────────────────
    DATA_PATH = sys.argv[1] if len(sys.argv) > 1 else "valparai_cleaned.csv"
    OUTPUT_PREFIX = "elephant"

    print("\n" + "="*60)
    print("  Elephant Movement Markov Chain Analysis")
    print("="*60 + "\n")

    # 1. Load
    df = load_and_preprocess(DATA_PATH)

    # 2. Build Markov Chain
    mc = ElephantMarkovChain(df).fit()

    # 3. Movement & sighting patterns
    patterns = movement_pattern_analysis(df)

    # Optional estate-based migration prediction
    query_region = sys.argv[2] if len(sys.argv) > 2 else None
    if query_region:
        print(f"\n── MIGRATION PREDICTION FOR ESTATE: {query_region} ──")
        prediction = mc.predict_from_region(query_region, top_k=5)
        if prediction.empty:
            print("  No transition data available for that estate."
                  " Please check the estate name and try again.")
        else:
            print(prediction.to_string(index=False))

    # 4. Print summary
    print_summary_report(df, mc, patterns)

    # 5. Detailed per-elephant transition tables (sample)
    print("── PER-ELEPHANT TOP TRANSITIONS (first 3 elephants) ─────────────")
    for eid in list(mc._transition_probs.keys())[:3]:
        print(f"\n  Elephant / Herd: {eid}")
        # Show top transitions from their most common origin
        grp    = df[df["elephant_id"] == eid]
        origin = grp["region"].value_counts().idxmax()
        result = mc.top_transitions(origin, elephant_id=eid, top_k=5)
        print(result.to_string(index=False))

    # 6. Visualisations
    print("\n── GENERATING PLOTS ─────────────────────────────────────────────")
    plot_all(df, mc, patterns, output_prefix=OUTPUT_PREFIX)

    print("\n[✓] Analysis complete.")
    print("    Outputs saved:")
    for suffix in ["transition_heatmap", "movement_patterns",
                   "sighting_dashboard", "conflict_transitions",
                   "stationary_distribution"]:
        print(f"      {OUTPUT_PREFIX}_{suffix}.png")