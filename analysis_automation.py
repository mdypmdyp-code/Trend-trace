"""
TrendTrace - The Internet Trend Intelligence Platform
=====================================================
analysis_automation.py

Automated Exploratory Data Analysis (EDA) script.
Loads the Cleaned Viral Social Media Trends dataset,
generates descriptive statistics, and saves 13
visualizations + a text report to the outputs/ folder.

Usage:
    python analysis_automation.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_FILE   = os.path.join(BASE_DIR, "Cleaned_Viral_Social_Media_Trends.csv")
OUTPUT_DIR  = os.path.join(BASE_DIR, "outputs")
REPORT_FILE = os.path.join(OUTPUT_DIR, "analysis_report.txt")

os.makedirs(OUTPUT_DIR, exist_ok=True)

PALETTE = "Set2"
FIG_DPI = 150

report_lines = []


def log(msg: str) -> None:
    """Print and collect report lines."""
    print(msg)
    report_lines.append(msg)


def save_fig(filename: str) -> None:
    path = os.path.join(OUTPUT_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    log(f"  [saved] {filename}")


# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
log("=" * 60)
log("TrendTrace — Automated EDA Report")
log("=" * 60)

df = pd.read_csv(DATA_FILE, parse_dates=["Post_Date"])
log(f"\n[1] Dataset loaded: {df.shape[0]} rows x {df.shape[1]} columns")
log(f"    Columns: {list(df.columns)}")

# ─────────────────────────────────────────────
# 2. DATA QUALITY CHECK
# ─────────────────────────────────────────────
log("\n[2] Data Quality Check")
log(f"    Missing values:\n{df.isnull().sum().to_string()}")
log(f"    Duplicate rows: {df.duplicated().sum()}")
log(f"    Date range: {df['Post_Date'].min().date()} to {df['Post_Date'].max().date()}")

# ─────────────────────────────────────────────
# 3. DESCRIPTIVE STATISTICS
# ─────────────────────────────────────────────
log("\n[3] Descriptive Statistics (Numerical Columns)")
num_stats = df[["Views", "Likes", "Shares", "Comments"]].describe()
log(num_stats.to_string())

log("\n[4] Categorical Columns Value Counts")
for col in ["Platform", "Hashtag", "Content_Type", "Region", "Engagement_Level"]:
    log(f"\n  {col}:\n{df[col].value_counts().to_string()}")

# ─────────────────────────────────────────────
# PLOT 01 — Engagement Level Distribution
# ─────────────────────────────────────────────
log("\n[5] Generating Plots...")

order = ["High", "Medium", "Low"]
counts = df["Engagement_Level"].value_counts().reindex(order)
colors = ["#2ecc71", "#f39c12", "#e74c3c"]

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(order, counts.values, color=colors, edgecolor="white", linewidth=0.8)
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
            str(val), ha="center", va="bottom", fontsize=11, fontweight="bold")
ax.set_title("Engagement Level Distribution", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Engagement Level", fontsize=11)
ax.set_ylabel("Number of Posts", fontsize=11)
ax.grid(axis="y", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
save_fig("01_engagement_level_distribution.png")

# ─────────────────────────────────────────────
# PLOT 02 — Platform Distribution
# ─────────────────────────────────────────────
platform_counts = df["Platform"].value_counts()
fig, ax = plt.subplots(figsize=(7, 5))
wedges, texts, autotexts = ax.pie(
    platform_counts.values,
    labels=platform_counts.index,
    autopct="%1.1f%%",
    startangle=140,
    colors=sns.color_palette(PALETTE, len(platform_counts)),
    wedgeprops={"edgecolor": "white", "linewidth": 1.5}
)
for autotext in autotexts:
    autotext.set_fontsize(10)
ax.set_title("Post Distribution by Platform", fontsize=14, fontweight="bold", pad=12)
save_fig("02_platform_distribution.png")

# ─────────────────────────────────────────────
# PLOT 03 — Hashtag Frequency
# ─────────────────────────────────────────────
hashtag_counts = df["Hashtag"].value_counts()
fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(x=hashtag_counts.index, y=hashtag_counts.values,
            palette="viridis", ax=ax, edgecolor="white")
ax.set_title("Hashtag Frequency", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Hashtag", fontsize=11)
ax.set_ylabel("Count", fontsize=11)
ax.tick_params(axis="x", rotation=30)
ax.grid(axis="y", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
for p in ax.patches:
    ax.annotate(str(int(p.get_height())),
                (p.get_x() + p.get_width() / 2, p.get_height() + 1),
                ha="center", fontsize=9)
save_fig("03_hashtag_frequency.png")

# ─────────────────────────────────────────────
# PLOT 04 — Content Type Distribution
# ─────────────────────────────────────────────
ct_counts = df["Content_Type"].value_counts()
fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(x=ct_counts.index, y=ct_counts.values,
            palette="coolwarm", ax=ax, edgecolor="white")
ax.set_title("Content Type Distribution", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Content Type", fontsize=11)
ax.set_ylabel("Count", fontsize=11)
ax.tick_params(axis="x", rotation=20)
ax.grid(axis="y", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
save_fig("04_content_type_distribution.png")

# ─────────────────────────────────────────────
# PLOT 05 — Region Distribution
# ─────────────────────────────────────────────
region_counts = df["Region"].value_counts()
fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(x=region_counts.index, y=region_counts.values,
            palette="Set1", ax=ax, edgecolor="white")
ax.set_title("Post Distribution by Region", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Region", fontsize=11)
ax.set_ylabel("Count", fontsize=11)
ax.tick_params(axis="x", rotation=20)
ax.grid(axis="y", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
save_fig("05_region_distribution.png")

# ─────────────────────────────────────────────
# PLOT 06 — Average Views by Platform
# ─────────────────────────────────────────────
views_platform = df.groupby("Platform")["Views"].mean().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(views_platform.index, views_platform.values / 1_000_000,
              color=sns.color_palette("Set2", len(views_platform)),
              edgecolor="white")
for bar, val in zip(bars, views_platform.values):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{val/1_000_000:.2f}M", ha="center", fontsize=10, fontweight="bold")
ax.set_title("Average Views by Platform", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Platform", fontsize=11)
ax.set_ylabel("Average Views (Millions)", fontsize=11)
ax.grid(axis="y", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
save_fig("06_views_by_platform.png")

# ─────────────────────────────────────────────
# PLOT 07 — Average Likes by Hashtag
# ─────────────────────────────────────────────
likes_hashtag = df.groupby("Hashtag")["Likes"].mean().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(x=likes_hashtag.index, y=likes_hashtag.values / 1000,
            palette="magma", ax=ax, edgecolor="white")
ax.set_title("Average Likes by Hashtag", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Hashtag", fontsize=11)
ax.set_ylabel("Average Likes (Thousands)", fontsize=11)
ax.tick_params(axis="x", rotation=30)
ax.grid(axis="y", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
save_fig("07_likes_by_hashtag.png")

# ─────────────────────────────────────────────
# PLOT 08 — Average Shares by Content Type
# ─────────────────────────────────────────────
shares_ct = df.groupby("Content_Type")["Shares"].mean().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(x=shares_ct.index, y=shares_ct.values / 1000,
            palette="Spectral", ax=ax, edgecolor="white")
ax.set_title("Average Shares by Content Type", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Content Type", fontsize=11)
ax.set_ylabel("Average Shares (Thousands)", fontsize=11)
ax.tick_params(axis="x", rotation=20)
ax.grid(axis="y", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
save_fig("08_shares_by_content_type.png")

# ─────────────────────────────────────────────
# PLOT 09 — Total Engagement by Region
# ─────────────────────────────────────────────
df["Total_Engagement"] = df["Likes"] + df["Shares"] + df["Comments"]
eng_region = df.groupby("Region")["Total_Engagement"].sum().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(eng_region.index, eng_region.values / 1_000_000,
              color=sns.color_palette("tab10", len(eng_region)),
              edgecolor="white")
for bar, val in zip(bars, eng_region.values):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{val/1_000_000:.1f}M", ha="center", fontsize=9, fontweight="bold")
ax.set_title("Total Engagement by Region", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Region", fontsize=11)
ax.set_ylabel("Total Engagement (Millions)", fontsize=11)
ax.tick_params(axis="x", rotation=20)
ax.grid(axis="y", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
save_fig("09_engagement_by_region.png")

# ─────────────────────────────────────────────
# PLOT 10 — Correlation Heatmap
# ─────────────────────────────────────────────
corr_cols = ["Views", "Likes", "Shares", "Comments", "Total_Engagement"]
corr_matrix = df[corr_cols].corr()
fig, ax = plt.subplots(figsize=(8, 6))
mask = np.zeros_like(corr_matrix, dtype=bool)
mask[np.triu_indices_from(mask)] = True
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
            mask=mask, linewidths=0.5, ax=ax,
            annot_kws={"size": 11}, vmin=-1, vmax=1)
ax.set_title("Correlation Heatmap — Engagement Metrics",
             fontsize=14, fontweight="bold", pad=12)
save_fig("10_correlation_heatmap.png")

# ─────────────────────────────────────────────
# PLOT 11 — Monthly Trend of Posts
# ─────────────────────────────────────────────
df["YearMonth"] = df["Post_Date"].dt.to_period("M")
monthly = df.groupby("YearMonth").size().reset_index(name="Post_Count")
monthly["YearMonth_str"] = monthly["YearMonth"].astype(str)

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(monthly["YearMonth_str"], monthly["Post_Count"],
        marker="o", color="#3498db", linewidth=2, markersize=5)
ax.fill_between(monthly["YearMonth_str"], monthly["Post_Count"],
                alpha=0.15, color="#3498db")
ax.set_title("Monthly Post Volume Over Time", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Month", fontsize=11)
ax.set_ylabel("Number of Posts", fontsize=11)
tick_step = max(1, len(monthly) // 12)
ax.set_xticks(range(0, len(monthly), tick_step))
ax.set_xticklabels(monthly["YearMonth_str"].iloc[::tick_step], rotation=45, ha="right")
ax.grid(alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
save_fig("11_monthly_trend.png")

# ─────────────────────────────────────────────
# PLOT 12 — Yearly Average Views by Platform
# ─────────────────────────────────────────────
df["Year"] = df["Post_Date"].dt.year
yearly_views = df.groupby(["Year", "Platform"])["Views"].mean().reset_index()
fig, ax = plt.subplots(figsize=(10, 5))
for platform, grp in yearly_views.groupby("Platform"):
    ax.plot(grp["Year"].astype(str), grp["Views"] / 1_000_000,
            marker="o", linewidth=2, label=platform)
ax.set_title("Yearly Average Views by Platform", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Year", fontsize=11)
ax.set_ylabel("Average Views (Millions)", fontsize=11)
ax.legend(title="Platform", fontsize=10)
ax.grid(alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
save_fig("12_yearly_trend.png")

# ─────────────────────────────────────────────
# PLOT 13 — Top Trending Hashtags (by TrendScore)
# ─────────────────────────────────────────────
# Simple TrendScore: normalized mean Views + Shares + Likes per hashtag
def minmax(series):
    rng = series.max() - series.min()
    return (series - series.min()) / rng if rng > 0 else series * 0

ht_agg = df.groupby("Hashtag").agg(
    avg_views=("Views", "mean"),
    avg_shares=("Shares", "mean"),
    avg_likes=("Likes", "mean")
).reset_index()

ht_agg["norm_views"]  = minmax(ht_agg["avg_views"])
ht_agg["norm_shares"] = minmax(ht_agg["avg_shares"])
ht_agg["norm_likes"]  = minmax(ht_agg["avg_likes"])
ht_agg["TrendScore"]  = (0.5 * ht_agg["norm_views"] +
                          0.3 * ht_agg["norm_shares"] +
                          0.2 * ht_agg["norm_likes"])
ht_agg = ht_agg.sort_values("TrendScore", ascending=False)

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(ht_agg["Hashtag"], ht_agg["TrendScore"],
               color=sns.color_palette("rocket", len(ht_agg)),
               edgecolor="white")
for bar, val in zip(bars, ht_agg["TrendScore"]):
    ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va="center", fontsize=10)
ax.set_title("Top Trending Hashtags by TrendScore",
             fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("TrendScore (0 to 1)", fontsize=11)
ax.set_ylabel("Hashtag", fontsize=11)
ax.invert_yaxis()
ax.grid(axis="x", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
save_fig("13_top_trending_hashtags.png")

# ─────────────────────────────────────────────
# SUMMARY STATISTICS LOG
# ─────────────────────────────────────────────
log("\n" + "=" * 60)
log("KEY INSIGHTS SUMMARY")
log("=" * 60)

top_platform = df.groupby("Platform")["Views"].mean().idxmax()
top_hashtag  = ht_agg.iloc[0]["Hashtag"]
top_region   = eng_region.idxmax()
top_ct       = shares_ct.idxmax()
high_pct     = round(100 * (df["Engagement_Level"] == "High").sum() / len(df), 1)

log(f"  Platform with highest avg views  : {top_platform}")
log(f"  Top trending hashtag (TrendScore): {top_hashtag}")
log(f"  Region with highest engagement   : {top_region}")
log(f"  Content type with most shares    : {top_ct}")
log(f"  Posts with High engagement       : {high_pct}%")
log(f"  Total posts analyzed             : {len(df)}")
log(f"  Unique hashtags                  : {df['Hashtag'].nunique()}")
log(f"  Unique regions                   : {df['Region'].nunique()}")

log("\n" + "=" * 60)
log("All plots saved to: outputs/")
log("=" * 60)

# ─────────────────────────────────────────────
# WRITE REPORT FILE
# ─────────────────────────────────────────────
with open(REPORT_FILE, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print(f"\nReport saved to: {REPORT_FILE}")
print("EDA Automation Complete.")