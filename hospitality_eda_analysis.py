#!/usr/bin/env python3
"""
Week 1: Data Collection, Cleaning, and Preliminary Exploratory Data Analysis
Project: Hospitality Data Analysis Using Python

Datasets:
  1. Hotel Booking Demand Dataset (Antonio, de Almeida, & Nunes, 2019; TidyTuesday CSV)
  2. Monthly Gazetted Hotel Statistics by Tier (Singapore Tourism Board, data.gov.sg)

Fully reproducible end-to-end pipeline covering:
  1. Library imports & configuration
  2. Dataset loading with error handling
  3. Initial raw data inspection
  4. Data quality assessment (zero-night, duplicate-segment, and RevPAR audits)
  5. Missing-value handling (pre-imputation missingness indicators)
  6. Duplicate analysis & flagging
  7. Outlier detection (IQR & Z-score) and treatment
  8. Format standardization & feature engineering (estimated_booking_value)
  9. Descriptive statistics, Mann-Whitney U (with rank-biserial r_rb), and
     matched-sample Friedman + pairwise Wilcoxon signed-rank + Holm correction
 10. Generation of all 9 exploratory visualizations (PNG + ZIP archive)
 11. Correlation analysis
 12. Exporting cleaned datasets & structured summary JSON
"""

import itertools
import json
import os
import sys
import warnings
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. CONFIGURATION & STYLING
# ==============================================================================
BASE_OUT_DIR = os.environ.get("HOSPITALITY_OUT_DIR", "data")
MID_DIR = os.environ.get(
    "HOSPITALITY_MID_DIR", os.path.join(BASE_OUT_DIR, "intermediate")
)
CHARTS_DIR = os.path.join(BASE_OUT_DIR, "charts")
os.makedirs(CHARTS_DIR, exist_ok=True)
os.makedirs(MID_DIR, exist_ok=True)

RAW_D1_PATH = os.path.join(BASE_OUT_DIR, "raw_hotel_booking_demand.csv")
RAW_D2_PATH = os.path.join(BASE_OUT_DIR, "raw_singapore_hotel_stats_by_tier.csv")
CLEAN_D1_PATH = os.path.join(BASE_OUT_DIR, "cleaned_hotel_booking_demand.csv")
CLEAN_D2_PATH = os.path.join(BASE_OUT_DIR, "cleaned_singapore_hotel_stats_by_tier.csv")
SUMMARY_JSON_PATH = os.path.join(MID_DIR, "analysis_summary.json")

NAVY = "#1E3A5F"
TEAL = "#2A7B88"
AMBER = "#D97706"
CORAL = "#C84B31"
SLATE = "#64748B"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

MONTH_ORDER = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
MONTH_TO_NUM = {m: i + 1 for i, m in enumerate(MONTH_ORDER)}
TIER_ORDER = ["Luxury", "Upscale", "Mid-Tier", "Economy"]


def style_axes(ax, grid_axis="y"):
    """Apply clean publication styling to matplotlib axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.35, color="#94A3B8")
        ax.set_axisbelow(True)


def save_fig(fig, filename: str):
    """Save chart to both output/charts/ and intermediate/ directories."""
    fig.savefig(os.path.join(CHARTS_DIR, filename), dpi=200, bbox_inches="tight")
    fig.savefig(os.path.join(MID_DIR, filename), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[CHART] Generated {filename}")


def holm_adjust(p_values) -> np.ndarray:
    """Compute Holm-Bonferroni step-down adjusted p-values."""
    pvals = np.asarray(p_values, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = pvals[idx] * (m - rank)
        running_max = max(running_max, val)
        adjusted[idx] = min(1.0, running_max)
    return adjusted


# ==============================================================================
# 2. DATASET LOADING WITH ERROR HANDLING
# ==============================================================================
def load_csv_safe(filepath: str, dataset_name: str) -> pd.DataFrame:
    """Safely load a CSV dataset with explicit file and read error handling."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Required file for {dataset_name} not found at: {filepath}"
        )
    try:
        df = pd.read_csv(filepath, low_memory=False)
        if df.empty:
            raise ValueError(f"{dataset_name} loaded as an empty DataFrame.")
        print(f"[OK] Loaded {dataset_name}: {df.shape[0]:,} rows x {df.shape[1]} cols")
        return df
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError) as exc:
        print(f"[ERROR] Failed to read {dataset_name}: {exc}", file=sys.stderr)
        raise


df1_raw = load_csv_safe(RAW_D1_PATH, "Hotel Booking Demand")
df2_raw = load_csv_safe(RAW_D2_PATH, "Singapore Hotel Statistics by Tier")

summary = {"dataset1": {}, "dataset2": {}}

# ==============================================================================
# 3 & 4. INITIAL INSPECTION & DATA QUALITY ASSESSMENT
# ==============================================================================
def inspect_dataset(df: pd.DataFrame) -> dict:
    missing_counts = df.isna().sum()
    missing_pct = (missing_counts / len(df) * 100).round(3)
    return {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "total_missing_cells": int(missing_counts.sum()),
        "missing_by_col": {
            col: {"count": int(missing_counts[col]), "pct": float(missing_pct[col])}
            for col in df.columns if missing_counts[col] > 0
        },
        "exact_duplicates": int(df.duplicated().sum()),
        "exact_duplicates_pct": round(float(df.duplicated().mean() * 100), 2),
    }

summary["dataset1"]["initial"] = inspect_dataset(df1_raw)
summary["dataset2"]["initial"] = inspect_dataset(df2_raw)

# ==============================================================================
# 5, 6, 7 & 8. CLEANING, DUPLICATE FLAGGING, OUTLIERS & FEATURE ENGINEERING
# ==============================================================================
df1 = df1_raw.copy()

# Create binary missingness indicators BEFORE imputing identifier fields
# (0 = No agent/company ID recorded; does not assume booking channel or customer type)
df1["has_agent_id"] = df1["agent"].notna().astype(int)
df1["has_company_id"] = df1["company"].notna().astype(int)

df1["children"] = df1["children"].fillna(df1["children"].median()).astype(int)
df1["country"] = df1["country"].fillna("Unknown").str.strip()
df1["agent"] = df1["agent"].fillna(0).astype(int)
df1["company"] = df1["company"].fillna(0).astype(int)

# Remove physically impossible records (180 zero-guest, 1 negative ADR, 1 €5,400 error)
df1["total_guests"] = df1["adults"] + df1["children"] + df1["babies"]
df1 = df1[(df1["total_guests"] > 0) & (df1["adr"] >= 0) & (df1["adr"] <= 1000)].copy()

# Flag exact duplicates in cleaned dataset (31,980 flagged after invalid-record removal)
df1["is_exact_duplicate"] = df1.duplicated(keep="first").astype(int)

# Standardize categories and parse dates
df1["meal"] = df1["meal"].astype(str).str.strip().replace({"Undefined": "SC"})
for col in ["hotel", "market_segment", "distribution_channel", "deposit_type",
            "customer_type", "reservation_status", "reserved_room_type", "assigned_room_type"]:
    df1[col] = df1[col].astype(str).str.strip()

df1["arrival_month_num"] = df1["arrival_date_month"].map(MONTH_TO_NUM)
df1["arrival_date"] = pd.to_datetime(
    dict(
        year=df1["arrival_date_year"],
        month=df1["arrival_month_num"],
        day=df1["arrival_date_day_of_month"],
    ),
    errors="coerce",
)
df1["reservation_status_date"] = pd.to_datetime(
    df1["reservation_status_date"], errors="coerce"
)

def map_season(month_num: int) -> str:
    if month_num in (12, 1, 2):
        return "Winter"
    if month_num in (3, 4, 5):
        return "Spring"
    if month_num in (6, 7, 8):
        return "Summer"
    return "Autumn"

df1["season"] = df1["arrival_month_num"].map(map_season)
df1["arrival_weekday"] = df1["arrival_date"].dt.day_name()
df1["total_nights"] = df1["stays_in_weekend_nights"] + df1["stays_in_week_nights"]
# Potential room value (not realized revenue, as canceled/no-show rows are included)
df1["estimated_booking_value"] = (df1["adr"] * df1["total_nights"]).round(2)
df1["room_assigned_diff"] = (
    df1["reserved_room_type"] != df1["assigned_room_type"]
).astype(int)
df1["lead_time_bucket"] = pd.cut(
    df1["lead_time"],
    bins=[-1, 7, 30, 90, 180, 365, 1000],
    labels=["0-7d", "8-30d", "31-90d", "91-180d", "181-365d", ">365d"],
)

# Clean Dataset 2 (Singapore Hotel Statistics by Tier)
df2 = df2_raw.copy()
df2["period_date"] = pd.to_datetime(df2["period"] + "-01", format="%Y-%m-%d")
df2["year"] = df2["period_date"].dt.year
df2["month_num"] = df2["period_date"].dt.month
df2["month_name"] = df2["period_date"].dt.month_name()
df2["quarter"] = "Q" + df2["period_date"].dt.quarter.astype(str)
df2["tier"] = df2["tier"].str.strip().str.title()
df2["calc_revpar"] = ((df2["aor"] / 100.0) * df2["arr"]).round(2)
df2["revpar_variance"] = (df2["revpar"] - df2["calc_revpar"]).round(2)
df2 = df2.sort_values(["period_date", "tier"]).reset_index(drop=True)

# Outlier detection (IQR & Z-score)
def outlier_stats(series: pd.Series) -> dict:
    q1, q3 = float(series.quantile(0.25)), float(series.quantile(0.75))
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    iqr_cnt = int(((series < lower) | (series > upper)).sum())
    z_cnt = int((np.abs(stats.zscore(series, nan_policy="omit")) > 3).sum())
    return {
        "q1": round(q1, 2), "median": round(float(series.median()), 2),
        "q3": round(q3, 2), "iqr": round(iqr, 2),
        "upper_fence": round(upper, 2),
        "iqr_outlier_count": iqr_cnt,
        "iqr_outlier_pct": round(iqr_cnt / len(series) * 100, 2),
        "z3_outlier_count": z_cnt,
        "z3_outlier_pct": round(z_cnt / len(series) * 100, 2),
    }

d1_outliers = {
    "adr": outlier_stats(df1["adr"]),
    "lead_time": outlier_stats(df1["lead_time"]),
    "total_nights": outlier_stats(df1["total_nights"]),
}
summary["dataset1"]["outliers"] = d1_outliers
summary["dataset1"]["cleaned_duplicates_flagged"] = int(df1["is_exact_duplicate"].sum())

# Export cleaned CSVs
df1.to_csv(CLEAN_D1_PATH, index=False)
df2.to_csv(CLEAN_D2_PATH, index=False)
print(f"[OK] Exported {CLEAN_D1_PATH} ({df1.shape[0]:,} x {df1.shape[1]})")
print(f"[OK] Exported {CLEAN_D2_PATH} ({df2.shape[0]:,} x {df2.shape[1]})")

# ==============================================================================
# 9. STATISTICAL TESTING (MANN-WHITNEY U + FRIEDMAN + WILCOXON + HOLM)
# ==============================================================================
def mannwhitney_with_effect(sample1: pd.Series, sample2: pd.Series,
                            label1: str, label2: str) -> dict:
    """Two-sided Mann-Whitney U test with rank-biserial correlation effect size."""
    n1, n2 = len(sample1), len(sample2)
    u_stat, p_val = stats.mannwhitneyu(sample1, sample2, alternative="two-sided")
    # Rank-biserial correlation using the U statistic for the first sample:
    # r_rb = (2 * U1 / (n1 * n2)) - 1
    r_rb = (2.0 * u_stat) / (n1 * n2) - 1.0
    return {
        "group1": label1, "n1": int(n1),
        "group2": label2, "n2": int(n2),
        "U1": float(u_stat), "p_value": float(p_val),
        "rank_biserial_r": round(float(r_rb), 3),
    }

mw_adr = mannwhitney_with_effect(
    df1.loc[df1["hotel"] == "City Hotel", "adr"],
    df1.loc[df1["hotel"] == "Resort Hotel", "adr"],
    "City Hotel", "Resort Hotel",
)
mw_lt = mannwhitney_with_effect(
    df1.loc[df1["is_canceled"] == 1, "lead_time"],
    df1.loc[df1["is_canceled"] == 0, "lead_time"],
    "Canceled/No-Show", "Checked-Out",
)
summary["dataset1"]["statistical_tests"] = {
    "mannwhitney_adr": mw_adr,
    "mannwhitney_lead_time": mw_lt,
}

# Matched-sample Friedman test across Singapore hotel tiers (36 matched months)
wide_revpar = df2.pivot(index="period", columns="tier", values="revpar")[TIER_ORDER].dropna()
f_stat, f_p = stats.friedmanchisquare(*(wide_revpar[t] for t in TIER_ORDER))
kendall_w = f_stat / (len(wide_revpar) * (len(TIER_ORDER) - 1))

# Post-hoc pairwise Wilcoxon signed-rank tests with Holm correction
pairs = list(itertools.combinations(TIER_ORDER, 2))
raw_pvals, w_stats, med_diffs = [], [], []
for t1, t2 in pairs:
    res = stats.wilcoxon(wide_revpar[t1], wide_revpar[t2])
    w_stats.append(float(res.statistic))
    raw_pvals.append(float(res.pvalue))
    med_diffs.append(round(float((wide_revpar[t1] - wide_revpar[t2]).median()), 2))
holm_pvals = holm_adjust(raw_pvals)

wilcoxon_results = {
    f"{t1} vs {t2}": {
        "n_matched_months": int(len(wide_revpar)),
        "W_stat": w,
        "median_diff_sgd": md,
        "p_raw": float(f"{rp:.3e}"),
        "p_holm": float(f"{hp:.3e}"),
        "significant_0.05": bool(hp < 0.05),
    }
    for (t1, t2), w, md, rp, hp in zip(pairs, w_stats, med_diffs, raw_pvals, holm_pvals)
}
summary["dataset2"]["statistical_tests"] = {
    "friedman_revpar_by_tier": {
        "n_matched_months": int(len(wide_revpar)),
        "k_tiers": len(TIER_ORDER),
        "chi2_F": round(float(f_stat), 2),
        "p_value": float(f"{f_p:.3e}"),
        "kendalls_W": round(float(kendall_w), 3),
    },
    "wilcoxon_posthoc_holm": wilcoxon_results,
}

# ==============================================================================
# 10. GENERATE ALL 9 EXPLORATORY VISUALIZATIONS
# ==============================================================================
# Figure 1: Missing-value distribution in Raw Dataset 1
fig, ax = plt.subplots(figsize=(6.5, 3.4))
miss_s = (df1_raw.isna().sum() / len(df1_raw) * 100)
miss_s = miss_s[miss_s > 0].sort_values()
bars = ax.barh(miss_s.index, miss_s.values, color=[SLATE, TEAL, AMBER, NAVY][:len(miss_s)], height=0.55)
for bar, col in zip(bars, miss_s.index):
    cnt = int(df1_raw[col].isna().sum())
    val = bar.get_width()
    ax.text(val + 1.2, bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}% ({cnt:,})", va="center", fontsize=9.5, fontweight="bold", color="#1F2933")
ax.set_xlim(0, 118)
ax.set_xlabel("Missing Values (% of 119,390 Raw Records)")
ax.set_title("Missing-Value Distribution in Raw Hotel Booking Demand Dataset")
style_axes(ax, grid_axis="x")
save_fig(fig, "fig01_missing_values.png")

# Figure 2: ADR Distribution & Outlier Detection by Hotel Type (Cleaned)
fig, ax = plt.subplots(figsize=(6.5, 3.6))
sns.boxplot(
    data=df1, x="hotel", y="adr", hue="hotel", legend=False,
    palette={"City Hotel": NAVY, "Resort Hotel": TEAL},
    width=0.45, fliersize=2.5,
    flierprops={"alpha": 0.35, "markerfacecolor": CORAL, "markeredgecolor": "none"},
    ax=ax,
)
ax.axhline(d1_outliers["adr"]["upper_fence"], color=CORAL, linestyle="--", linewidth=1.2,
           label=f"Overall Pooled IQR Upper Fence (€{d1_outliers['adr']['upper_fence']:.2f})")
ax.set_xlabel("Hotel Category")
ax.set_ylabel("Average Daily Rate (ADR, EUR)")
ax.set_title("ADR Distribution and IQR Outlier Threshold by Hotel Type (Cleaned)")
ax.legend(loc="upper right", frameon=False)
ax.margins(y=0.12)
style_axes(ax, grid_axis="y")
save_fig(fig, "fig02_adr_outliers_boxplot.png")

# Figure 3: Normalized Monthly Booking Demand by Hotel Type (Mean per Year)
monthly_hotel_norm = (
    df1.groupby(["hotel", "arrival_date_year", "arrival_date_month"])
    .size().groupby(["hotel", "arrival_date_month"]).mean()
    .unstack(0).reindex(MONTH_ORDER)
)
fig, ax = plt.subplots(figsize=(6.5, 3.6))
short_months = [m[:3] for m in MONTH_ORDER]
x = np.arange(12)
ax.plot(x, monthly_hotel_norm["City Hotel"].values, marker="o", linewidth=2.2, color=NAVY, label="City Hotel")
ax.plot(x, monthly_hotel_norm["Resort Hotel"].values, marker="s", linewidth=2.2, color=TEAL, label="Resort Hotel")
ax.set_xticks(x)
ax.set_xticklabels(short_months)
ax.set_ylabel("Mean Bookings / Year")
ax.set_xlabel("Arrival Month (Normalized Across 2015–2017)")
ax.set_title("Normalized Monthly Booking Demand by Hotel Type (Mean per Year)", pad=12)
ax.legend(bbox_to_anchor=(0.5, 1.13), loc="lower center", ncol=2, frameon=False)
ax.margins(y=0.15)
style_axes(ax, grid_axis="y")
save_fig(fig, "fig03_monthly_booking_trends.png")

# Figure 4: Cancellation/No-Show Rate by Lead Time Bucket
lt_cancel = (
    df1.groupby("lead_time_bucket", observed=False)["is_canceled"]
    .agg(["count", "mean"])
    .assign(cancel_pct=lambda d: (d["mean"] * 100).round(2))
)
fig, ax = plt.subplots(figsize=(6.5, 3.6))
lt_vals = lt_cancel["cancel_pct"].values
bars = ax.bar([str(k) for k in lt_cancel.index], lt_vals,
              color=[TEAL if v < 30 else (AMBER if v < 50 else CORAL) for v in lt_vals], width=0.58)
for bar, val in zip(bars, lt_vals):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#1F2933")
ax.set_ylim(0, 82)
ax.set_xlabel("Booking Lead Time Bucket (Days Before Arrival)")
ax.set_ylabel("Cancellation / No-Show Rate (%)")
ax.set_title("Cancellation / No-Show Rate Increases Sharply With Lead Time")
style_axes(ax, grid_axis="y")
save_fig(fig, "fig04_cancellation_by_leadtime.png")

# Figure 5: Monthly Average Daily Rate (ADR) by Hotel Type
monthly_adr = (
    df1.groupby(["arrival_month_num", "hotel"])["adr"].mean().unstack()
    .reindex(range(1, 13))
)
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.plot(x, monthly_adr["City Hotel"].values, marker="o", linewidth=2.2, color=NAVY, label="City Hotel")
ax.plot(x, monthly_adr["Resort Hotel"].values, marker="s", linewidth=2.2, color=AMBER, label="Resort Hotel")
ax.set_xticks(x)
ax.set_xticklabels(short_months)
ax.set_ylabel("Mean ADR (EUR)")
ax.set_xlabel("Arrival Month")
ax.set_title("Monthly Average Daily Rate (ADR): Resort Surge vs. City Stability", pad=12)
ax.legend(bbox_to_anchor=(0.5, 1.13), loc="lower center", ncol=2, frameon=False)
ax.margins(y=0.16)
style_axes(ax, grid_axis="y")
save_fig(fig, "fig05_adr_by_hotel_and_month.png")

# Figure 6: Cancellation/No-Show Rate by Market Segment (Top 6)
seg_stats = (
    df1.groupby("market_segment")
    .agg(bookings=("is_canceled", "count"), cancel_rate=("is_canceled", "mean"))
    .sort_values("bookings", ascending=False)
)
top6_seg = seg_stats.head(6).sort_values("cancel_rate")
fig, ax = plt.subplots(figsize=(6.5, 3.6))
seg_vals = (top6_seg["cancel_rate"] * 100).values
bars = ax.barh(top6_seg.index, seg_vals,
               color=[TEAL if v < 25 else (AMBER if v < 45 else CORAL) for v in seg_vals], height=0.58)
for bar, (_, row) in zip(bars, top6_seg.iterrows()):
    val = row["cancel_rate"] * 100
    ax.text(val + 1.0, bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}% (n={int(row['bookings']):,})", va="center", fontsize=9.2, fontweight="bold", color="#1F2933")
ax.set_xlim(0, 82)
ax.set_xlabel("Cancellation / No-Show Rate (%)")
ax.set_title("Cancellation / No-Show Rate Across Major Market Segments (Top 6)")
style_axes(ax, grid_axis="x")
save_fig(fig, "fig06_cancellation_by_segment.png")

# Figure 7: Correlation Heatmap (Dataset 1)
corr_cols = [
    "is_canceled", "lead_time", "adr", "total_nights", "total_guests",
    "booking_changes", "previous_cancellations",
    "total_of_special_requests", "days_in_waiting_list",
]
corr_mat = df1[corr_cols].corr().round(3)
fig, ax = plt.subplots(figsize=(6.5, 4.8))
short_labels = [
    "Canceled", "Lead Time", "ADR", "Total Nights", "Guests",
    "Changes", "Prev Cancels", "Special Req", "Wait Days",
]
mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
sns.heatmap(
    corr_mat, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
    vmin=-0.5, vmax=0.5, square=True, linewidths=0.5,
    xticklabels=short_labels, yticklabels=short_labels,
    cbar_kws={"shrink": 0.78, "label": "Pearson r"},
    annot_kws={"size": 8.5}, ax=ax,
)
ax.set_title("Correlation Heatmap of Key Numerical Hospitality Metrics")
plt.xticks(rotation=35, ha="right")
plt.yticks(rotation=0)
save_fig(fig, "fig07_correlation_heatmap.png")

# Figure 8: Singapore Monthly RevPAR Trends by Hotel Tier (2013–2015)
tier_colors = {"Luxury": NAVY, "Upscale": TEAL, "Mid-Tier": AMBER, "Economy": SLATE}
fig, ax = plt.subplots(figsize=(6.5, 3.7))
for t in TIER_ORDER:
    sub = df2[df2["tier"] == t]
    ax.plot(sub["period_date"], sub["revpar"], linewidth=2.0, label=t, color=tier_colors[t])
ax.set_ylabel("RevPAR (SGD / S$)")
ax.set_xlabel("Month (2013 – 2015)")
ax.set_title("Singapore Monthly Hotel RevPAR Trends by Tier (2013–2015)", pad=12)
ax.legend(bbox_to_anchor=(0.5, 1.13), loc="lower center", ncol=4, frameon=False)
ax.margins(y=0.14)
style_axes(ax, grid_axis="y")
plt.xticks(rotation=25, ha="right")
save_fig(fig, "fig08_singapore_revpar_by_tier.png")

# Figure 9: Singapore Occupancy Rate vs. Average Room Rate by Tier (Scatter)
fig, ax = plt.subplots(figsize=(6.5, 3.6))
for t in TIER_ORDER:
    sub = df2[df2["tier"] == t]
    ax.scatter(sub["aor"], sub["arr"], s=42, alpha=0.8, label=t,
               color=tier_colors[t], edgecolors="white", linewidth=0.5)
ax.set_xlabel("Standard Average Occupancy Rate (AOR, %)")
ax.set_ylabel("Standard Average Room Rate (ARR, S$)")
ax.set_title("Singapore Hotels: Occupancy Rate vs. Average Room Rate by Tier", pad=12)
ax.legend(bbox_to_anchor=(0.5, 1.13), loc="lower center", ncol=4, frameon=False)
ax.margins(x=0.08, y=0.12)
style_axes(ax, grid_axis="both")
save_fig(fig, "fig09_singapore_aor_vs_arr.png")

# Package all 9 freshly generated charts into Hospitality_EDA_Charts.zip
zip_path = os.path.join(BASE_OUT_DIR, "Hospitality_EDA_Charts.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for fname in sorted(os.listdir(CHARTS_DIR)):
        if fname.endswith(".png"):
            zf.write(os.path.join(CHARTS_DIR, fname), arcname=fname)
print(f"[OK] Packaged 9 freshly generated charts into {zip_path}")

with open(SUMMARY_JSON_PATH, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print("[OK] Full pipeline completed successfully.")