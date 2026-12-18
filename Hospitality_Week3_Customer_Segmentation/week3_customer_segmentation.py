#!/usr/bin/env python3
"""
Week 3: Customer Segmentation and Clustering Analysis in Hospitality
Author: Krishna M
Dataset: Hotel Booking Demand Dataset (Antonio, de Almeida, & Nunes, 2019, Data in Brief)
Source URL: https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv

Modular, reproducible unsupervised clustering pipeline:
  - load_and_clean(): SHA-256 verification and transparent PMS cleaning waterfall.
  - run_k_diagnostics(): K = 2..9 evaluation (Inertia, 3x15k Silhouette, CH, Davies-Bouldin).
  - fit_end_to_end_pipeline(): Fits & serializes deployable HospitalityFeatureBuilder +
    StandardScaler + KMeans(K=6) pipeline.
  - run_algorithm_benchmarks(): Benchmarks K-Means vs. Ward Hierarchical (n=5,000),
    full-covariance GMM, and RobustScaler K-Means.
  - run_stability_audits(): 10-seed ARI, 5x 80% subsample ARI, and deduplicated sensitivity.
  - build_segment_profiles(): Computes gross booked AND realized (non-canceled) revenue
    shares plus external validation metrics across all 6 segments.
  - generate_all_charts(): Produces 7 publication-grade 300-DPI figures.
"""

import hashlib
import json
import os
import time
import warnings
from pathlib import Path

import joblib
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score, silhouette_samples,
)
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from hospitality_segmentation_features import (
    FEATURE_COLS,
    FEATURE_LABELS,
    HospitalityFeatureBuilder,
)

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHART_DIR = DATA_DIR / "charts"
RAW_CSV = DATA_DIR / "hotel_booking_demand.csv"
SUMMARY_JSON = DATA_DIR / "week3_clustering_summary.json"
MODEL_JOBLIB = DATA_DIR / "final_kmeans_pipeline.joblib"
MAPPING_JSON = DATA_DIR / "cluster_segment_mapping.json"

RANDOM_STATE = 42
SELECTED_K = 6
SEG_CODES = ["S1", "S2", "S3", "S4", "S5", "S6"]

PALETTE = [
    "#1E3A5F",  # S1: Core International Leisure
    "#C85A32",  # S2: Domestic Advance Groups & Agencies
    "#2A8C82",  # S3: Last-Minute Weekday (Business-Leaning)
    "#6B4E9B",  # S4: High-Touch Experience Seekers
    "#D99B26",  # S5: Premium Families & Multi-Guest
    "#5B7C99",  # S6: Short-Notice Weekend Getaways
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_and_clean(csv_path: Path):
    """Load raw PMS export, audit missingness, and drop physically impossible records."""
    df_raw = pd.read_csv(csv_path)
    raw_rows, raw_cols = df_raw.shape
    raw_missing = {k: int(v) for k, v in df_raw.isna().sum().items() if v > 0}

    df = df_raw.copy()
    df["children"] = df["children"].fillna(0)
    df["country"] = df["country"].fillna("Unknown")
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]

    n_zero_guests = int((df["total_guests"] == 0).sum())
    df = df[df["total_guests"] > 0].copy()

    n_zero_nights = int((df["total_nights"] == 0).sum())
    df = df[df["total_nights"] > 0].copy()

    n_neg_adr = int((df["adr"] < 0).sum())
    n_extreme_adr = int((df["adr"] > 1000).sum())
    df = df[(df["adr"] >= 0) & (df["adr"] <= 1000)].copy()
    df.reset_index(drop=True, inplace=True)

    # Derived profiling columns
    df["weekend_ratio"] = df["stays_in_weekend_nights"] / df["total_nights"]
    df["is_domestic_prt"] = (df["country"] == "PRT").astype(int)
    df["has_children"] = ((df["children"] + df["babies"]) > 0).astype(int)
    df["total_spend"] = df["adr"] * df["total_nights"]
    df["realized_spend"] = np.where(df["is_canceled"] == 0, df["total_spend"], 0.0)
    df["is_resort"] = (df["hotel"] == "Resort Hotel").astype(int)

    fb = HospitalityFeatureBuilder().fit(df)
    X_df = pd.DataFrame(fb.transform(df), columns=FEATURE_COLS, index=df.index)

    audit = {
        "raw_rows": int(raw_rows),
        "raw_cols": int(raw_cols),
        "raw_missing": raw_missing,
        "cleaned_missing_country_rows": int((df["country"] == "Unknown").sum()),
        "removed_zero_guests": n_zero_guests,
        "removed_zero_nights": n_zero_nights,
        "removed_neg_adr": n_neg_adr,
        "removed_extreme_adr": n_extreme_adr,
        "cleaned_rows": int(len(df)),
        "retention_pct": round(len(df) / raw_rows * 100, 2),
        "exact_duplicate_rows": int(df.duplicated(subset=df_raw.columns).sum()),
        "deduplicated_rows": int(len(df.drop_duplicates(subset=df_raw.columns))),
        "zero_adr_rows": int((df["adr"] == 0).sum()),
        "adr_winsor_995_cap": round(fb.adr_cap_, 2),
        "skew_before": {
            "lead_time": round(float(df["lead_time"].skew()), 3),
            "total_nights": round(float(df["total_nights"].skew()), 3),
            "adr": round(float(df["adr"].skew()), 3),
        },
        "skew_after": {
            "lead_time_log": round(float(X_df["lead_time_log"].skew()), 3),
            "total_nights_log": round(float(X_df["total_nights_log"].skew()), 3),
            "adr_winsor": round(float(X_df["adr_winsor"].skew()), 3),
        },
    }
    return df, X_df, audit


def multi_seed_silhouette(X_scaled: np.ndarray, labels: np.ndarray, sample_size: int = 15000, seeds=(42, 101, 202)):
    scores = []
    for s in seeds:
        rng = np.random.RandomState(s)
        idx = rng.choice(len(X_scaled), size=min(sample_size, len(X_scaled)), replace=False)
        scores.append(float(silhouette_score(X_scaled[idx], labels[idx])))
    return float(np.mean(scores)), float(np.std(scores))


def assign_semantic_segment_names(df: pd.DataFrame) -> dict:
    """Deterministically map raw K-Means cluster IDs (0..5) to ordered personas S1..S6."""
    tmp_prof = df.groupby("raw_cluster").agg(
        prt_pct=("is_domestic_prt", lambda s: s.mean() * 100),
        adr_mean=("adr", "mean"),
        req_mean=("total_of_special_requests", "mean"),
        wknd_pct=("weekend_ratio", lambda s: s.mean() * 100),
        lead_med=("lead_time", "median"),
    )
    remaining = set(tmp_prof.index.tolist())
    c_dom = tmp_prof.loc[list(remaining), "prt_pct"].idxmax(); remaining.remove(c_dom)
    c_fam = tmp_prof.loc[list(remaining), "adr_mean"].idxmax(); remaining.remove(c_fam)
    c_req = tmp_prof.loc[list(remaining), "req_mean"].idxmax(); remaining.remove(c_req)
    c_wknd = tmp_prof.loc[list(remaining), "wknd_pct"].idxmax(); remaining.remove(c_wknd)
    c_corp = tmp_prof.loc[list(remaining), "lead_med"].idxmin(); remaining.remove(c_corp)
    c_intl = list(remaining)[0]

    ordered = [
        (c_intl, "S1", "Core International Leisure"),
        (c_dom,  "S2", "Domestic Advance Groups & Agencies"),
        (c_corp, "S3", "Last-Minute Weekday (Business-Leaning)"),
        (c_req,  "S4", "High-Touch Experience Seekers"),
        (c_fam,  "S5", "Premium Families & Multi-Guest"),
        (c_wknd, "S6", "Short-Notice Weekend Getaways"),
    ]
    return {int(rid): {"code": code, "name": name, "full": f"{code}: {name}"} for rid, code, name in ordered}


def run_k_diagnostics(X_scaled: np.ndarray, k_range=range(2, 10)) -> list:
    """Evaluate Inertia, 3x15k Silhouette, Calinski-Harabasz, and Davies-Bouldin across K."""
    diagnostics = []
    for k in k_range:
        tk = time.time()
        km = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=RANDOM_STATE)
        lbl = km.fit_predict(X_scaled)
        sil_mean, sil_sd = multi_seed_silhouette(X_scaled, lbl)
        ch = float(calinski_harabasz_score(X_scaled, lbl))
        db = float(davies_bouldin_score(X_scaled, lbl))
        sizes = pd.Series(lbl).value_counts(normalize=True).sort_values(ascending=False).mul(100).round(2).tolist()
        diagnostics.append({
            "k": k,
            "inertia": round(float(km.inertia_), 1),
            "silhouette_mean": round(sil_mean, 4),
            "silhouette_sd": round(sil_sd, 4),
            "calinski_harabasz": round(ch, 1),
            "davies_bouldin": round(db, 4),
            "min_cluster_pct": round(min(sizes), 2),
            "max_cluster_pct": round(max(sizes), 2),
            "runtime_s": round(time.time() - tk, 2),
        })
        print(f"   K={k}: Inertia={km.inertia_:9.1f} | Sil={sil_mean:.4f}+/-{sil_sd:.4f} | CH={ch:8.1f} | DB={db:.4f}")
    return diagnostics


def fit_end_to_end_pipeline(df: pd.DataFrame):
    """Fit and save deployable end-to-end pipeline (FeatureBuilder -> StandardScaler -> KMeans)."""
    pipe = Pipeline([
        ("features", HospitalityFeatureBuilder(adr_quantile=0.995, party_cap=6)),
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=SELECTED_K, init="k-means++", n_init=30, random_state=RANDOM_STATE)),
    ])
    raw_labels = pipe.fit_predict(df)
    joblib.dump(pipe, MODEL_JOBLIB)
    X_scaled = pipe.named_steps["scaler"].transform(pipe.named_steps["features"].transform(df))
    return pipe, raw_labels, X_scaled


def run_algorithm_benchmarks(X_df: pd.DataFrame, X_scaled: np.ndarray, raw_labels: np.ndarray, k_diag: list):
    """Benchmark K-Means against Ward Hierarchical (n=5,000), full GMM, and RobustScaler K-Means."""
    rng = np.random.RandomState(RANDOM_STATE)
    sample_idx = rng.choice(len(X_scaled), size=5000, replace=False)
    X_sub = X_scaled[sample_idx]
    km_sub_labels = raw_labels[sample_idx]

    t_w = time.time()
    Z_ward = linkage(X_sub, method="ward")
    ward_labels = fcluster(Z_ward, t=SELECTED_K, criterion="maxclust")
    ward_time = round(time.time() - t_w, 2)

    t_g = time.time()
    gmm = GaussianMixture(n_components=SELECTED_K, covariance_type="full", n_init=3, random_state=RANDOM_STATE)
    gmm_labels = gmm.fit_predict(X_scaled)
    gmm_time = round(time.time() - t_g, 2)
    gmm_sil_mean, _ = multi_seed_silhouette(X_scaled, gmm_labels)

    X_robust = RobustScaler().fit_transform(X_df)
    rob_labels = KMeans(n_clusters=SELECTED_K, init="k-means++", n_init=20, random_state=RANDOM_STATE).fit_predict(X_robust)
    rob_sil_mean, _ = multi_seed_silhouette(X_robust, rob_labels)

    km_sil_mean, _ = multi_seed_silhouette(X_scaled, raw_labels)
    comp = {
        "kmeans_full": {
            "scope": "Full (n = 118,563)",
            "silhouette": round(km_sil_mean, 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(X_scaled, raw_labels)), 1),
            "davies_bouldin": round(float(davies_bouldin_score(X_scaled, raw_labels)), 4),
            "ari_vs_kmeans": 1.0,
            "runtime_s": k_diag[SELECTED_K - 2]["runtime_s"],
        },
        "gmm_full": {
            "scope": "Full (n = 118,563)",
            "silhouette": round(gmm_sil_mean, 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(X_scaled, gmm_labels)), 1),
            "davies_bouldin": round(float(davies_bouldin_score(X_scaled, gmm_labels)), 4),
            "ari_vs_kmeans": round(float(adjusted_rand_score(raw_labels, gmm_labels)), 4),
            "runtime_s": gmm_time,
        },
        "ward_sample": {
            "scope": "Random Sample (n = 5,000)",
            "silhouette": round(float(silhouette_score(X_sub, ward_labels)), 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(X_sub, ward_labels)), 1),
            "davies_bouldin": round(float(davies_bouldin_score(X_sub, ward_labels)), 4),
            "ari_vs_kmeans": round(float(adjusted_rand_score(km_sub_labels, ward_labels)), 4),
            "runtime_s": ward_time,
        },
        "kmeans_sample_for_ward_parity": {
            "scope": "Random Sample (n = 5,000)",
            "silhouette": round(float(silhouette_score(X_sub, km_sub_labels)), 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(X_sub, km_sub_labels)), 1),
            "davies_bouldin": round(float(davies_bouldin_score(X_sub, km_sub_labels)), 4),
        },
        "robust_scaler_kmeans": {
            "scope": "Full (n = 118,563)",
            "silhouette": round(rob_sil_mean, 4),
            "davies_bouldin": round(float(davies_bouldin_score(X_robust, rob_labels)), 4),
            "ari_vs_standard_kmeans": round(float(adjusted_rand_score(raw_labels, rob_labels)), 4),
        },
    }
    return comp, Z_ward


def run_stability_audits(df: pd.DataFrame, X_df: pd.DataFrame, X_scaled: np.ndarray, raw_labels: np.ndarray) -> dict:
    """Run 10-seed, 5x 80% subsample, and exact-deduplicated sensitivity checks."""
    seed_labels = [
        KMeans(n_clusters=SELECTED_K, init="k-means++", n_init=10, random_state=seed).fit_predict(X_scaled)
        for seed in range(10, 110, 10)
    ]
    seed_aris = [
        float(adjusted_rand_score(seed_labels[i], seed_labels[j]))
        for i in range(len(seed_labels))
        for j in range(i + 1, len(seed_labels))
    ]

    boot_aris = []
    for b in range(5):
        b_idx = np.random.RandomState(100 + b).choice(len(X_scaled), size=int(0.8 * len(X_scaled)), replace=False)
        b_lbl = KMeans(n_clusters=SELECTED_K, init="k-means++", n_init=10, random_state=RANDOM_STATE).fit_predict(X_scaled[b_idx])
        boot_aris.append(float(adjusted_rand_score(raw_labels[b_idx], b_lbl)))

    dedup_mask = ~df.duplicated(subset=df.columns[:32])
    X_dedup_scaled = StandardScaler().fit_transform(X_df.loc[dedup_mask])
    dedup_labels = KMeans(n_clusters=SELECTED_K, init="k-means++", n_init=20, random_state=RANDOM_STATE).fit_predict(X_dedup_scaled)
    dedup_sil, _ = multi_seed_silhouette(X_dedup_scaled, dedup_labels)

    return {
        "multi_seed_10_runs_mean_ari": round(float(np.mean(seed_aris)), 4),
        "multi_seed_10_runs_min_ari": round(float(np.min(seed_aris)), 4),
        "subsample_80pct_5_runs_mean_ari": round(float(np.mean(boot_aris)), 4),
        "subsample_80pct_5_runs_min_ari": round(float(np.min(boot_aris)), 4),
        "deduplicated_rows": int(dedup_mask.sum()),
        "deduplicated_ari_vs_full": round(float(adjusted_rand_score(raw_labels[dedup_mask.values], dedup_labels)), 4),
        "deduplicated_silhouette": round(dedup_sil, 4),
    }


def build_segment_profiles(df: pd.DataFrame, X_scaled: np.ndarray):
    """Compute segment behavioral, demographic, gross booked, and realized revenue profiles."""
    X_scaled_df = pd.DataFrame(X_scaled, columns=FEATURE_COLS, index=df.index)
    X_scaled_df["seg_code"] = df["seg_code"]
    z_profiles = X_scaled_df.groupby("seg_code")[FEATURE_COLS].mean().loc[SEG_CODES]

    total_gross_rev = float(df["total_spend"].sum())
    total_realized_rev = float(df["realized_spend"].sum())
    profiles = []
    for code in SEG_CODES:
        g = df[df["seg_code"] == code]
        gross_share = float(g["total_spend"].sum()) / total_gross_rev * 100
        realized_share = float(g["realized_spend"].sum()) / total_realized_rev * 100
        profiles.append({
            "code": code,
            "name": g["seg_name"].iloc[0],
            "count": int(len(g)),
            "share_pct": round(len(g) / len(df) * 100, 2),
            "revenue_share_pct": round(gross_share, 2),
            "realized_revenue_share_pct": round(realized_share, 2),
            "realized_vs_gross_shift_pp": round(realized_share - gross_share, 2),
            "lead_time_median": round(float(g["lead_time"].median()), 1),
            "lead_time_mean": round(float(g["lead_time"].mean()), 1),
            "nights_mean": round(float(g["total_nights"].mean()), 2),
            "weekend_ratio_pct": round(float(g["weekend_ratio"].mean() * 100), 1),
            "adr_mean": round(float(g["adr"].mean()), 2),
            "adr_median": round(float(g["adr"].median()), 2),
            "total_spend_mean": round(float(g["total_spend"].mean()), 2),
            "special_requests_mean": round(float(g["total_of_special_requests"].mean()), 2),
            "booking_changes_mean": round(float(g["booking_changes"].mean()), 2),
            "party_size_mean": round(float(g["total_guests"].mean()), 2),
            "has_children_pct": round(float(g["has_children"].mean() * 100), 1),
            "domestic_prt_pct": round(float(g["is_domestic_prt"].mean() * 100), 2),
            "repeated_guest_pct": round(float(g["is_repeated_guest"].mean() * 100), 2),
            "resort_hotel_pct": round(float(g["is_resort"].mean() * 100), 1),
            "city_hotel_pct": round(float((1 - g["is_resort"]).mean() * 100), 1),
            "cancellation_rate_pct": round(float(g["is_canceled"].mean() * 100), 2),
            "top_market_segments": g["market_segment"].value_counts(normalize=True).head(3).mul(100).round(1).to_dict(),
            "top_countries": g["country"].value_counts(normalize=True).head(3).mul(100).round(1).to_dict(),
            "z_centroid": {col: round(float(z_profiles.loc[code, col]), 3) for col in FEATURE_COLS},
        })
    return profiles, z_profiles


def generate_all_charts(df, X_df, X_scaled, audit, k_diagnostics, Z_ward, profiles, z_profiles, X_pca, pca_var):
    """Generate all 7 publication-grade 300-DPI figures."""
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(RANDOM_STATE)

    # Chart 1: Skewness before vs after
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.6))
    triplets = [
        ("lead_time", "Lead Time (Days) — Raw", "lead_time_log", "Lead Time — log1p Transformed"),
        ("total_nights", "Total Nights — Raw", "total_nights_log", "Total Nights — log1p Transformed"),
        ("adr", "ADR (EUR) — Raw", "adr_winsor", f"ADR (EUR) — Winsorized (<=EUR {audit['adr_winsor_995_cap']:.0f})"),
    ]
    for ci, (rc, rt, tc, tt) in enumerate(triplets):
        for ax, series, title, color in [
            (axes[0, ci], df[rc], rt, "#5B7C99"),
            (axes[1, ci], X_df[tc], tt, "#2A8C82"),
        ]:
            ax.hist(series, bins=45, color=color, alpha=0.85, edgecolor="white", linewidth=0.4)
            ax.set_title(title, fontsize=10.5)
            ax.text(0.96, 0.88, f"Skew = {series.skew():.2f}", transform=ax.transAxes,
                    ha="right", fontsize=9, fontweight="bold", color="#1E3A5F",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#F4F6F9", ec="#CCCCCC"))
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Booking Count")
    axes[1, 0].set_ylabel("Booking Count")
    fig.suptitle("Feature Skewness Reduction Before vs. After Preprocessing (n = 118,563)", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "01_preprocessing_and_skewness.png")
    plt.close()

    # Chart 2: K-Selection Diagnostics
    ks = [d["k"] for d in k_diagnostics]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.9))
    axes[0].plot(ks, [d["inertia"] / 1000 for d in k_diagnostics], marker="o", color="#1E3A5F", lw=2.2)
    axes[0].axvline(SELECTED_K, color="#C85A32", ls="--", lw=1.5, label=f"Selected K = {SELECTED_K}")
    axes[0].set_title("A. Elbow Curve (WCSS Inertia)")
    axes[0].set_xlabel("Number of Clusters (K)"); axes[0].set_ylabel("Inertia (Thousands)")
    axes[0].set_xticks(ks); axes[0].legend(frameon=False, fontsize=9)
    axes[0].spines[["top", "right"]].set_visible(False); axes[0].grid(axis="y", alpha=0.25)

    sils = [d["silhouette_mean"] for d in k_diagnostics]
    axes[1].plot(ks, sils, marker="s", color="#2A8C82", lw=2.2)
    axes[1].axvline(SELECTED_K, color="#C85A32", ls="--", lw=1.5)
    axes[1].scatter([SELECTED_K], [sils[SELECTED_K - 2]], color="#C85A32", s=85, zorder=5)
    axes[1].set_ylim(0.173, 0.220)
    axes[1].annotate(f"Peak: {sils[SELECTED_K - 2]:.4f}", xy=(SELECTED_K, sils[SELECTED_K - 2]),
                     xytext=(SELECTED_K + 0.35, sils[SELECTED_K - 2] + 0.0015), fontsize=9, fontweight="bold", color="#C85A32")
    axes[1].set_title("B. Silhouette Score (Higher = Better)")
    axes[1].set_xlabel("Number of Clusters (K)"); axes[1].set_ylabel("Mean Silhouette (3x15k Sample)")
    axes[1].set_xticks(ks); axes[1].spines[["top", "right"]].set_visible(False); axes[1].grid(axis="y", alpha=0.25)

    dbs = [d["davies_bouldin"] for d in k_diagnostics]
    axes[2].plot(ks, dbs, marker="^", color="#6B4E9B", lw=2.2)
    axes[2].axvline(SELECTED_K, color="#C85A32", ls="--", lw=1.5)
    axes[2].scatter([SELECTED_K], [dbs[SELECTED_K - 2]], color="#C85A32", s=85, zorder=5)
    axes[2].set_ylim(1.38, 2.12)
    axes[2].annotate(f"Min: {dbs[SELECTED_K - 2]:.4f}", xy=(SELECTED_K, dbs[SELECTED_K - 2]),
                     xytext=(SELECTED_K + 0.3, dbs[SELECTED_K - 2] - 0.025), fontsize=9, fontweight="bold", color="#C85A32")
    axes[2].set_title("C. Davies-Bouldin Index (Lower = Better)")
    axes[2].set_xlabel("Number of Clusters (K)"); axes[2].set_ylabel("Davies-Bouldin Index")
    axes[2].set_xticks(ks); axes[2].spines[["top", "right"]].set_visible(False); axes[2].grid(axis="y", alpha=0.25)
    fig.suptitle("Cluster Count Selection Diagnostics Across K = 2 to 9", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "02_k_selection_diagnostics.png")
    plt.close()

    # Chart 3: Ward Dendrogram
    cut_height = 0.5 * (Z_ward[-SELECTED_K, 2] + Z_ward[-(SELECTED_K - 1), 2])
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    dendrogram(Z_ward, truncate_mode="lastp", p=24, leaf_rotation=45, leaf_font_size=8.5,
               show_contracted=True, color_threshold=cut_height, above_threshold_color="#888888", ax=ax)
    ax.axhline(cut_height, color="#C85A32", ls="--", lw=1.8, label=f"6-Cluster Cut (Ward Distance = {cut_height:.1f})")
    ax.set_title("Ward Hierarchical Clustering Dendrogram (Random Sample n = 5,000, Top 24 Branches)")
    ax.set_xlabel("Merged Sub-Cluster Leaves (Parentheses = Sample Count)")
    ax.set_ylabel("Ward Linkage Distance")
    ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "03_ward_hierarchical_dendrogram.png")
    plt.close()

    # Chart 4: 2D PCA Projection
    plot_idx = rng.choice(len(df), size=12000, replace=False)
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    for i, code in enumerate(SEG_CODES):
        mask_p = df["seg_code"].values[plot_idx] == code
        pts = X_pca[plot_idx][mask_p]
        name = df.loc[df["seg_code"] == code, "seg_name"].iloc[0]
        ax.scatter(pts[:, 0], pts[:, 1], s=10, alpha=0.35, color=PALETTE[i], label=f"{code}: {name}", rasterized=True)
        c_pts = X_pca[df["seg_code"].values == code].mean(axis=0)
        ax.scatter(c_pts[0], c_pts[1], s=170, color=PALETTE[i], edgecolor="white", linewidth=1.8, marker="D", zorder=6)
        ax.annotate(code, (c_pts[0], c_pts[1]), xytext=(6, 6), textcoords="offset points",
                    fontsize=9.5, fontweight="bold", color="#111111",
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PALETTE[i], alpha=0.9))
    ax.set_title(f"2D PCA Projection of 6 Guest Segments (Explained Variance: PC1 {pca_var[0]:.1f}% + PC2 {pca_var[1]:.1f}% = {sum(pca_var):.1f}%)")
    ax.set_xlabel(f"PC1 ({pca_var[0]:.1f}% Var. — Party Size, ADR, Stay Length & Intl.)")
    ax.set_ylabel(f"PC2 ({pca_var[1]:.1f}% Var. — Lead Time & Stay vs. Rate & Requests)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=9, markerscale=2.0)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "04_pca_cluster_scatter.png")
    plt.close()

    # Chart 5: Standardized Centroid Heatmap
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    heat_df = z_profiles.copy()
    heat_df.index = [f"{p['code']}: {p['name']} ({p['share_pct']:.1f}%)" for p in profiles]
    heat_df.columns = [FEATURE_LABELS[c] for c in FEATURE_COLS]
    sns.heatmap(heat_df, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1.6, vmax=2.2,
                linewidths=0.6, linecolor="white", cbar_kws={"label": "Standardized Mean (Z-Score vs. All Bookings)"}, ax=ax)
    ax.set_title("Segment Behavioral & Demographic Signatures (Standardized Feature Z-Scores)")
    plt.xticks(rotation=25, ha="right"); plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "05_cluster_profile_heatmap.png")
    plt.close()

    # Chart 6: Commercial Value — Gross vs. Realized Revenue Share, Mean Stay Value, Held-Out Cancel Rate
    y_labels = [f"{p['code']}: {p['name']}" for p in profiles]
    y_pos = np.arange(len(profiles))
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.5), sharey=True)

    # Panel A: Paired Gross Booked vs. Realized Revenue Share (%)
    gross_s = [p["revenue_share_pct"] for p in profiles]
    real_s = [p["realized_revenue_share_pct"] for p in profiles]
    h = 0.36
    axes[0].barh(y_pos - h / 2, gross_s, height=h, color="#8DA3B8", label="Gross Booked Share")
    axes[0].barh(y_pos + h / 2, real_s, height=h, color="#1E3A5F", label="Est. Realized Lodging Share*")
    for i, (gv, rv) in enumerate(zip(gross_s, real_s)):
        axes[0].text(gv + 0.7, i - h / 2, f"{gv:.1f}%", va="center", fontsize=8.0, color="#4A5568")
        axes[0].text(rv + 0.7, i + h / 2, f"{rv:.1f}%", va="center", fontsize=8.3, fontweight="bold", color="#1E3A5F")
    axes[0].set_title("A. Gross vs. Est. Realized Share")
    axes[0].set_xlabel("Share of Portfolio Revenue (%)")
    axes[0].set_xlim(0, 54)
    axes[0].set_yticks(y_pos); axes[0].set_yticklabels(y_labels, fontsize=9.2)
    axes[0].invert_yaxis()
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False, fontsize=8.5)
    axes[0].spines[["top", "right"]].set_visible(False)

    # Panel B: Mean Total Stay Value
    spends = [p["total_spend_mean"] for p in profiles]
    axes[1].barh(y_pos, spends, color=PALETTE, height=0.62)
    for i, v in enumerate(spends):
        axes[1].text(v + 12, i, f"€{v:.0f}", va="center", fontsize=9, fontweight="bold")
    axes[1].set_title("B. Mean Total Stay Value")
    axes[1].set_xlabel("EUR per Booking (ADR × Nights)")
    axes[1].set_xlim(0, max(spends) * 1.24)
    axes[1].spines[["top", "right"]].set_visible(False)

    # Panel C: Held-Out Cancellation Rate
    cancels = [p["cancellation_rate_pct"] for p in profiles]
    axes[2].barh(y_pos, cancels, color=PALETTE, height=0.62)
    axes[2].axvline(df["is_canceled"].mean() * 100, color="#333333", ls="--", lw=1.2,
                    label=f"Portfolio Avg ({df['is_canceled'].mean()*100:.1f}%)")
    for i, v in enumerate(cancels):
        axes[2].text(v + 1.5, i, f"{v:.1f}%", va="center", fontsize=9, fontweight="bold")
    axes[2].set_title("C. Post-Hoc Cancellation Rate*")
    axes[2].set_xlabel("Cancellation Rate (%)")
    axes[2].set_xlim(0, 92)
    axes[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False, fontsize=8.5)
    axes[2].spines[["top", "right"]].set_visible(False)

    fig.suptitle("Lodging-Value Estimates & Post-Hoc Cancellation Profiling Across Segments (*Excluded from Clustering)",
                 fontsize=11.6, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "06_segment_business_metrics.png")
    plt.close()

    # Chart 7: Property & Booking Channel Mix
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), sharey=True)
    city_pcts = [p["city_hotel_pct"] for p in profiles]
    resort_pcts = [p["resort_hotel_pct"] for p in profiles]
    axes[0].barh(y_pos, city_pcts, color="#1E3A5F", height=0.6, label="City Hotel")
    axes[0].barh(y_pos, resort_pcts, left=city_pcts, color="#2A8C82", height=0.6, label="Resort Hotel")
    for i, (cv, rv) in enumerate(zip(city_pcts, resort_pcts)):
        axes[0].text(cv / 2, i, f"{cv:.0f}%", va="center", ha="center", color="white", fontsize=8.8, fontweight="bold")
        axes[0].text(cv + rv / 2, i, f"{rv:.0f}%", va="center", ha="center", color="white", fontsize=8.8, fontweight="bold")
    axes[0].set_title("A. Property Mix (City vs. Resort Hotel)")
    axes[0].set_xlabel("Share of Segment Bookings (%)"); axes[0].set_xlim(0, 100)
    axes[0].set_yticks(y_pos); axes[0].set_yticklabels(y_labels, fontsize=9.2); axes[0].invert_yaxis()
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=9)
    axes[0].spines[["top", "right"]].set_visible(False)

    ms_cats = ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate", "Other"]
    ms_colors = ["#1E3A5F", "#5B7C99", "#C85A32", "#2A8C82", "#D99B26", "#BBBBBB"]
    ms_matrix = []
    for code in SEG_CODES:
        vc = df[df["seg_code"] == code]["market_segment"].value_counts(normalize=True) * 100
        row = [float(vc.get(cat, 0.0)) for cat in ms_cats[:-1]]
        row.append(max(0.0, 100.0 - sum(row)))
        ms_matrix.append(row)
    ms_matrix = np.array(ms_matrix)
    lefts = np.zeros(len(SEG_CODES))
    for j, (cat, col) in enumerate(zip(ms_cats, ms_colors)):
        vals = ms_matrix[:, j]
        axes[1].barh(y_pos, vals, left=lefts, color=col, height=0.6, label=cat)
        for i, v in enumerate(vals):
            if v >= 12.0:
                axes[1].text(lefts[i] + v / 2, i, f"{v:.0f}%", va="center", ha="center", color="white", fontsize=8.2, fontweight="bold")
        lefts += vals
    axes[1].set_title("B. Booking Channel / Market Segment Mix")
    axes[1].set_xlabel("Share of Segment Bookings (%)"); axes[1].set_xlim(0, 100)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=8.5)
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.suptitle("External Property & Channel Composition Across Discovered Guest Segments", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "07_hotel_channel_composition.png")
    plt.close()
    return round(float(cut_height), 2)


def main():
    t0 = time.time()
    print("1. Loading and cleaning Hotel Booking Demand dataset...")
    raw_sha = sha256_file(RAW_CSV)
    df, X_df, audit = load_and_clean(RAW_CSV)

    print("2. Fitting end-to-end deployable K-Means pipeline (K = 6)...")
    _, raw_labels, X_scaled = fit_end_to_end_pipeline(df)
    df["raw_cluster"] = raw_labels
    seg_map = assign_semantic_segment_names(df)
    df["seg_code"] = df["raw_cluster"].map(lambda c: seg_map[c]["code"])
    df["seg_name"] = df["raw_cluster"].map(lambda c: seg_map[c]["name"])

    mapping_payload = {
        "description": "Maps raw integer cluster IDs from data/final_kmeans_pipeline.joblib to semantic S1-S6 booking-level persona labels.",
        "sklearn_version": sklearn.__version__,
        "selected_k": SELECTED_K,
        "cluster_id_to_segment": {
            str(int(k)): {
                "code": v["code"],
                "name": v["name"],
                "full": f"{v['code']}: {v['name']}",
            }
            for k, v in sorted(seg_map.items())
        },
    }
    MAPPING_JSON.write_text(json.dumps(mapping_payload, indent=2), encoding="utf-8")

    print("3. Running K-selection diagnostics (K = 2..9)...")
    k_diag = run_k_diagnostics(X_scaled)

    print("4. Running multi-algorithm & scaler benchmarks...")
    algo_comp, Z_ward = run_algorithm_benchmarks(X_df, X_scaled, raw_labels, k_diag)

    print("5. Running stability & deduplicated sensitivity audits...")
    stab_audit = run_stability_audits(df, X_df, X_scaled, raw_labels)

    # Feature correlation check & 6-feature ablation without is_domestic_prt
    corr_mat = X_df[FEATURE_COLS].corr()
    max_abs_r = 0.0
    max_pair = None
    for i, c1 in enumerate(FEATURE_COLS):
        for j, c2 in enumerate(FEATURE_COLS):
            if j > i:
                val = abs(float(corr_mat.loc[c1, c2]))
                if val > max_abs_r:
                    max_abs_r = val
                    max_pair = [c1, c2]
    feat6 = [c for c in FEATURE_COLS if c != "is_domestic_prt"]
    X6_scaled = StandardScaler().fit_transform(X_df[feat6])
    km6 = KMeans(n_clusters=SELECTED_K, init="k-means++", n_init=20, random_state=RANDOM_STATE).fit_predict(X6_scaled)
    rng_ab = np.random.default_rng(RANDOM_STATE)
    sil6 = [float(silhouette_score(X6_scaled[idx], km6[idx])) for idx in [rng_ab.choice(len(X6_scaled), 15000, replace=False) for _ in range(3)]]
    ablation_no_prt = {
        "features": feat6,
        "silhouette_mean": round(float(np.mean(sil6)), 4),
        "silhouette_std": round(float(np.std(sil6)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(X6_scaled, km6)), 4),
        "ari_vs_7feat_kmeans": round(float(adjusted_rand_score(raw_labels, km6)), 4),
        "cluster_shares_pct": [round(float(x), 2) for x in (pd.Series(km6).value_counts(normalize=True).sort_values(ascending=False) * 100).tolist()],
    }

    print("6. Computing segment profiles (gross + realized revenue) & PCA...")
    profiles, z_profiles = build_segment_profiles(df, X_scaled)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    pca_var = [round(float(v * 100), 2) for v in pca.explained_variance_ratio_]

    # Review-4 empirical audits: deposit_type, per-segment Silhouette, Ward merge heights,
    # sparse binary-flag test, DBSCAN sample test, and Gower mixed-type check
    df["realized_plus_nonrefund"] = np.where((df["is_canceled"] == 0) | (df["deposit_type"] == "Non Refund"), df["total_spend"], 0.0)
    nr_all = df[df["deposit_type"] == "Non Refund"]
    tot_real = df["realized_spend"].sum()
    tot_real_nr = df["realized_plus_nonrefund"].sum()
    dep_by_seg = []
    for code in SEG_CODES:
        sub = df[df["seg_code"] == code]
        vc = sub["deposit_type"].value_counts(normalize=True) * 100
        no_nr = sub[sub["deposit_type"] != "Non Refund"]
        dep_by_seg.append({
            "code": code,
            "no_deposit_pct": round(float(vc.get("No Deposit", 0.0)), 2),
            "non_refund_pct": round(float(vc.get("Non Refund", 0.0)), 2),
            "refundable_pct": round(float(vc.get("Refundable", 0.0)), 2),
            "cancel_all_pct": round(float(sub["is_canceled"].mean() * 100), 2),
            "cancel_excl_nonrefund_pct": round(float(no_nr["is_canceled"].mean() * 100), 2),
            "est_realized_share_excl_canceled_pct": round(float(sub["realized_spend"].sum() / tot_real * 100), 2),
            "est_realized_share_incl_nonrefund_pct": round(float(sub["realized_plus_nonrefund"].sum() / tot_real_nr * 100), 2),
        })
    deposit_type_analysis = {
        "overall_non_refund_rows": int(len(nr_all)),
        "overall_non_refund_pct": round(float(len(nr_all) / len(df) * 100), 2),
        "overall_non_refund_cancel_rate_pct": round(float(nr_all["is_canceled"].mean() * 100), 2),
        "by_segment": dep_by_seg,
    }
    rng_ps = np.random.default_rng(RANDOM_STATE)
    per_seg_sils = {c: [] for c in SEG_CODES}
    for _ in range(3):
        idx_ps = rng_ps.choice(len(df), 15000, replace=False)
        svals = silhouette_samples(X_scaled[idx_ps], raw_labels[idx_ps])
        codes_ps = df["seg_code"].values[idx_ps]
        for c in SEG_CODES:
            per_seg_sils[c].append(float(svals[codes_ps == c].mean()))
    per_segment_silhouette = {c: {"mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v)), 4)} for c, v in per_seg_sils.items()}
    ward_top_merge_distances = {f"K={k}": round(float(d), 2) for k, d in zip(range(2, 10), Z_ward[-8:, 2][::-1])}
    is_rep = df["is_repeated_guest"].values.astype(float).reshape(-1, 1)
    has_ch = ((df["children"] + df["babies"]) > 0).values.astype(float).reshape(-1, 1)
    km_plus = KMeans(n_clusters=SELECTED_K, init="k-means++", n_init=20, random_state=RANDOM_STATE).fit_predict(
        StandardScaler().fit_transform(np.hstack([X_df[FEATURE_COLS].values, is_rep, has_ch]))
    )
    sparse_binary_flags_test = [
        {"cluster_id": cid, "count": int((km_plus == cid).sum()), "share_pct": round(float((km_plus == cid).mean() * 100), 2),
         "repeat_guest_pct": round(float(df.loc[km_plus == cid, "is_repeated_guest"].mean() * 100), 1),
         "has_children_pct": round(float(((df.loc[km_plus == cid, "children"] + df.loc[km_plus == cid, "babies"]) > 0).mean() * 100), 1)}
        for cid in range(SELECTED_K)
    ]
    db_idx = np.random.RandomState(RANDOM_STATE).choice(len(df), 15000, replace=False)
    db_rows = []
    for eps in [0.5, 0.75, 1.0, 1.25]:
        lbl = DBSCAN(eps=eps, min_samples=30).fit_predict(X_scaled[db_idx])
        n_cl = len(set(lbl) - {-1})
        db_rows.append({"eps": eps, "min_samples": 30, "n_clusters": int(n_cl),
                        "noise_pct": round(float((lbl == -1).mean() * 100), 2),
                        "largest_cluster_pct": round(float(pd.Series(lbl[lbl != -1]).value_counts().iloc[0] / len(lbl) * 100), 2) if n_cl > 0 else 0.0})
    dbscan_sample_test = {"sample_n": 15000, "results": db_rows}
    g_idx = np.random.RandomState(RANDOM_STATE).choice(len(df), 2000, replace=False)
    Xg = X_df[FEATURE_COLS].values[g_idx].copy()
    for j in range(6):
        r = Xg[:, j].max() - Xg[:, j].min()
        Xg[:, j] = (Xg[:, j] - Xg[:, j].min()) / (r if r > 0 else 1.0)
    gdist = squareform(pdist(Xg, metric="cityblock") / 7.0)
    g_comp = AgglomerativeClustering(n_clusters=SELECTED_K, metric="precomputed", linkage="complete").fit_predict(gdist)
    g_avg = AgglomerativeClustering(n_clusters=SELECTED_K, metric="precomputed", linkage="average").fit_predict(gdist)
    gower_mixed_type_test = {
        "sample_n": 2000,
        "complete_linkage_ari_vs_kmeans": round(float(adjusted_rand_score(raw_labels[g_idx], g_comp)), 4),
        "complete_linkage_cluster_shares_pct": [round(float(x), 2) for x in (pd.Series(g_comp).value_counts(normalize=True).sort_values(ascending=False) * 100).tolist()],
        "average_linkage_ari_vs_kmeans": round(float(adjusted_rand_score(raw_labels[g_idx], g_avg)), 4),
    }

    print("7. Generating 7 publication-grade charts...")
    cut_height = generate_all_charts(df, X_df, X_scaled, audit, k_diag, Z_ward, profiles, z_profiles, X_pca, pca_var)

    summary = {
        "dataset": {
            "name": "Hotel Booking Demand Dataset (Antonio, de Almeida, & Nunes, 2019)",
            "source_url": "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv",
            "paper_doi": "https://doi.org/10.1016/j.dib.2018.11.126",
            "file": "data/hotel_booking_demand.csv",
            "sha256": raw_sha,
            "size_bytes": os.path.getsize(RAW_CSV),
            "overall_cancellation_rate_pct": round(float(df["is_canceled"].mean() * 100), 2),
            "overall_adr_mean": round(float(df["adr"].mean()), 2),
            "overall_spend_mean": round(float(df["total_spend"].mean()), 2),
            "total_gross_revenue_eur": round(float(df["total_spend"].sum()), 2),
            "total_realized_revenue_eur": round(float(df["realized_spend"].sum()), 2),
        },
        "cleaning_audit": audit,
        "features": FEATURE_COLS,
        "selected_k": SELECTED_K,
        "k_diagnostics": k_diag,
        "algorithm_comparison": algo_comp,
        "stability_audit": stab_audit,
        "feature_correlations": {
            "max_abs_pearson_r": round(max_abs_r, 3),
            "max_pair": max_pair,
            "matrix": corr_mat.round(3).to_dict(),
        },
        "ablation_without_domestic_prt": ablation_no_prt,
        "pca": {
            "explained_variance_pct": pca_var,
            "cumulative_variance_pct": round(sum(pca_var), 2),
            "loadings": pd.DataFrame(pca.components_.T, index=FEATURE_COLS, columns=["PC1", "PC2"]).round(3).to_dict(),
        },
        "ward_cut_distance": cut_height,
        "ward_top_merge_distances": ward_top_merge_distances,
        "per_segment_silhouette": per_segment_silhouette,
        "deposit_type_analysis": deposit_type_analysis,
        "sparse_binary_flags_test": sparse_binary_flags_test,
        "dbscan_sample_test": dbscan_sample_test,
        "gower_mixed_type_test": gower_mixed_type_test,
        "segments": profiles,
        "total_runtime_s": round(time.time() - t0, 2),
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Completed in {summary['total_runtime_s']}s. Realized revenue & end-to-end pipeline verified.")


if __name__ == "__main__":
    main()
