"""
Week 2 Task: Predictive Analytics for Hospitality Guest Satisfaction
Real Public Dataset: TripAdvisor Multi-Aspect Hotel Reviews (2012)
Source: jniimi/tripadvisor-review-rating (Hugging Face, Apache-2.0),
        originally collected by Jiwei Li et al. (2013), Carnegie Mellon University.
Author: Krishna M

End-to-end leak-free pipeline:
  1. Enforced SHA-256, exact shape (201,295 x 12), schema, null, duplicate, and bounds validation.
  2. Strict temporal split:
       - Train (Jan-Aug 2012, n = 130,016)
       - Validation (Sep-Oct 2012, n = 41,517) — excluded from model fitting & tuning
       - Future Test (Nov-Dec 2012, n = 29,762) — held-out future months
  3. 5-fold Stratified CV benchmark across 5 model families + Raw vs. Engineered ablation.
  4. Equal-budget 12-iteration RandomizedSearchCV on Train (Jan-Aug 2012) for Raw & Engineered
     HistGradientBoosting, with parsimony tie-breaking (prefer simpler Raw model if CV ROC-AUC
     is within 0.001).
  5. Independent temporal validation threshold & illustrative cost-ratio analysis (Sep-Oct 2012).
  6. Refit selected final model on Jan-Oct 2012 (n = 171,533) and evaluate on Nov-Dec 2012 test set.
  7. Exploratory permutation importance, Logistic Regression directional associations, subgroup
     reliability audit (with 95% Wilson CIs), and 7 publication-grade 300-DPI charts.
"""

import hashlib
import json
import math
import os
import platform
import sys
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from hospitality_features import ASPECT_COLS, BASE_NUMERIC_COLS, HotelSatisfactionFeatureEngineer

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHARTS_DIR = os.path.join(DATA_DIR, "charts")
os.makedirs(CHARTS_DIR, exist_ok=True)

DATA_CSV = os.path.join(DATA_DIR, "tripadvisor_hotel_reviews_2012.csv")
SUMMARY_JSON = os.path.join(DATA_DIR, "week2_modeling_summary.json")
MODEL_PATH = os.path.join(DATA_DIR, "final_guest_satisfaction_model.joblib")

EXPECTED_SHA256 = "46bf799da183ec1206cc7e9b98ec8367a49a0cb22004f10f8efa94ae6a7279bd"
EXPECTED_SHAPE = (201_295, 12)
REQUIRED_COLS = [
    "review_id",
    "post_date",
    "cleanliness",
    "value",
    "location",
    "rooms",
    "sleep_quality",
    "review_char_len",
    "title_char_len",
    "prior_user_reviews",
    "overall_rating",
    "satisfied",
]

ENGINEERED_COLS = [
    "core_room_score",
    "aspect_rating_mean",
    "aspect_rating_std",
    "min_aspect_rating",
    "max_aspect_rating",
    "aspect_rating_range",
    "n_low_aspects_le2",
    "n_high_aspects_ge4",
    "room_vs_location_gap",
    "log_review_len",
]

# Styling palette
NAVY = "#1B365D"
TEAL = "#008080"
CORAL = "#D95F02"
AMBER = "#D97706"
SLATE = "#64748B"

plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.titleweight": "bold",
    "axes.titlesize": 11,
    "axes.labelsize": 10,
})


def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci(k, n, z=1.959963984540054):
    """95% Wilson score confidence interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def compute_metrics(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    dissat_prec = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6))),
        "specificity": spec,
        "dissat_precision": dissat_prec,
        "fpr": float(1.0 - spec),
        "fnr": float(1.0 - (tp / (tp + fn))) if (tp + fn) > 0 else 0.0,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def build_preprocessor(include_engineered=True, scale_numeric=False):
    num_cols = list(BASE_NUMERIC_COLS) + (list(ENGINEERED_COLS) if include_engineered else [])
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        transformers=[("num", Pipeline(steps), num_cols)],
        remainder="drop",
    )


def load_and_validate_data():
    if not os.path.exists(DATA_CSV):
        raise FileNotFoundError(f"Missing dataset file: {DATA_CSV}")

    sha = compute_sha256(DATA_CSV)
    if sha != EXPECTED_SHA256:
        raise ValueError(f"SHA-256 mismatch: expected {EXPECTED_SHA256}, got {sha}")

    df = pd.read_csv(DATA_CSV)
    if df.empty:
        raise ValueError("Dataset is empty.")
    if df.shape != EXPECTED_SHAPE:
        raise ValueError(f"Unexpected shape {df.shape}; expected {EXPECTED_SHAPE}")
    if set(df.columns) != set(REQUIRED_COLS):
        missing = sorted(set(REQUIRED_COLS) - set(df.columns))
        extra = sorted(set(df.columns) - set(REQUIRED_COLS))
        raise ValueError(f"Column schema mismatch. Missing: {missing}; extra: {extra}")
    if df.isna().any().any():
        raise ValueError(f"Missing values detected: {df.isna().sum().to_dict()}")
    if df["review_id"].duplicated().any():
        raise ValueError("Duplicate review_id entries detected.")

    for col in ASPECT_COLS + ["overall_rating"]:
        if not np.issubdtype(df[col].dtype, np.integer):
            raise ValueError(f"Column '{col}' must be integer dtype.")
        if df[col].min() < 1 or df[col].max() > 5:
            raise ValueError(f"Column '{col}' out of [1, 5] bounds.")

    if not set(df["satisfied"].unique()).issubset({0, 1}):
        raise ValueError("Target column 'satisfied' must be binary {0, 1}.")
    if not ((df["overall_rating"] >= 4).astype(int) == df["satisfied"]).all():
        raise ValueError("Target 'satisfied' does not match (overall_rating >= 4).")

    df["post_date_dt"] = pd.to_datetime(df["post_date"], format="%Y-%m-%d", errors="raise")
    df["post_month"] = df["post_date_dt"].dt.month.astype(int)
    df["is_weekend_post"] = (df["post_date_dt"].dt.dayofweek >= 5).astype(int)
    return df, sha


def main():
    t0 = time.time()
    print("=== Week 2: TripAdvisor 2012 Hotel Guest Satisfaction Pipeline ===")
    df, sha = load_and_validate_data()
    print(f"[PASS] Schema, shape {df.shape}, bounds, nulls, IDs, and SHA-256 verified.")
    print(f"Verified SHA-256: {sha}")

    # Strict temporal split (zero future leakage)
    train_mask = df["post_month"] <= 8
    val_mask = (df["post_month"] >= 9) & (df["post_month"] <= 10)
    test_mask = df["post_month"] >= 11
    dev_mask = df["post_month"] <= 10

    X_train = df.loc[train_mask, BASE_NUMERIC_COLS].copy()
    y_train = df.loc[train_mask, "satisfied"].values
    X_val = df.loc[val_mask, BASE_NUMERIC_COLS].copy()
    y_val = df.loc[val_mask, "satisfied"].values
    X_dev = df.loc[dev_mask, BASE_NUMERIC_COLS].copy()
    y_dev = df.loc[dev_mask, "satisfied"].values
    X_test = df.loc[test_mask, BASE_NUMERIC_COLS].copy()
    y_test = df.loc[test_mask, "satisfied"].values

    print(
        f"Temporal split: Train (Jan-Aug) = {len(X_train):,} ({y_train.mean()*100:.2f}% sat) | "
        f"Val (Sep-Oct) = {len(X_val):,} ({y_val.mean()*100:.2f}% sat) | "
        f"Test (Nov-Dec) = {len(X_test):,} ({y_test.mean()*100:.2f}% sat)"
    )

    # -----------------------------------------------------------------------
    # EDA Charts (01, 02, 03) on Full Structured Dataset
    # -----------------------------------------------------------------------
    # Chart 1: Rating Distribution & Monthly Satisfaction Trend with Temporal Split
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    ov_counts = df["overall_rating"].value_counts().sort_index()
    bar_cols = [CORAL if k <= 3 else NAVY for k in ov_counts.index]
    b1 = axes[0].bar(ov_counts.index.astype(str), ov_counts.values / 1000.0, color=bar_cols, width=0.62)
    axes[0].set_xlabel("Overall Hotel Rating (1 = Poor, 5 = Excellent)")
    axes[0].set_ylabel("Number of Reviews (Thousands)")
    axes[0].set_title("A. Overall Rating Distribution (Satisfied = 4–5 Stars: 76.6%)")
    for b, cnt in zip(b1, ov_counts.values):
        axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 1.8, f"{cnt/len(df)*100:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    axes[0].set_ylim(0, max(ov_counts.values / 1000.0) * 1.15)

    monthly = df.groupby("post_month").agg(n=("satisfied", "size"), sat=("satisfied", "mean")).reset_index()
    axes[1].axvspan(0.5, 8.5, color="#DBEAFE", alpha=0.45, label="Train (Jan–Aug)")
    axes[1].axvspan(8.5, 10.5, color="#FEF3C7", alpha=0.55, label="Val (Sep–Oct)")
    axes[1].axvspan(10.5, 12.5, color="#DCFCE7", alpha=0.55, label="Future Test (Nov–Dec)")
    axes[1].plot(monthly["post_month"], monthly["sat"] * 100, marker="o", color=NAVY, linewidth=2.2)
    axes[1].set_xticks(range(1, 13))
    axes[1].set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], fontsize=8.8)
    axes[1].set_ylim(68, 84)
    axes[1].set_ylabel("Satisfied Share (%)")
    axes[1].set_xlabel("Review Month (2012)")
    axes[1].set_title("B. Monthly Satisfaction Stability & Temporal Split")
    axes[1].legend(loc="lower left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "01_target_and_temporal_trends.png"))
    plt.close()

    # Chart 2: Non-Linear Hotel Aspect Rating Curves & Review Length Distribution
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))
    aspect_colors = {"rooms": NAVY, "value": CORAL, "cleanliness": TEAL, "sleep_quality": AMBER, "location": SLATE}
    aspect_labels = {"rooms": "Rooms", "value": "Value", "cleanliness": "Cleanliness", "sleep_quality": "Sleep Quality", "location": "Location"}
    for col in ["rooms", "value", "cleanliness", "sleep_quality", "location"]:
        curve = df.groupby(col)["satisfied"].mean() * 100
        axes[0].plot(curve.index, curve.values, marker="o", linewidth=2.0, color=aspect_colors[col], label=aspect_labels[col])
    axes[0].set_xticks([1, 2, 3, 4, 5])
    axes[0].set_xlabel("Sub-Aspect Rating (1–5 Stars)")
    axes[0].set_ylabel("Overall Satisfaction Rate (%)")
    axes[0].set_title("A. Non-Linear Satisfaction Curves by Hotel Aspect")
    axes[0].legend(loc="lower right", fontsize=8.8)

    len_bins = pd.cut(df["review_char_len"], bins=[0, 300, 600, 1000, 1500, 100000], labels=["<=300", "301–600", "601–1000", "1001–1500", ">1500"])
    len_sat = df.groupby(len_bins, observed=False)["satisfied"].mean() * 100
    b2 = axes[1].bar(len_sat.index.astype(str), len_sat.values, color=[NAVY, "#2B5B84", TEAL, AMBER, CORAL], width=0.58)
    axes[1].set_ylim(55, 90)
    axes[1].set_xlabel("Review Length (Characters)")
    axes[1].set_ylabel("Satisfied Share (%)")
    axes[1].set_title("B. Longer Reviews Strongly Signal Dissatisfaction")
    for b in b2:
        axes[1].text(b.get_x() + b.get_width()/2, b.get_height() + 0.8, f"{b.get_height():.1f}%", ha="center", fontsize=8.8, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "02_aspect_rating_curves.png"))
    plt.close()

    # Chart 3: Correlation Heatmap
    corr_cols = ["overall_rating", "rooms", "value", "cleanliness", "sleep_quality", "location", "review_char_len"]
    corr_labels = ["Overall", "Rooms", "Value", "Cleanliness", "Sleep Quality", "Location", "Review Len."]
    corr_mat = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    sns.heatmap(
        corr_mat, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-0.4, vmax=1.0,
        xticklabels=corr_labels, yticklabels=corr_labels, ax=ax, square=True,
        annot_kws={"size": 9.5, "weight": "bold"},
    )
    ax.set_title("Pearson Correlations Across Real TripAdvisor Hotel Attributes")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "03_correlation_heatmap.png"))
    plt.close()

    # -----------------------------------------------------------------------
    # Experiment 1: 5-Fold Stratified CV Benchmark on Train (Jan-Aug 2012)
    # -----------------------------------------------------------------------
    print("\n--- Exp 1: 5-Fold Stratified CV Benchmark (Train Jan-Aug 2012, n = 130,016) ---")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_models = {
        "Dummy Baseline": Pipeline([
            ("fe", HotelSatisfactionFeatureEngineer(include_engineered=False)),
            ("prep", build_preprocessor(include_engineered=False, scale_numeric=False)),
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]),
        "Logistic Regression (Raw)": Pipeline([
            ("fe", HotelSatisfactionFeatureEngineer(include_engineered=False)),
            ("prep", build_preprocessor(include_engineered=False, scale_numeric=True)),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "Logistic Regression (Engineered)": Pipeline([
            ("fe", HotelSatisfactionFeatureEngineer(include_engineered=True)),
            ("prep", build_preprocessor(include_engineered=True, scale_numeric=True)),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "Decision Tree (Depth 8)": Pipeline([
            ("fe", HotelSatisfactionFeatureEngineer(include_engineered=True)),
            ("prep", build_preprocessor(include_engineered=True, scale_numeric=False)),
            ("clf", DecisionTreeClassifier(max_depth=8, min_samples_leaf=25, random_state=RANDOM_STATE)),
        ]),
        "Random Forest (150 Trees)": Pipeline([
            ("fe", HotelSatisfactionFeatureEngineer(include_engineered=True)),
            ("prep", build_preprocessor(include_engineered=True, scale_numeric=False)),
            ("clf", RandomForestClassifier(n_estimators=150, max_depth=16, min_samples_leaf=10, n_jobs=-1, random_state=RANDOM_STATE)),
        ]),
        "HistGradientBoosting (Raw, Default)": Pipeline([
            ("fe", HotelSatisfactionFeatureEngineer(include_engineered=False)),
            ("prep", build_preprocessor(include_engineered=False, scale_numeric=False)),
            ("clf", HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
        ]),
        "HistGradientBoosting (Engineered, Default)": Pipeline([
            ("fe", HotelSatisfactionFeatureEngineer(include_engineered=True)),
            ("prep", build_preprocessor(include_engineered=True, scale_numeric=False)),
            ("clf", HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
        ]),
    }

    cv_results = {}
    for name, pipe in cv_models.items():
        ts = time.time()
        res = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring=["roc_auc", "accuracy", "balanced_accuracy", "f1"],
            n_jobs=-1,
        )
        elapsed = time.time() - ts
        cv_results[name] = {
            "roc_auc_mean": round(float(np.mean(res["test_roc_auc"])), 4),
            "roc_auc_std": round(float(np.std(res["test_roc_auc"])), 4),
            "accuracy_mean": round(float(np.mean(res["test_accuracy"])), 4),
            "balanced_accuracy_mean": round(float(np.mean(res["test_balanced_accuracy"])), 4),
            "f1_mean": round(float(np.mean(res["test_f1"])), 4),
            "runtime_sec": round(elapsed, 2),
        }
        r = cv_results[name]
        print(
            f"{name:42s} | AUC: {r['roc_auc_mean']:.4f} +/- {r['roc_auc_std']:.4f} "
            f"| BalAcc: {r['balanced_accuracy_mean']:.4f} | Acc: {r['accuracy_mean']:.4f} | F1: {r['f1_mean']:.4f} ({elapsed:.1f}s)"
        )

    # -----------------------------------------------------------------------
    # Experiment 2: Equal-Budget Tuning on Train (Jan-Aug 2012) & Parsimony Selection
    # -----------------------------------------------------------------------
    print("\n--- Exp 2: Equal-Budget Hyperparameter Tuning (Train Jan-Aug 2012) ---")
    param_dist = {
        "clf__learning_rate": [0.03, 0.05, 0.08, 0.10],
        "clf__max_iter": [150, 250, 350],
        "clf__max_leaf_nodes": [31, 63, 95],
        "clf__min_samples_leaf": [20, 40, 60],
        "clf__l2_regularization": [0.0, 0.5, 2.0, 5.0],
        "clf__max_depth": [None, 8, 12],
    }

    t_raw = time.time()
    search_raw = RandomizedSearchCV(
        cv_models["HistGradientBoosting (Raw, Default)"],
        param_distributions=param_dist, n_iter=12, scoring="roc_auc",
        cv=cv, n_jobs=-1, random_state=RANDOM_STATE, refit=True,
    )
    search_raw.fit(X_train, y_train)
    raw_tune_sec = time.time() - t_raw
    raw_best_params = {k.replace("clf__", ""): v for k, v in search_raw.best_params_.items()}

    t_eng = time.time()
    search_eng = RandomizedSearchCV(
        cv_models["HistGradientBoosting (Engineered, Default)"],
        param_distributions=param_dist, n_iter=12, scoring="roc_auc",
        cv=cv, n_jobs=-1, random_state=RANDOM_STATE, refit=True,
    )
    search_eng.fit(X_train, y_train)
    eng_tune_sec = time.time() - t_eng
    eng_best_params = {k.replace("clf__", ""): v for k, v in search_eng.best_params_.items()}

    raw_cv_auc = float(search_raw.best_score_)
    eng_cv_auc = float(search_eng.best_score_)
    print(f"Tuned Raw HistGB CV ROC-AUC : {raw_cv_auc:.4f} ({raw_tune_sec:.1f}s) | {raw_best_params}")
    print(f"Tuned Eng HistGB CV ROC-AUC : {eng_cv_auc:.4f} ({eng_tune_sec:.1f}s) | {eng_best_params}")

    # Parsimony rule: prefer simpler Raw model unless Engineered beats it by > 0.001 CV ROC-AUC
    if (eng_cv_auc - raw_cv_auc) > 0.001:
        selected_inc_fe = True
        selected_name = "Tuned HistGradientBoosting (Engineered)"
        selected_params = eng_best_params
        selected_cv_auc = eng_cv_auc
        val_model = search_eng.best_estimator_
        selection_note = "Engineered variant exceeded Raw variant by > 0.001 CV ROC-AUC."
    else:
        selected_inc_fe = False
        selected_name = "Tuned HistGradientBoosting (Raw)"
        selected_params = raw_best_params
        selected_cv_auc = raw_cv_auc
        val_model = search_raw.best_estimator_
        selection_note = (
            f"Raw ({raw_cv_auc:.4f}) and Engineered ({eng_cv_auc:.4f}) CV ROC-AUC are practically tied "
            "(difference <= 0.001); selected the simpler Raw 10-feature model."
        )
    print(f"Selected Final Model: {selected_name} — {selection_note}")

    # -----------------------------------------------------------------------
    # Experiment 3: Independent Temporal Validation Threshold Analysis (Sep-Oct 2012)
    # -----------------------------------------------------------------------
    print("\n--- Exp 3: Temporal Validation Threshold & Cost Analysis (Sep-Oct 2012, n = 41,517) ---")
    val_probs = val_model.predict_proba(X_val)[:, 1]
    val_thresholds = []
    for thr in [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
        vp = (val_probs >= thr).astype(int)
        vm = compute_metrics(y_val, vp, val_probs)
        # Flag stay as at-risk (dissatisfied) when p(satisfied) < thr
        missed_dissat = vm["fp"]   # actually dissatisfied (0), predicted satisfied (1)
        false_alerts = vm["fn"]    # actually satisfied (1), predicted dissatisfied (0)
        n_val = len(y_val)
        val_thresholds.append({
            "threshold": thr,
            "val_accuracy": round(vm["accuracy"], 4),
            "val_balanced_accuracy": round(vm["balanced_accuracy"], 4),
            "val_at_risk_recall": round(vm["specificity"], 4),
            "val_at_risk_precision": round(vm["dissat_precision"], 4),
            "val_alert_rate": round(float((vp == 0).mean()), 4),
            "missed_dissat_count": int(missed_dissat),
            "false_alert_count": int(false_alerts),
            "cost_per_1k_1to1": round((1 * missed_dissat + 1 * false_alerts) / n_val * 1000, 1),
            "cost_per_1k_2to1": round((2 * missed_dissat + 1 * false_alerts) / n_val * 1000, 1),
            "cost_per_1k_5to1": round((5 * missed_dissat + 1 * false_alerts) / n_val * 1000, 1),
        })
    print(pd.DataFrame(val_thresholds).to_string(index=False))

    # -----------------------------------------------------------------------
    # Final Refit on Jan-Oct 2012 (n = 171,533) & Held-Out Future Test (Nov-Dec 2012)
    # -----------------------------------------------------------------------
    print("\n--- Final Future Test Evaluation (Nov-Dec 2012, n = 29,762, Default Cutoff = 0.50) ---")
    final_model = Pipeline([
        ("fe", HotelSatisfactionFeatureEngineer(include_engineered=selected_inc_fe)),
        ("prep", build_preprocessor(include_engineered=selected_inc_fe, scale_numeric=False)),
        ("clf", HistGradientBoostingClassifier(**selected_params, random_state=RANDOM_STATE)),
    ])
    final_model.fit(X_dev, y_dev)
    joblib.dump(final_model, MODEL_PATH)
    print(f"Saved final hotel model -> {MODEL_PATH}")

    # Fit comparison baselines on identical Jan-Oct 2012 dev set for fair Nov-Dec test table
    test_results = {}
    test_probs = {}
    fitted_baselines = {}
    for bname in [
        "Dummy Baseline",
        "Logistic Regression (Raw)",
        "Logistic Regression (Engineered)",
        "Decision Tree (Depth 8)",
        "Random Forest (150 Trees)",
        "HistGradientBoosting (Raw, Default)",
        "HistGradientBoosting (Engineered, Default)",
    ]:
        pipe = cv_models[bname]
        pipe.fit(X_dev, y_dev)
        fitted_baselines[bname] = pipe
        yp = pipe.predict(X_test)
        ypr = pipe.predict_proba(X_test)[:, 1]
        test_results[bname] = compute_metrics(y_test, yp, ypr)
        test_probs[bname] = ypr

    # Also fit tuned Engineered (or Raw) counterpart strictly as descriptive comparison
    other_inc_fe = not selected_inc_fe
    other_params = eng_best_params if other_inc_fe else raw_best_params
    other_name = "Tuned HistGradientBoosting (Engineered)" if other_inc_fe else "Tuned HistGradientBoosting (Raw)"
    other_pipe = Pipeline([
        ("fe", HotelSatisfactionFeatureEngineer(include_engineered=other_inc_fe)),
        ("prep", build_preprocessor(include_engineered=other_inc_fe, scale_numeric=False)),
        ("clf", HistGradientBoostingClassifier(**other_params, random_state=RANDOM_STATE)),
    ])
    other_pipe.fit(X_dev, y_dev)
    test_results[other_name] = compute_metrics(y_test, other_pipe.predict(X_test), other_pipe.predict_proba(X_test)[:, 1])

    y_pred_final = final_model.predict(X_test)
    y_prob_final = final_model.predict_proba(X_test)[:, 1]
    test_results[selected_name] = compute_metrics(y_test, y_pred_final, y_prob_final)
    test_probs[selected_name] = y_prob_final

    for name, m in test_results.items():
        print(
            f"{name:42s} | Acc: {m['accuracy']:.4f} | BalAcc: {m['balanced_accuracy']:.4f} "
            f"| F1: {m['f1']:.4f} | AUC: {m['roc_auc']:.4f} | Brier: {m['brier_score']:.4f}"
        )

    # -----------------------------------------------------------------------
    # Exploratory Diagnostics: Permutation Importance, LR Coefs & Subgroup Audit
    # -----------------------------------------------------------------------
    print("\n--- Exploratory Future-Test Diagnostics: Permutation Importance & Subgroup Audit ---")
    perm = permutation_importance(
        final_model, X_test, y_test, scoring="roc_auc",
        n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1,
    )
    perm_df = pd.DataFrame({
        "feature": BASE_NUMERIC_COLS,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False)
    print(perm_df.to_string(index=False))

    # Extract standardized Logistic Regression coefficients (Raw 10-feature model for clean 1-SD comparability)
    lr_raw = fitted_baselines["Logistic Regression (Raw)"]
    lr_coefs = lr_raw.named_steps["clf"].coef_[0]
    lr_df = pd.DataFrame({
        "feature": BASE_NUMERIC_COLS,
        "coef_1sd": lr_coefs,
        "odds_ratio_1sd": np.exp(lr_coefs),
    }).sort_values("coef_1sd", ascending=False)

    # Subgroup Reliability Audit on Future Test Set (Nov-Dec 2012, n = 29,762)
    test_eval = X_test.copy()
    test_eval["y_true"] = y_test
    test_eval["y_pred"] = y_pred_final
    test_eval["y_prob"] = y_prob_final
    test_eval["review_len_group"] = pd.cut(
        test_eval["review_char_len"],
        bins=[0, 300, 800, 1500, 100000],
        labels=["Short (<=300)", "Medium (301-800)", "Long (801-1500)", "Very Long (>1500)"],
    ).astype(str)
    test_eval["reviewer_type"] = np.where(test_eval["prior_user_reviews"] > 0, "Repeat Reviewer (2012)", "First Review in Dataset")
    test_eval["post_day_type"] = np.where(test_eval["is_weekend_post"] == 1, "Weekend Post", "Weekday Post")
    test_eval["min_aspect"] = test_eval[ASPECT_COLS].min(axis=1)
    test_eval["aspect_risk_tier"] = np.where(test_eval["min_aspect"] <= 2, "Has Any Aspect <= 2", "All Aspects >= 3")

    subgroup_audit = []
    for dim in ["review_len_group", "reviewer_type", "post_day_type", "aspect_risk_tier"]:
        for seg, sub in test_eval.groupby(dim):
            sm = compute_metrics(sub["y_true"].values, sub["y_pred"].values, sub["y_prob"].values)
            sens_lo, sens_hi = wilson_ci(sm["tp"], sm["tp"] + sm["fn"])
            spec_lo, spec_hi = wilson_ci(sm["tn"], sm["tn"] + sm["fp"])
            subgroup_audit.append({
                "dimension": dim,
                "segment": str(seg),
                "n": int(len(sub)),
                "actual_sat_rate": round(float(sub["y_true"].mean()), 4),
                "pred_sat_rate": round(float(sub["y_pred"].mean()), 4),
                "accuracy": round(sm["accuracy"], 4),
                "balanced_accuracy": round(sm["balanced_accuracy"], 4),
                "recall_sat": round(sm["recall"], 4),
                "recall_sat_ci95": [round(sens_lo, 4), round(sens_hi, 4)],
                "specificity_dissat": round(sm["specificity"], 4),
                "specificity_dissat_ci95": [round(spec_lo, 4), round(spec_hi, 4)],
                "fpr_missed_dissat": round(sm["fpr"], 4),
                "fnr_missed_sat": round(sm["fnr"], 4),
                "roc_auc": round(sm["roc_auc"], 4),
                "brier_score": round(sm["brier_score"], 4),
            })

    # -----------------------------------------------------------------------
    # Charts 04, 05, 06, 07
    # -----------------------------------------------------------------------
    # Chart 4: CV Model Comparison
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    m_keys = [
        "Dummy Baseline",
        "Logistic Regression (Raw)",
        "Logistic Regression (Engineered)",
        "Decision Tree (Depth 8)",
        "Random Forest (150 Trees)",
        "HistGradientBoosting (Raw, Default)",
        "HistGradientBoosting (Engineered, Default)",
    ]
    short_lbl = ["Dummy\nBaseline", "LogReg\n(Raw)", "LogReg\n(Eng.)", "Decision\nTree", "Random\nForest", "HistGB\n(Raw)", "HistGB\n(Eng.)"]
    x_m = np.arange(len(m_keys))
    aucs = [cv_results[k]["roc_auc_mean"] for k in m_keys]
    baccs = [cv_results[k]["balanced_accuracy_mean"] for k in m_keys]
    b_c1 = ax.bar(x_m - 0.19, aucs, width=0.36, color=NAVY, label="5-Fold CV ROC-AUC")
    b_c2 = ax.bar(x_m + 0.19, baccs, width=0.36, color=TEAL, label="5-Fold CV Balanced Accuracy")
    ax.set_xticks(x_m)
    ax.set_xticklabels(short_lbl, fontsize=9)
    ax.set_ylim(0.45, 1.03)
    ax.set_ylabel("5-Fold Stratified CV Score (Jan–Aug 2012)")
    ax.set_title("Cross-Validation Benchmark Across Model Families & Feature Representations")
    ax.legend(loc="lower right", fontsize=9)
    for b in list(b_c1) + list(b_c2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, h + 0.008, f"{h:.3f}", ha="center", fontsize=8, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "04_model_cv_comparison.png"))
    plt.close()

    # Chart 5: Future Test ROC & PR Curves
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    for cname, col_c, ls, lw in [
        (selected_name, NAVY, "-", 2.2),
        ("Random Forest (150 Trees)", TEAL, "--", 1.6),
        ("Decision Tree (Depth 8)", AMBER, "-.", 1.5),
        ("Logistic Regression (Engineered)", CORAL, ":", 1.7),
    ]:
        fpr_c, tpr_c, _ = roc_curve(y_test, test_probs[cname])
        axes[0].plot(fpr_c, tpr_c, color=col_c, linestyle=ls, linewidth=lw, label=f"{cname} (AUC = {test_results[cname]['roc_auc']:.4f})")
        prec_c, rec_c, _ = precision_recall_curve(y_test, test_probs[cname])
        axes[1].plot(rec_c, prec_c, color=col_c, linestyle=ls, linewidth=lw, label=f"{cname} (AP = {test_results[cname]['pr_auc']:.4f})")
    axes[0].plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=1.0, label="Random (AUC = 0.500)")
    axes[0].set_xlabel("False Positive Rate (Missed Dissatisfied Rate)")
    axes[0].set_ylabel("True Positive Rate (Satisfied Recall)")
    axes[0].set_title("A. Future Test ROC Curve (Nov–Dec 2012)")
    axes[0].legend(loc="lower right", fontsize=8.0)

    base_prev = float(y_test.mean())
    axes[1].axhline(base_prev, color="#888888", linestyle="--", linewidth=1.0, label=f"Base Prevalence ({base_prev:.3f})")
    axes[1].set_xlabel("Recall (Satisfied Guests)")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("B. Future Test Precision-Recall Curve (Nov–Dec 2012)")
    axes[1].legend(loc="lower left", fontsize=8.0)
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "05_roc_pr_curves.png"))
    plt.close()

    # Chart 6: Future Test Confusion Matrix & Calibration
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    bm = test_results[selected_name]
    cm_arr = np.array([[bm["tn"], bm["fp"]], [bm["fn"], bm["tp"]]])
    cm_pct = cm_arr / cm_arr.sum() * 100
    annot_cm = np.array([[f"{cm_arr[i,j]:,}\n({cm_pct[i,j]:.1f}%)" for j in range(2)] for i in range(2)])
    sns.heatmap(
        cm_arr, annot=annot_cm, fmt="", cmap="Blues", cbar=False, ax=axes[0],
        xticklabels=["Pred: Neutral/Dissat.", "Pred: Satisfied"],
        yticklabels=["Actual: Neutral/Dissat.", "Actual: Satisfied"],
        annot_kws={"size": 11, "weight": "bold"},
    )
    axes[0].set_title(f"A. Future Test Confusion Matrix (n = {len(y_test):,}, cutoff = 0.50)")
    axes[0].set_ylabel("Actual Class")
    axes[0].set_xlabel("Predicted Class")

    for cname, col_c, mk in [
        (selected_name, NAVY, "o"),
        ("Random Forest (150 Trees)", TEAL, "s"),
        ("Logistic Regression (Raw)", CORAL, "^"),
    ]:
        frac_pos, mean_pred = calibration_curve(y_test, test_probs[cname], n_bins=10, strategy="uniform")
        axes[1].plot(mean_pred, frac_pos, marker=mk, color=col_c, linewidth=1.8, label=f"{cname} (Brier = {test_results[cname]['brier_score']:.4f})")
    axes[1].plot([0, 1], [0, 1], color="#666666", linestyle="--", linewidth=1.1, label="Perfect Calibration")
    axes[1].set_xlabel("Mean Predicted Satisfaction Probability")
    axes[1].set_ylabel("Observed Satisfaction Fraction")
    axes[1].set_title("B. Probability Reliability Curve (Nov–Dec 2012)")
    axes[1].legend(loc="upper left", fontsize=8.3)
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "06_confusion_and_calibration.png"))
    plt.close()

    # Chart 7: Permutation Importance & Subgroup Reliability
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
    p_plot = perm_df.iloc[::-1].copy()
    p_cols = [CORAL if v >= 0.02 else (NAVY if v >= 0.005 else "#94A3B8") for v in p_plot["importance_mean"]]
    axes[0].barh(p_plot["feature"], p_plot["importance_mean"], xerr=p_plot["importance_std"], color=p_cols, capsize=3, height=0.65)
    axes[0].set_xlabel("Mean Future-Test ROC-AUC Drop (10 Repeats)")
    axes[0].set_title("A. End-to-End Permutation Feature Importance")
    xmax = float(p_plot["importance_mean"].max()) * 1.22
    axes[0].set_xlim(0, xmax)
    for idx_r, (_, row_p) in enumerate(p_plot.iterrows()):
        axes[0].text(row_p["importance_mean"] + row_p["importance_std"] + xmax * 0.015, idx_r, f"{row_p['importance_mean']:.4f}", va="center", fontsize=8.5)

    sub_df = pd.DataFrame(subgroup_audit)
    y_idx = np.arange(len(sub_df))
    axes[1].barh(y_idx - 0.18, sub_df["roc_auc"], height=0.35, color=NAVY, label="ROC-AUC")
    axes[1].barh(y_idx + 0.18, sub_df["balanced_accuracy"], height=0.35, color=TEAL, label="Balanced Accuracy")
    axes[1].set_yticks(y_idx)
    axes[1].set_yticklabels(sub_df["segment"], fontsize=8.5)
    axes[1].set_xlim(0.60, 1.055)
    axes[1].set_ylim(-0.6, len(sub_df) + 0.5)
    axes[1].set_xlabel("Future-Test Score (Nov–Dec 2012)")
    axes[1].set_title("B. Subgroup Reliability (ROC-AUC vs. Balanced Accuracy)")
    axes[1].legend(loc="upper center", ncol=2, fontsize=8.5, framealpha=0.95)
    for i, (auc_s, bacc_s) in enumerate(zip(sub_df["roc_auc"], sub_df["balanced_accuracy"])):
        axes[1].text(auc_s + 0.004, i - 0.18, f"{auc_s:.3f}", va="center", fontsize=7.8)
        axes[1].text(bacc_s + 0.004, i + 0.18, f"{bacc_s:.3f}", va="center", fontsize=7.8)
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "07_importance_and_subgroups.png"))
    plt.close()

    # -----------------------------------------------------------------------
    # Save Full Structured Summary JSON
    # -----------------------------------------------------------------------
    summary = {
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "seaborn": sns.__version__,
            "joblib": joblib.__version__,
        },
        "dataset": {
            "name": "TripAdvisor Multi-Aspect Hotel Reviews (2012)",
            "source_url": "https://huggingface.co/datasets/jniimi/tripadvisor-review-rating",
            "original_source": "Jiwei Li et al. (2013), Carnegie Mellon University",
            "license": "Apache-2.0 (Hugging Face distribution)",
            "file": "data/tripadvisor_hotel_reviews_2012.csv",
            "sha256": sha,
            "sha256_verified": True,
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "date_min": str(df["post_date"].min()),
            "date_max": str(df["post_date"].max()),
            "satisfied_count": int(df["satisfied"].sum()),
            "dissatisfied_count": int((df["satisfied"] == 0).sum()),
            "satisfied_pct": round(float(df["satisfied"].mean() * 100), 2),
            "train_rows": int(len(X_train)),
            "val_rows": int(len(X_val)),
            "dev_rows": int(len(X_dev)),
            "test_rows": int(len(X_test)),
        },
        "cv_results": cv_results,
        "tuning": {
            "selection_rule": "Equal-budget 12-iter RandomizedSearchCV on Jan-Aug 2012 Train; prefer simpler Raw model if CV ROC-AUC is within 0.001",
            "raw_best_cv_roc_auc": round(raw_cv_auc, 4),
            "raw_best_params": raw_best_params,
            "eng_best_cv_roc_auc": round(eng_cv_auc, 4),
            "eng_best_params": eng_best_params,
            "selected_model_name": selected_name,
            "selected_include_engineered": bool(selected_inc_fe),
            "selected_cv_roc_auc": round(selected_cv_auc, 4),
            "selected_params": selected_params,
            "selection_note": selection_note,
        },
        "val_threshold_sensitivity": val_thresholds,
        "default_cutoff": 0.50,
        "test_results": test_results,
        "permutation_importance": perm_df.to_dict(orient="records"),
        "lr_raw_coefficients": lr_df.to_dict(orient="records"),
        "subgroup_audit": subgroup_audit,
        "total_runtime_sec": round(time.time() - t0, 2),
    }

    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved summary JSON -> {SUMMARY_JSON}")
    print(f"Total pipeline runtime: {summary['total_runtime_sec']:.1f}s")


if __name__ == "__main__":
    main()
