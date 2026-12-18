"""
Week 4: Data Visualization & Storytelling for Hospitality Insights
"A Tuesday at the Front Desk" — Visual Narrative on Real Hotel Bookings

Author: Krishna M
Dataset: Hotel Booking Demand Dataset (Antonio, de Almeida, & Nunes, 2019)
"""

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHART_DIR = DATA_DIR / "charts"
RAW_CSV = DATA_DIR / "hotel_booking_demand.csv"
SUMMARY_JSON = DATA_DIR / "week4_storytelling_summary.json"
INTERACTIVE_HTML = BASE_DIR / "interactive_hospitality_story.html"

# Colorblind-safe hospitality palette
NAVY = "#1E3A5F"
TEAL = "#2A8C82"
CORAL = "#C85A32"
GOLD = "#D99B26"
PLUM = "#6D4C91"
SLATE = "#64748B"

plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_and_clean(csv_path: Path):
    """Load raw PMS CSV, apply auditable cleaning rules, and add story groupings."""
    raw_df = pd.read_csv(csv_path)
    raw_rows = len(raw_df)

    df = raw_df.copy()
    miss_children = int(df["children"].isna().sum())
    miss_country = int(df["country"].isna().sum())
    null_agent = int(df["agent"].isna().sum())
    null_company = int(df["company"].isna().sum())

    df["children"] = df["children"].fillna(0)
    df["country"] = df["country"].fillna("Unknown")
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["has_kids"] = (df["children"] + df["babies"]) > 0

    zero_guest_drop = int((df["total_guests"] <= 0).sum())
    df = df[df["total_guests"] > 0].copy()

    zero_night_drop = int((df["total_nights"] <= 0).sum())
    df = df[df["total_nights"] > 0].copy()

    bad_adr_drop = int(((df["adr"] < 0) | (df["adr"] > 1000)).sum())
    df = df[(df["adr"] >= 0) & (df["adr"] <= 1000)].copy().reset_index(drop=True)

    df["stay_value_eur"] = df["adr"] * df["total_nights"]
    df["realized_value_eur"] = np.where(df["is_canceled"] == 0, df["stay_value_eur"], 0.0)
    df["realized_incl_nr_eur"] = np.where(
        (df["is_canceled"] == 0) | (df["deposit_type"] == "Non Refund"),
        df["stay_value_eur"],
        0.0,
    )

    # Plain-English, non-overlapping Front Desk Guest Profiles
    conds = [
        df["has_kids"],
        (df["lead_time"] <= 7) & (df["stays_in_weekend_nights"] == 0),
        df["total_of_special_requests"] >= 2,
        (df["lead_time"] >= 90) & (df["total_of_special_requests"] == 0),
    ]
    labels = [
        "High-Value Families (With Kids)",
        "Short-Notice Weekday Stays",
        "Thoughtful Planners (2+ Requests)",
        "Long-Lead, No-Request Bookings (90+ Days)",
    ]
    df["guest_story_group"] = np.select(conds, labels, default="Other Everyday Stays")

    bins = [-1, 7, 30, 90, 180, 1000]
    bin_labels = [
        "0–7 Days\n(Same Week)", "8–30 Days\n(1–4 Weeks)", "31–90 Days\n(1–3 Months)",
        "91–180 Days\n(3–6 Months)", "181+ Days\n(6+ Months)",
    ]
    df["lead_bucket"] = pd.cut(df["lead_time"], bins=bins, labels=bin_labels)

    month_order = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ]
    df["arrival_date_month"] = pd.Categorical(df["arrival_date_month"], categories=month_order, ordered=True)

    df["req_group"] = np.where(
        df["total_of_special_requests"] >= 3,
        "3+ Requests",
        df["total_of_special_requests"].astype(str)
        + np.where(df["total_of_special_requests"] == 1, " Request", " Requests"),
    )
    req_order = ["0 Requests", "1 Request", "2 Requests", "3+ Requests"]
    df["req_group"] = pd.Categorical(df["req_group"], categories=req_order, ordered=True)

    audit = {
        "raw_rows": raw_rows,
        "missing_children_imputed": miss_children,
        "missing_country_imputed_raw": miss_country,
        "missing_country_cleaned": int((df["country"] == "Unknown").sum()),
        "null_agent_not_applicable": null_agent,
        "null_company_not_applicable": null_company,
        "dropped_zero_guest": zero_guest_drop,
        "dropped_zero_night": zero_night_drop,
        "dropped_bad_adr": bad_adr_drop,
        "cleaned_rows": len(df),
        "retained_pct": round(len(df) / raw_rows * 100, 2),
        "zero_adr_retained": int((df["adr"] == 0).sum()),
        "city_hotel_rows": int((df["hotel"] == "City Hotel").sum()),
        "resort_hotel_rows": int((df["hotel"] == "Resort Hotel").sum()),
    }
    return df, audit, month_order, bin_labels, req_order


def compute_story_summary(df, audit, month_order, bin_labels, req_order, raw_sha):
    """Compute full-precision tables for plotting and rounded JSON summary."""
    overall_cancel = float(df["is_canceled"].mean() * 100)
    overall_adr = float(df["adr"].mean())
    overall_stay_val = float(df["stay_value_eur"].mean())
    overall_repeat = float(df["is_repeated_guest"].mean() * 100)

    group_order = [
        "Short-Notice Weekday Stays",
        "Thoughtful Planners (2+ Requests)",
        "High-Value Families (With Kids)",
        "Long-Lead, No-Request Bookings (90+ Days)",
        "Other Everyday Stays",
    ]
    tot_gross = df["stay_value_eur"].sum()
    tot_real = df["realized_value_eur"].sum()
    tot_real_nr = df["realized_incl_nr_eur"].sum()

    group_raw, group_json = [], []
    for g in group_order:
        sub = df[df["guest_story_group"] == g]
        no_nr = sub[sub["deposit_type"] != "Non Refund"]
        no_dep = sub[sub["deposit_type"] == "No Deposit"]
        ref_dep = sub[sub["deposit_type"] == "Refundable"]
        row = {
            "group": g,
            "count": int(len(sub)),
            "share_pct": float(len(sub) / len(df) * 100),
            "adr_mean": float(sub["adr"].mean()),
            "nights_mean": float(sub["total_nights"].mean()),
            "stay_value_mean": float(sub["stay_value_eur"].mean()),
            "lead_median": float(sub["lead_time"].median()),
            "cancel_pct": float(sub["is_canceled"].mean() * 100),
            "cancel_excl_nr_count": int(len(no_nr)),
            "cancel_excl_nr_pct": float(no_nr["is_canceled"].mean() * 100),
            "no_deposit_count": int(len(no_dep)),
            "no_deposit_cancel_pct": float(no_dep["is_canceled"].mean() * 100) if len(no_dep) else 0.0,
            "refundable_count": int(len(ref_dep)),
            "refundable_cancel_pct": float(ref_dep["is_canceled"].mean() * 100) if len(ref_dep) else 0.0,
            "non_refund_pct": float((sub["deposit_type"] == "Non Refund").mean() * 100),
            "repeat_pct": float(sub["is_repeated_guest"].mean() * 100),
            "gross_share_pct": float(sub["stay_value_eur"].sum() / tot_gross * 100),
            "realized_share_pct": float(sub["realized_value_eur"].sum() / tot_real * 100),
            "realized_incl_nr_share_pct": float(sub["realized_incl_nr_eur"].sum() / tot_real_nr * 100),
        }
        group_raw.append(row)
        group_json.append({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()})

    # Year-normalized monthly trends (July/Aug appear 3x in 2015-2017; others 2x)
    month_occ = df.groupby(["arrival_date_month", "arrival_date_year"], observed=True).size().reset_index(name="n")
    occ_per_month = month_occ.groupby("arrival_date_month", observed=True)["arrival_date_year"].nunique()

    monthly_raw, monthly_json = [], []
    for m in month_order:
        n_yrs = int(occ_per_month.loc[m])
        for h_name in ["City Hotel", "Resort Hotel"]:
            sub = df[(df["arrival_date_month"] == m) & (df["hotel"] == h_name)]
            row = {
                "month": m,
                "month_short": m[:3],
                "hotel": h_name,
                "avg_monthly_bookings": float(len(sub) / n_yrs),
                "mean_adr": float(sub["adr"].mean()),
                "cancel_pct": float(sub["is_canceled"].mean() * 100),
            }
            monthly_raw.append(row)
            monthly_json.append({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()})

    # Lead-time cliff (preserve unrounded floats in lead_raw to avoid double-rounding drift)
    lead_raw, lead_json = [], []
    for b in bin_labels:
        sub = df[df["lead_bucket"] == b]
        no_nr = sub[sub["deposit_type"] != "Non Refund"]
        row = {
            "bucket": b.replace("\n", " "),
            "bucket_multiline": b,
            "count": int(len(sub)),
            "cancel_all_pct": float(sub["is_canceled"].mean() * 100),
            "cancel_excl_nr_pct": float(no_nr["is_canceled"].mean() * 100),
            "non_refund_pct": float((sub["deposit_type"] == "Non Refund").mean() * 100),
        }
        lead_raw.append(row)
        lead_json.append({
            "bucket": row["bucket"],
            "count": row["count"],
            "cancel_all_pct": round(row["cancel_all_pct"], 2),
            "cancel_excl_nr_pct": round(row["cancel_excl_nr_pct"], 2),
            "non_refund_pct": round(row["non_refund_pct"], 2),
        })

    # Channel x Horizon Heatmap
    top_channels = ["Direct", "Corporate", "Online TA", "Offline TA/TO", "Groups"]
    ch_df = df[df["market_segment"].isin(top_channels)].copy()
    piv_rate = ch_df.pivot_table(index="market_segment", columns="lead_bucket", values="is_canceled", aggfunc="mean", observed=True) * 100
    piv_cnt = ch_df.pivot_table(index="market_segment", columns="lead_bucket", values="is_canceled", aggfunc="count", observed=True)
    piv_rate = piv_rate.reindex(top_channels)
    piv_cnt = piv_cnt.reindex(top_channels)

    # Special requests signal
    req_raw, req_json = [], []
    for rg in req_order:
        sub = df[df["req_group"] == rg]
        row = {
            "requests": rg,
            "count": int(len(sub)),
            "share_pct": float(len(sub) / len(df) * 100),
            "cancel_pct": float(sub["is_canceled"].mean() * 100),
            "stay_value_mean": float(sub["stay_value_eur"].mean()),
            "adr_mean": float(sub["adr"].mean()),
        }
        req_raw.append(row)
        req_json.append({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()})

    # Deposit type audit
    dep_raw, dep_json = [], []
    for d in ["No Deposit", "Refundable", "Non Refund"]:
        sub = df[df["deposit_type"] == d]
        row = {
            "deposit_type": d,
            "count": int(len(sub)),
            "share_pct": float(len(sub) / len(df) * 100),
            "cancel_pct": float(sub["is_canceled"].mean() * 100),
        }
        dep_raw.append(row)
        dep_json.append({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()})

    summary = {
        "dataset": {
            "name": "Hotel Booking Demand Dataset (Antonio, de Almeida, & Nunes, 2019)",
            "paper_doi": "https://doi.org/10.1016/j.dib.2018.11.126",
            "file": "data/hotel_booking_demand.csv",
            "sha256": raw_sha,
            "overall_cancel_or_noshow_pct": round(overall_cancel, 2),
            "status_canceled_count": int((df["reservation_status"] == "Canceled").sum()),
            "status_canceled_pct": round(float((df["reservation_status"] == "Canceled").mean() * 100), 2),
            "status_noshow_count": int((df["reservation_status"] == "No-Show").sum()),
            "status_noshow_pct": round(float((df["reservation_status"] == "No-Show").mean() * 100), 2),
            "status_checkout_count": int((df["reservation_status"] == "Check-Out").sum()),
            "non_refund_canceled_count": int(((df["deposit_type"] == "Non Refund") & (df["reservation_status"] == "Canceled")).sum()),
            "non_refund_noshow_count": int(((df["deposit_type"] == "Non Refund") & (df["reservation_status"] == "No-Show")).sum()),
            "non_refund_checkout_count": int(((df["deposit_type"] == "Non Refund") & (df["reservation_status"] == "Check-Out")).sum()),
            "overall_adr_eur": round(overall_adr, 2),
            "overall_stay_value_eur": round(overall_stay_val, 2),
            "overall_repeat_pct": round(overall_repeat, 2),
        },
        "cleaning_audit": audit,
        "guest_story_groups": group_json,
        "monthly_trends": monthly_json,
        "lead_time_cliff": lead_json,
        "special_requests_signal": req_json,
        "deposit_type_audit": dep_json,
        "heatmap_cancel_rates_pct": piv_rate.round(1).to_dict(),
        "heatmap_counts": piv_cnt.astype(int).to_dict(),
    }

    tables = {
        "overall": {
            "cancel_pct": overall_cancel,
            "adr": overall_adr,
            "stay_val": overall_stay_val,
            "repeat_pct": overall_repeat,
        },
        "gdf": pd.DataFrame(group_raw),
        "mdf": pd.DataFrame(monthly_raw),
        "ldf": pd.DataFrame(lead_raw),
        "rdf": pd.DataFrame(req_raw),
        "ddf": pd.DataFrame(dep_raw),
        "piv_rate": piv_rate,
        "piv_cnt": piv_cnt,
        "bin_labels": bin_labels,
        "req_order": req_order,
    }
    return summary, tables


def plot_scene_1_characters(tables):
    """Scene 1: Meet the Guests Standing in Line at 4:00 PM (with white text halos over reference lines)."""
    gdf = tables["gdf"]
    overall_cancel = tables["overall"]["cancel_pct"]
    overall_repeat = tables["overall"]["repeat_pct"]
    group_colors = [TEAL, PLUM, GOLD, CORAL, SLATE]
    short_labels = [
        "Short-Notice Weekday\n(≤7 Days, Weekday)",
        "Thoughtful Planners\n(2+ Special Requests)",
        "High-Value Families\n(With Children/Babies)",
        "Long-Lead, No-Request\n(90+ Days)",
        "Other Everyday\nStays",
    ]
    halo = dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.92)

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.7), sharey=True)
    y = np.arange(len(gdf))

    axes[0].barh(y, gdf["stay_value_mean"], color=group_colors, height=0.6)
    for i, (sv, adr) in enumerate(zip(gdf["stay_value_mean"], gdf["adr_mean"])):
        axes[0].text(sv + 12, i, f"€{sv:.0f} (€{adr:.0f}/nt)", va="center", fontsize=8.8, fontweight="bold", color="#1E293B")
    axes[0].set_title("A. Avg Estimated Stay Value\n& Nightly Price", fontsize=10.8)
    axes[0].set_xlabel("Estimated Stay Value (EUR = Price × Nights)")
    axes[0].set_xlim(0, gdf["stay_value_mean"].max() * 1.48)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(short_labels, fontsize=9.3, fontweight="bold")
    axes[0].invert_yaxis()
    axes[0].spines[["top", "right"]].set_visible(False)

    axes[1].barh(y, gdf["cancel_pct"], color=group_colors, height=0.6)
    axes[1].axvline(overall_cancel, color="#334155", ls="--", lw=1.2, zorder=2, label=f"Hotel Avg ({overall_cancel:.1f}%)")
    for i, c in enumerate(gdf["cancel_pct"]):
        axes[1].text(c + 1.6, i, f"{c:.1f}%", va="center", ha="left", fontsize=9.0, fontweight="bold", color="#1E293B", bbox=halo, zorder=4)
    axes[1].set_title("B. Cancellation / No-Show\nRate (%)", fontsize=10.8)
    axes[1].set_xlabel("Canceled or No-Show (%)")
    axes[1].set_xlim(0, 82)
    axes[1].legend(frameon=False, loc="lower right", fontsize=8.8)
    axes[1].spines[["top", "right"]].set_visible(False)

    axes[2].barh(y, gdf["repeat_pct"], color=group_colors, height=0.6)
    axes[2].axvline(overall_repeat, color="#334155", ls="--", lw=1.2, zorder=2, label=f"Hotel Avg ({overall_repeat:.1f}%)")
    for i, r in enumerate(gdf["repeat_pct"]):
        axes[2].text(r + 0.45, i, f"{r:.1f}%", va="center", ha="left", fontsize=9.0, fontweight="bold", color="#1E293B", bbox=halo, zorder=4)
    axes[2].set_title("C. Repeat Guest Share\n(How Often They Return)", fontsize=10.8)
    axes[2].set_xlabel("Repeat Guest Share (%)")
    axes[2].set_xlim(0, gdf["repeat_pct"].max() * 1.32)
    axes[2].legend(frameon=False, loc="lower right", fontsize=8.8)
    axes[2].spines[["top", "right"]].set_visible(False)

    fig.suptitle("Scene 1: Treating Every Guest in Line the Same Way Ignores Huge Gaps in Value, Risk & Loyalty",
                 fontsize=12.0, fontweight="bold", y=1.02, color=NAVY)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "01_front_desk_characters.png", bbox_inches="tight")
    plt.close()


def plot_scene_2_seasonal_rhythm(tables):
    """Scene 2: Year-normalized monthly bookings & nightly price (City vs. Resort)."""
    mdf = tables["mdf"]
    city_m = mdf[mdf["hotel"] == "City Hotel"].reset_index(drop=True)
    resort_m = mdf[mdf["hotel"] == "Resort Hotel"].reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.6, 6.2), sharex=True)
    x_m = np.arange(12)

    ax1.plot(x_m, city_m["avg_monthly_bookings"], marker="o", lw=2.5, color=NAVY, label="Lisbon City Hotel")
    ax1.plot(x_m, resort_m["avg_monthly_bookings"], marker="s", lw=2.5, color=TEAL, label="Algarve Beach Resort")
    ax1.fill_between(x_m, resort_m["avg_monthly_bookings"], city_m["avg_monthly_bookings"], color="#E2E8F0", alpha=0.35)
    peak_c_idx = int(city_m["avg_monthly_bookings"].idxmax())
    ax1.annotate(
        f"City Peak: {city_m.loc[peak_c_idx, 'month_short']} ({city_m.loc[peak_c_idx, 'avg_monthly_bookings']:,.0f}/mo)",
        xy=(peak_c_idx, city_m.loc[peak_c_idx, "avg_monthly_bookings"]),
        xytext=(peak_c_idx + 1.1, city_m.loc[peak_c_idx, "avg_monthly_bookings"] + 380),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2), fontsize=9.0, fontweight="bold", color=NAVY,
    )
    ax1.set_title("A. Average Monthly Bookings (Normalized per Year, 2015–2017)")
    ax1.set_ylabel("Bookings per Month")
    ax1.set_ylim(0, city_m["avg_monthly_bookings"].max() * 1.24)
    ax1.legend(frameon=False, loc="upper left", fontsize=9.5)
    ax1.grid(axis="y", alpha=0.25)
    ax1.spines[["top", "right"]].set_visible(False)

    ax2.plot(x_m, city_m["mean_adr"], marker="o", lw=2.5, color=NAVY, label="Lisbon City Hotel")
    ax2.plot(x_m, resort_m["mean_adr"], marker="s", lw=2.5, color=CORAL, label="Algarve Beach Resort")
    aug_idx, jan_idx = 7, 0
    ax2.annotate(
        f"Beach Summer Surge:\n€{resort_m.loc[aug_idx, 'mean_adr']:.0f}/night in Aug\n(nearly 4× Jan's €{resort_m.loc[jan_idx, 'mean_adr']:.0f})",
        xy=(aug_idx, resort_m.loc[aug_idx, "mean_adr"]),
        xytext=(aug_idx + 0.9, resort_m.loc[aug_idx, "mean_adr"] - 35),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.3),
        fontsize=9.0, fontweight="bold", color=CORAL,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=CORAL, alpha=0.95),
    )
    ax2.set_title("B. Average Nightly Room Price (EUR)")
    ax2.set_ylabel("Average Nightly Price (€)")
    ax2.set_xticks(x_m)
    ax2.set_xticklabels(city_m["month_short"], fontsize=9.8)
    ax2.set_ylim(0, resort_m["mean_adr"].max() * 1.2)
    ax2.legend(frameon=False, loc="upper left", fontsize=9.5)
    ax2.grid(axis="y", alpha=0.25)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Scene 2: The Rhythm of the Year — City Bookings Stay Busy Spring–Fall, While Beach Prices Surge in August",
                 fontsize=11.8, fontweight="bold", y=1.01, color=NAVY)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "02_seasonal_rhythm_city_vs_resort.png", bbox_inches="tight")
    plt.close()


def plot_scene_3_lead_time_cliff(tables):
    """Scene 3: Lead-Time Cancellation Cliff (unrounded formatting & clear arched callout arrow)."""
    ldf = tables["ldf"]
    bin_labels = tables["bin_labels"]

    fig, ax = plt.subplots(figsize=(10.4, 5.0))
    x_l = np.arange(len(ldf))
    w = 0.36
    ax.bar(x_l - w / 2, ldf["cancel_all_pct"], width=w, color=CORAL, label="All Bookings (Cancel / No-Show)")
    ax.bar(x_l + w / 2, ldf["cancel_excl_nr_pct"], width=w, color=NAVY, label="Excluding 'Non Refund' Bookings")
    for i, (ca, cn) in enumerate(zip(ldf["cancel_all_pct"], ldf["cancel_excl_nr_pct"])):
        ax.text(i - w / 2, ca + 1.3, f"{ca:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=CORAL)
        ax.text(i + w / 2, cn + 1.3, f"{cn:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=NAVY)

    # Curve the callout arrow cleanly above the 57.1% bar so it never crosses the orange bar
    ax.annotate(
        "Even without 'Non Refund' records,\n6+ month bookings cancel 4× more\noften than same-week stays!",
        xy=(4 + w / 2, ldf.loc[4, "cancel_excl_nr_pct"] + 5.0),
        xytext=(2.35, 69.5),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.5, connectionstyle="arc3,rad=-0.44"),
        fontsize=9.1, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F1F5F9", ec=NAVY),
    )
    ax.set_xticks(x_l)
    ax.set_xticklabels(bin_labels, fontsize=9.4)
    ax.set_ylabel("Cancellation / No-Show Rate (%)")
    ax.set_ylim(0, 84)
    ax.set_title("Scene 3: The 'Pencil-Promise' Problem — Earlier Bookings Have Higher Cancellation / No-Show Rates", color=NAVY, pad=10)
    ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "03_lead_time_cancellation_cliff.png", bbox_inches="tight")
    plt.close()


def plot_scene_4_risk_heatmap(tables):
    """Scene 4: Front Desk Risk Map (Channel x Notice Window Heatmap)."""
    piv_rate = tables["piv_rate"]
    piv_cnt = tables["piv_cnt"]
    bin_labels = tables["bin_labels"]

    annot_labels = np.empty_like(piv_rate.values, dtype=object)
    for r in range(piv_rate.shape[0]):
        for c in range(piv_rate.shape[1]):
            annot_labels[r, c] = f"{piv_rate.iloc[r, c]:.0f}%\n(n={int(piv_cnt.iloc[r, c]):,})"

    fig, ax = plt.subplots(figsize=(10.4, 4.8))
    sns.heatmap(
        piv_rate, annot=annot_labels, fmt="", cmap="YlOrRd", vmin=0, vmax=85,
        linewidths=0.8, linecolor="white",
        cbar_kws={"label": "Cancellation / No-Show Rate (%) — Darker Red = Higher"},
        annot_kws={"size": 8.6, "weight": "bold"}, ax=ax,
    )
    ax.set_title("Scene 4: Front Desk Risk Map — Cancellation / No-Show Rate by Channel & Notice Window", color=NAVY, pad=10)
    ax.set_xlabel("How Far Ahead the Room Was Booked")
    ax.set_ylabel("How the Guest Booked")
    ax.set_xticklabels([b.replace("\n", " ") for b in bin_labels], rotation=12, ha="right", fontsize=9.0)
    plt.yticks(rotation=0, fontsize=9.6, fontweight="bold")
    plt.tight_layout()
    plt.savefig(CHART_DIR / "04_channel_horizon_risk_heatmap.png", bbox_inches="tight")
    plt.close()


def plot_scene_5_special_requests(tables):
    """Scene 5: The Quiet Signal of Care (Special Requests vs. Cancellations & Stay Value)."""
    rdf = tables["rdf"]
    req_order = tables["req_order"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5))
    x_r = np.arange(len(rdf))
    req_colors = [CORAL, GOLD, TEAL, NAVY]
    ax1.bar(x_r, rdf["cancel_pct"], color=req_colors, width=0.58)
    for i, (c, n) in enumerate(zip(rdf["cancel_pct"], rdf["count"])):
        ax1.text(i, c + 1.4, f"{c:.1f}%\n(n={n:,})", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1E293B")
    ax1.set_title("A. Observed Cancellation / No-Show\nRate by Special Requests", fontsize=10.8)
    ax1.set_ylabel("Cancellation / No-Show Rate (%)")
    ax1.set_xticks(x_r)
    ax1.set_xticklabels(req_order, fontsize=9.4, fontweight="bold")
    ax1.set_ylim(0, 62)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(axis="y", alpha=0.22)

    ax2.bar(x_r, rdf["stay_value_mean"], color=req_colors, width=0.58)
    for i, (sv, adr) in enumerate(zip(rdf["stay_value_mean"], rdf["adr_mean"])):
        ax2.text(i, sv + 10, f"€{sv:.0f}\n(€{adr:.0f}/nt)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1E293B")
    ax2.set_title("B. Bookings with More Special Requests\nHave Higher Estimated Stay Value", fontsize=10.8)
    ax2.set_ylabel("Estimated Stay Value (EUR = Price × Nights)")
    ax2.set_xticks(x_r)
    ax2.set_xticklabels(req_order, fontsize=9.4, fontweight="bold")
    ax2.set_ylim(0, rdf["stay_value_mean"].max() * 1.26)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="y", alpha=0.22)

    fig.suptitle("Scene 5: The Quiet Signal of Care — Bookings with Special Requests Have Lower Observed Cancellation / No-Show Rates",
                 fontsize=11.8, fontweight="bold", y=1.02, color=NAVY)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "05_special_requests_trust_signal.png", bbox_inches="tight")
    plt.close()


def plot_scene_6_deposit_detective(tables):
    """Scene 6: The Deposit Detective Check (Non Refund quirk & lodging-value sensitivity)."""
    ddf = tables["ddf"]
    gdf = tables["gdf"]
    dep_order = ["No Deposit", "Refundable", "Non Refund"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))
    x_d = np.arange(len(ddf))
    ax1.bar(x_d, ddf["cancel_pct"], color=[TEAL, GOLD, CORAL], width=0.52)
    for i, (c, n) in enumerate(zip(ddf["cancel_pct"], ddf["count"])):
        ax1.text(i, c + 1.8, f"{c:.1f}%\n(n={n:,})", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#1E293B")
    ax1.annotate(
        "PMS Data Quirk:\n99.4% of 'Non Refund'\nare Canceled (99.1%)\nor No-Show (0.2%)!",
        xy=(2, 99.4), xytext=(0.45, 74),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.4),
        fontsize=9.0, fontweight="bold", color=CORAL,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7ED", ec=CORAL),
    )
    ax1.set_title("A. Cancellation / No-Show Rate by Payment Stamp")
    ax1.set_ylabel("Cancellation / No-Show Rate (%)")
    ax1.set_xticks(x_d)
    ax1.set_xticklabels(dep_order, fontsize=9.8, fontweight="bold")
    ax1.set_ylim(0, 116)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(axis="y", alpha=0.22)

    top4 = gdf.iloc[:4].copy()
    y4 = np.arange(len(top4))
    h = 0.26
    ax2.barh(y4 - h, top4["gross_share_pct"], height=h, color="#94A3B8", label="Gross Booked (Paper)")
    ax2.barh(y4, top4["realized_share_pct"], height=h, color=NAVY, label="Check-Out Bookings Only")
    ax2.barh(y4 + h, top4["realized_incl_nr_share_pct"], height=h, color=CORAL, label="Upper-Bound Scenario (+Non Refund)")
    for i, (g_s, r_s, rn_s) in enumerate(zip(top4["gross_share_pct"], top4["realized_share_pct"], top4["realized_incl_nr_share_pct"])):
        ax2.text(g_s + 0.5, i - h, f"{g_s:.1f}%", va="center", fontsize=8.0, color="#475569")
        ax2.text(r_s + 0.5, i, f"{r_s:.1f}%", va="center", fontsize=8.2, fontweight="bold", color=NAVY)
        ax2.text(rn_s + 0.5, i + h, f"{rn_s:.1f}%", va="center", fontsize=8.2, fontweight="bold", color=CORAL)
    ax2.set_yticks(y4)
    ax2.set_yticklabels(["Short-Notice Weekday", "Thoughtful Planners", "High-Value Families", "Long-Lead, No-Request\n(90+ Days)"], fontsize=9.2, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Share of Portfolio Estimated Lodging Value (%)")
    ax2.set_xlim(0, 32)
    ax2.set_title("B. How 'Non Refund' Shifts Estimated Room Value")
    ax2.legend(frameon=False, loc="upper right", fontsize=8.2)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Scene 6: The Deposit Detective Check — Always Ask Whether 'Non-Refundable' Money Was Actually Collected",
                 fontsize=11.6, fontweight="bold", y=1.02, color=NAVY)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "06_deposit_detective_check.png", bbox_inches="tight")
    plt.close()


def generate_static_charts(tables):
    """Generate all six 300-DPI Matplotlib/Seaborn visual storytelling scenes."""
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    plot_scene_1_characters(tables)
    plot_scene_2_seasonal_rhythm(tables)
    plot_scene_3_lead_time_cliff(tables)
    plot_scene_4_risk_heatmap(tables)
    plot_scene_5_special_requests(tables)
    plot_scene_6_deposit_detective(tables)


def generate_plotly_story(tables, output_path: Path):
    """Build a 100% offline self-contained interactive Plotly HTML visual story."""
    mdf = tables["mdf"]
    ldf = tables["ldf"]
    gdf = tables["gdf"]
    city_m = mdf[mdf["hotel"] == "City Hotel"].reset_index(drop=True)
    resort_m = mdf[mdf["hotel"] == "Resort Hotel"].reset_index(drop=True)

    pfig = make_subplots(
        rows=3, cols=1,
        subplot_titles=(
            "1. Monthly Nightly Room Price (EUR): Lisbon City Hotel vs. Algarve Beach Resort (Hover for Exact Numbers)",
            "2. The 'Pencil-Promise' Cliff: Cancellation / No-Show Rate by Notice Window (All vs. Excl. Non Refund)",
            "3. Front Desk Guest Profiles: Average Estimated Stay Value (EUR) & Cancellation / No-Show Rate (%)",
        ),
        vertical_spacing=0.12,
        specs=[[{"secondary_y": False}], [{"secondary_y": False}], [{"secondary_y": True}]],
    )

    pfig.add_trace(go.Scatter(
        x=city_m["month_short"], y=city_m["mean_adr"], mode="lines+markers",
        name="City Hotel Price (€/nt)", line=dict(color=NAVY, width=3),
        hovertemplate="<b>%{x} — City Hotel</b><br>Avg Nightly Price: €%{y:.2f}<extra></extra>",
    ), row=1, col=1)
    pfig.add_trace(go.Scatter(
        x=resort_m["month_short"], y=resort_m["mean_adr"], mode="lines+markers",
        name="Resort Hotel Price (€/nt)", line=dict(color=CORAL, width=3),
        hovertemplate="<b>%{x} — Beach Resort</b><br>Avg Nightly Price: €%{y:.2f}<extra></extra>",
    ), row=1, col=1)

    pfig.add_trace(go.Bar(
        x=ldf["bucket"], y=ldf["cancel_all_pct"], name="All Bookings Cancel/No-Show %",
        marker_color=CORAL,
        hovertemplate="<b>%{x}</b><br>All Bookings Cancellation / No-Show Rate: %{y:.1f}%<extra></extra>",
    ), row=2, col=1)
    pfig.add_trace(go.Bar(
        x=ldf["bucket"], y=ldf["cancel_excl_nr_pct"], name="Excl. Non Refund Cancel/No-Show %",
        marker_color=NAVY,
        hovertemplate="<b>%{x}</b><br>Excl. Non Refund Cancellation / No-Show Rate: %{y:.1f}%<extra></extra>",
    ), row=2, col=1)

    pfig.add_trace(go.Bar(
        x=gdf["group"], y=gdf["stay_value_mean"], name="Avg Estimated Stay Value (€)",
        marker_color=TEAL,
        hovertemplate="<b>%{x}</b><br>Avg Estimated Stay Value: €%{y:.2f}<extra></extra>",
    ), row=3, col=1, secondary_y=False)
    pfig.add_trace(go.Scatter(
        x=gdf["group"], y=gdf["cancel_pct"], mode="lines+markers",
        name="Cancel / No-Show Rate (%)", line=dict(color=CORAL, width=3), marker=dict(size=9),
        hovertemplate="<b>%{x}</b><br>Cancellation / No-Show Rate: %{y:.1f}%<extra></extra>",
    ), row=3, col=1, secondary_y=True)

    pfig.update_layout(
        title=dict(
            text="A Tuesday at the Front Desk — Interactive Explorer (Scenes 1–3; 118,563 Real Bookings)",
            font=dict(size=18, color=NAVY),
        ),
        height=1150,
        template="plotly_white",
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=-0.06, xanchor="center", x=0.5),
        margin=dict(t=85, b=90, l=65, r=65),
    )
    pfig.update_yaxes(title_text="Avg Price (€/night)", row=1, col=1)
    pfig.update_yaxes(title_text="Cancel / No-Show (%)", row=2, col=1)
    pfig.update_yaxes(title_text="Avg Estimated Stay Value (€)", row=3, col=1, secondary_y=False)
    pfig.update_yaxes(title_text="Cancel / No-Show (%)", row=3, col=1, secondary_y=True)

    # Bundle Plotly.js inline so the interactive HTML works 100% offline with zero external CDN calls
    pfig.write_html(str(output_path), include_plotlyjs=True, full_html=True)


def main():
    raw_sha = sha256_file(RAW_CSV)
    df, audit, month_order, bin_labels, req_order = load_and_clean(RAW_CSV)
    summary, tables = compute_story_summary(df, audit, month_order, bin_labels, req_order, raw_sha)
    generate_static_charts(tables)
    generate_plotly_story(tables, INTERACTIVE_HTML)
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Cleaned rows: {audit['cleaned_rows']:,} ({audit['retained_pct']}%) | SHA-256: {raw_sha[:16]}...")
    print(f"Saved 6 300-DPI charts + offline {INTERACTIVE_HTML.name} ({INTERACTIVE_HTML.stat().st_size:,} bytes) + {SUMMARY_JSON.name}")


if __name__ == "__main__":
    main()
