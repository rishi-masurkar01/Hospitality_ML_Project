Hospitality ML Project — Week 3: Customer Segmentation & Clustering Analysis
Author: Krishna M
Date: December 2026

OVERVIEW
--------
This self-contained package performs unsupervised booking-level customer segmentation
on 118,563 cleaned real hotel bookings from the peer-reviewed Hotel Booking Demand
Dataset (Antonio, de Almeida, & Nunes, 2019, Data in Brief, 22, 41-49; merged
TidyTuesday public CSV with 31 original variables plus the 32nd `hotel` column).
Using seven low-collinearity pre-stay features (max |r| = 0.433; demographic fields
limited to country of origin and party composition) wrapped inside an end-to-end
scikit-learn pipeline (HospitalityFeatureBuilder -> StandardScaler -> KMeans K=6)
paired with a saved cluster-ID-to-name mapping, the model provides a consistent
operational partition of a continuous booking space into six booking personas.

KEY VERIFIED RESULTS (K = 6, n = 118,563)
-----------------------------------------
- Data Cleaning: 119,390 raw -> 118,563 cleaned (99.31% retained; removed 180
  zero-guest, 645 non-overnight zero-night, 1 negative-ADR, and 1 >1,000 EUR error
  row; 473 cleaned rows with missing country coded as 'Unknown' -> is_domestic_prt = 0;
  1,165 zero-ADR stays retained; `agent`/`company` NULLs are not-applicable PMS
  identifiers excluded from clustering).
- Raw CSV SHA-256: 7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06
- K-Selection (K = 2..9): K = 6 achieves a modest Silhouette peak (0.2122 +/- 0.0014
  vs. 0.2041 at K = 5; per-segment means 0.089 [S5] to 0.284 [S2]) and lowest
  Davies-Bouldin (1.4454); Calinski-Harabasz peaks at K = 2 (24,767.9 vs. 21,070.9).
- Multi-Algorithm, Scaling & Mixed-Type Benchmarks (K = 6):
    * K-Means (StandardScaler, Full): Silhouette 0.2122, Davies-Bouldin 1.4454
    * Ward Hierarchical (Random Sample n = 5,000): Silhouette 0.1916, ARI = 0.7330
      (cut at 55.2 sits between merges at 54.18 and 56.22; largest jumps at 2-5 groups)
    * GMM (Full Covariance, Full): Silhouette 0.1300, Davies-Bouldin 3.7689, ARI = 0.3791
    * K-Means (RobustScaler, Full): ARI vs. StandardScaler = 0.4331
      (Silhouette/DB not compared across different scaled spaces)
    * Gower Mixed-Type Hierarchical (Sample n = 2,000): ARI = 0.3527 (complete) / 0.3897 (avg)
    * DBSCAN (Sample n = 15,000, eps=0.50..1.25): 17-34 clusters, 11.0%-58.5% noise
- Consistency & Sensitivity Audits:
    * 10-Seed Consistency: Mean ARI = 0.9990 (Min = 0.9979)
    * 5x 80% Subsample Consistency: Mean ARI = 0.9966 (Min = 0.9961)
    * Exact-Deduplicated Audit (n = 86,637): ARI = 0.9131 (Silhouette = 0.2052)
    * 6-Feature Ablation (excl. is_domestic_prt): ARI = 0.4701 (Sil = 0.2047, DB = 1.4236)
    * Sparse Binary Flags Test (+is_repeated_guest, +has_children): carves out
      2.94% 100%-repeat and 7.77% 99.8%-children single-indicator clusters
- External Outcome Profiling & Deposit-Type Caveat:
    * Overall Non Refund rows = 12.30% (99.36% cancel rate). S2 has 46.27% Non Refund
      vs. 0.01%-5.97% in S1/S3-S6.
    * S1: Core International Leisure            (33.3% vol | 36.5% gross | 44.0%/39.0% est. real* | 24.5% cancel, 23.9% excl. NR)
    * S2: Domestic Advance Groups & Agencies    (24.3% vol | 20.2% gross |  8.6%/18.9% est. real* | 76.3% cancel, 56.0% excl. NR)
    * S3: Last-Minute Weekday (Business-Leaning)(14.2% vol |  5.0% gross |  6.9%/ 6.2% est. real* | 14.6% cancel, 12.5% repeat)
    * S4: High-Touch Experience Seekers         (10.5% vol | 13.7% gross | 17.2%/15.1% est. real* | 22.6% cancel, 2.24 req)
    * S5: Premium Families & Multi-Guest        (10.0% vol | 21.2% gross | 19.2%/17.0% est. real* | 41.7% cancel, EUR 760/stay)
    * S6: Short-Notice Weekend Getaways         ( 7.6% vol |  3.4% gross |  4.1%/ 3.9% est. real* | 25.3% cancel, 89.6% wknd)
  *Est. realized share shown as (excluding all canceled / including canceled Non Refund).
   ADR x nights is a room-value proxy, not a hotel folio reconciliation.

PACKAGE CONTENTS
----------------
- Hospitality_Week3_Customer_Segmentation_KrishnaM.docx  (Word report with native Heading styles)
- hospitality_segmentation_features.py                   (reusable HospitalityFeatureBuilder transformer)
- week3_customer_segmentation.py                         (primary end-to-end training, audit & chart script)
- week3_customer_segmentation_notebook.ipynb             (verification & presentation notebook with live inference demo)
- data/hotel_booking_demand.csv                          (public PMS dataset, 119,390 x 32)
- data/final_kmeans_pipeline.joblib                      (end-to-end deployable pipeline, scikit-learn==1.9.1)
- data/cluster_segment_mapping.json                      (raw K-Means cluster ID 0..5 -> S1..S6 name mapping)
- data/week3_clustering_summary.json                     (all metrics, deposit audit, DBSCAN, Gower & ablations)
- data/charts/01_*.png .. 07_*.png                       (seven 300-DPI figures)
- .python-version, requirements.txt, README.txt

REPRODUCING FROM SCRATCH
------------------------
    pip install -r requirements.txt
    python3 week3_customer_segmentation.py
