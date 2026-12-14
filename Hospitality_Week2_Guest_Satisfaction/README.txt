Week 2 Task: Predictive Analytics for Hospitality Guest Satisfaction
Author: Krishna M
Date: December 2026

====================================================================
1. PROJECT OVERVIEW & REAL HOTEL DATASET
====================================================================
This self-contained project builds, validates, audits, and documents a
retrospective binary classification model on 201,295 real English-
language TripAdvisor hotel reviews from 2012.

- Dataset: TripAdvisor Multi-Aspect Hotel Reviews (2012)
- Public Source: https://huggingface.co/datasets/jniimi/tripadvisor-review-rating
- Original Corpus: Li, Ott, & Cardie (2013), EMNLP 2013
  (https://aclanthology.org/D13-1199/)
- License: Apache-2.0 (Hugging Face distribution)
- Local Structured CSV: data/tripadvisor_hotel_reviews_2012.csv
  (201,295 rows x 12 columns; 0 nulls; 0 duplicate review IDs)
- Verified SHA-256:
  46bf799da183ec1206cc7e9b98ec8367a49a0cb22004f10f8efa94ae6a7279bd
- Scope Note: The dataset includes five aspect ratings (rooms, value,
  cleanliness, sleep_quality, location) and no staff/service rating.
  Because published reviews already include the overall 1-5 star score,
  this model is intended for aspect-driver diagnostics and (after local
  validation) estimating satisfaction on internal aspect-only surveys.

Target: Satisfied (4-5 stars, 76.63%) vs. Neutral/Dissatisfied (1-3 stars, 23.37%).
Temporal Split (zero future leakage):
- Train (Jan-Aug 2012)      : 130,016 reviews (77.06% satisfied)
- Validation (Sep-Oct 2012) :  41,517 reviews (75.64% satisfied)
- Future Test (Nov-Dec 2012):  29,762 reviews (76.13% satisfied)

====================================================================
2. HEADLINE FUTURE-TEST RESULTS (Nov-Dec 2012, n = 29,762, cutoff = 0.50)
====================================================================
Selected Final Model: Tuned HistGradientBoosting (Simple Raw 10 Inputs)
(Raw 0.9730 vs. Engineered 0.9731 CV ROC-AUC — practically a tie, so the
simpler 10-feature model was selected.)

- Accuracy                : 0.9254 (92.54%)
- Balanced Accuracy       : 0.8868 (88.68%)
- Satisfied Precision     : 0.9424
- Satisfied Recall        : 0.9607
- Dissatisfied Recall     : 0.8128
- F1-Score                : 0.9515
- ROC-AUC                 : 0.9698
- PR-AUC                  : 0.9894
- Brier Score             : 0.0545
- Confusion Matrix        : TN = 5,774 | FP = 1,330 | FN = 890 | TP = 21,768

Top Predictive Hotel Drivers Among Measured Aspects (Permutation ROC-AUC Drop):
1. value (0.0461) & rooms (0.0459) — co-#1 measured drivers
3. cleanliness (0.0200)
4. sleep_quality (0.0177)
5. location (0.0046) — nearly 10x smaller drop than value or rooms
6. review_char_len (0.0014) — longer reviews are associated with lower satisfaction

Key Subgroup & Cutoff Finding:
- For stays where all 5 aspects are >= 3 (n = 24,625 in Nov-Dec test),
  overall accuracy is 92.80% but the model catches only 51.6% of unhappy
  stays at cutoff 0.50 (48.4% missed). Raising the cutoff to 0.70 raises
  that subgroup's catch rate to 68.9% on the Nov-Dec test set (and reaches
  88.3% across all unhappy Nov-Dec test reviews; 89.3% on Sep-Oct validation).

====================================================================
3. PROJECT FILES
====================================================================
- Hospitality_Week2_Guest_Satisfaction_KrishnaM.docx  (Final technical report)
- hospitality_features.py                              (Standalone transformer)
- week2_guest_satisfaction_model.py                    (Full training pipeline)
- week2_guest_satisfaction_notebook.ipynb              (Verification notebook)
- .python-version                                      (Python 3.11.2)
- requirements.txt                                     (Pinned packages)
- data/tripadvisor_hotel_reviews_2012.csv              (Real hotel dataset)
- data/week2_modeling_summary.json                     (All verified metrics)
- data/final_guest_satisfaction_model.joblib           (Saved final model)
- data/charts/01_*.png .. 07_*.png                     (7 300-DPI charts)

====================================================================
4. HOW TO REPRODUCE
====================================================================
Tested on Python 3.11.2 (see .python-version) with packages in requirements.txt:

1. Install core dependencies:
     pip install -r requirements.txt
2. Re-run the full training, temporal validation, and chart pipeline:
     python3 week2_guest_satisfaction_model.py
3. Open and run the verification notebook interactively:
     pip install jupyterlab ipykernel
     jupyter lab
   Then open week2_guest_satisfaction_notebook.ipynb and run all cells.
