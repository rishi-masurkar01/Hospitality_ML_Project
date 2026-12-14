"""
Standalone leak-free row-wise feature engineering transformer for the
TripAdvisor 2012 Multi-Aspect Hotel Guest Satisfaction project (Week 2).

Author: Krishna M
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ASPECT_COLS = [
    "cleanliness",
    "value",
    "location",
    "rooms",
    "sleep_quality",
]

BASE_NUMERIC_COLS = ASPECT_COLS + [
    "review_char_len",
    "title_char_len",
    "prior_user_reviews",
    "post_month",
    "is_weekend_post",
]


class HotelSatisfactionFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Strictly row-wise hospitality feature engineering transformer.
    Zero cross-row statistics are computed, preventing any train/test leakage.

    When include_engineered=False, passes through the 10 raw structured inputs.
    When include_engineered=True, adds 10 hospitality domain features:
      - core_room_score      : mean of rooms, cleanliness, sleep_quality
      - aspect_rating_mean   : mean across all 5 hotel aspect ratings
      - aspect_rating_std    : row-wise standard deviation across 5 aspects
      - min_aspect_rating    : lowest aspect rating (weakest-link signal)
      - max_aspect_rating    : highest aspect rating
      - aspect_rating_range  : max - min spread across aspects
      - n_low_aspects_le2    : count of aspects rated <= 2 (severe failures)
      - n_high_aspects_ge4   : count of aspects rated >= 4 (strong positives)
      - room_vs_location_gap : core_room_score - location
      - log_review_len       : log1p(review_char_len) for skewed review length
    """

    def __init__(self, include_engineered=True):
        self.include_engineered = include_engineered

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        if self.include_engineered:
            rated = df[ASPECT_COLS].astype(float)
            core_room = df[["rooms", "cleanliness", "sleep_quality"]].astype(float).mean(axis=1)
            df["core_room_score"] = core_room
            df["aspect_rating_mean"] = rated.mean(axis=1)
            df["aspect_rating_std"] = rated.std(axis=1).fillna(0.0)
            df["min_aspect_rating"] = rated.min(axis=1)
            df["max_aspect_rating"] = rated.max(axis=1)
            df["aspect_rating_range"] = df["max_aspect_rating"] - df["min_aspect_rating"]
            df["n_low_aspects_le2"] = (rated <= 2.0).sum(axis=1).astype(float)
            df["n_high_aspects_ge4"] = (rated >= 4.0).sum(axis=1).astype(float)
            df["room_vs_location_gap"] = core_room - df["location"].astype(float)
            df["log_review_len"] = np.log1p(np.maximum(df["review_char_len"].astype(float), 0.0))
        return df
