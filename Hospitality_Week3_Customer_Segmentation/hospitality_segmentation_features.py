"""
Reusable scikit-learn feature transformer for Week 3 Hospitality Customer Segmentation.
Bundled as an importable module so joblib-serialized end-to-end pipelines can score
raw cleaned PMS booking DataFrames directly without training-serving skew.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


FEATURE_COLS = [
    "lead_time_log",
    "total_nights_log",
    "weekend_ratio",
    "adr_winsor",
    "special_requests",
    "party_size_cap",
    "is_domestic_prt",
]

FEATURE_LABELS = {
    "lead_time_log": "Lead Time (log1p)",
    "total_nights_log": "Total Nights (log1p)",
    "weekend_ratio": "Weekend Night Share",
    "adr_winsor": "ADR (EUR, Winsorized)",
    "special_requests": "Special Requests",
    "party_size_cap": "Party Size (Capped 6)",
    "is_domestic_prt": "Domestic Guest (PRT)",
}


class HospitalityFeatureBuilder(BaseEstimator, TransformerMixin):
    """
    Deterministic pre-stay behavioral & demographic feature builder for hotel bookings.

    Parameters
    ----------
    adr_quantile : float, default=0.995
        Upper quantile learned during fit() to winsorize extreme ADR values.
    party_cap : int, default=6
        Maximum party size cap to prevent rare large-group outliers from distorting distances.
    """

    def __init__(self, adr_quantile: float = 0.995, party_cap: int = 6):
        self.adr_quantile = adr_quantile
        self.party_cap = party_cap

    def fit(self, X: pd.DataFrame, y=None):
        self.adr_cap_ = float(X["adr"].quantile(self.adr_quantile))
        self.feature_names_out_ = list(FEATURE_COLS)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        total_nights = X["stays_in_weekend_nights"] + X["stays_in_week_nights"]
        total_guests = X["adults"] + X["children"].fillna(0) + X["babies"]
        country = X["country"].fillna("Unknown")
        return np.column_stack([
            np.log1p(X["lead_time"].astype(float)),
            np.log1p(total_nights.astype(float)),
            (X["stays_in_weekend_nights"] / total_nights).astype(float),
            X["adr"].clip(upper=self.adr_cap_).astype(float),
            X["total_of_special_requests"].astype(float),
            total_guests.clip(upper=self.party_cap).astype(float),
            (country == "PRT").astype(float),
        ])

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURE_COLS, dtype=object)
