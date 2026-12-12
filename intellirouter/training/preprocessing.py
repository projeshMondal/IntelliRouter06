"""Fold-local graph preprocessing for IntelliRouter quality-gap regression.

The capture/preparation schema stays at ten columns. The current MLP uses nine
explicitly selected columns; recent_execution_errors_last_5 is excluded because
it was constant in the first development dataset. No model outcomes are inputs.
"""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler

from .data_preparation import GRAPH_COLUMNS

RAW_GRAPH_FEATURES = tuple(GRAPH_COLUMNS)
EXCLUDED_GRAPH_FEATURES = ("recent_execution_errors_last_5",)
ML_GRAPH_FEATURES = tuple(
    name for name in RAW_GRAPH_FEATURES if name not in EXCLUDED_GRAPH_FEATURES
)
if len(RAW_GRAPH_FEATURES) != 10 or len(ML_GRAPH_FEATURES) != 9:
    raise RuntimeError("Unexpected graph schema; review the feature selection.")


def select_graph_features(X_graph, *, feature_columns):
    """Select the nine model inputs from the named, ordered raw schema.

    Reject a missing, reordered or already reduced schema rather than silently
    assigning values to incorrect features. Returns a new float32 array.
    """
    if tuple(feature_columns) != RAW_GRAPH_FEATURES:
        raise ValueError("Graph feature names/order differ from the capture schema")
    x = np.asarray(X_graph, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(RAW_GRAPH_FEATURES):
        raise ValueError(f"Expected graph array of shape (n, {len(RAW_GRAPH_FEATURES)})")
    if not np.isfinite(x).all() or (x < 0).any() or (x != np.floor(x)).any():
        raise ValueError("Raw graph features must be finite nonnegative integer counts")
    indices = [RAW_GRAPH_FEATURES.index(name) for name in ML_GRAPH_FEATURES]
    selected = x[:, indices].astype(np.float32)
    if not np.isfinite(selected).all():
        raise ValueError("Graph values exceed float32 range")
    return selected


class GraphPreprocessor:
    """Fit on training rows only; reuse the same state for validation/inference.

    The output schema is always nine columns. Any additional feature constant
    within a particular training fold is masked to zero, including at inference.
    A new instance must be fitted for each fold and for the final model.
    """

    feature_names = ML_GRAPH_FEATURES

    def fit(self, X_graph, *, feature_columns):
        x = select_graph_features(X_graph, feature_columns=feature_columns)
        if len(x) == 0:
            raise ValueError("Cannot fit preprocessing on an empty training set")
        scaler = StandardScaler().fit(x)
        self.scaler_ = scaler
        self.constant_mask_ = scaler.var_ == 0
        return self

    def transform(self, X_graph, *, feature_columns):
        if not hasattr(self, "scaler_"):
            raise RuntimeError("Fit GraphPreprocessor on training data first")
        x = select_graph_features(X_graph, feature_columns=feature_columns)
        if len(x) == 0:
            return x
        scaled = self.scaler_.transform(x)
        scaled[:, self.constant_mask_] = 0.0
        scaled = scaled.astype(np.float32, copy=False)
        if not np.isfinite(scaled).all():
            raise ValueError("Nonfinite scaled graph features")
        return scaled

    def fit_transform(self, X_graph, *, feature_columns):
        return self.fit(X_graph, feature_columns=feature_columns).transform(
            X_graph, feature_columns=feature_columns
        )
