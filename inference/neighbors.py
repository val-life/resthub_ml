from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import (
    COLLABORATIVE_FEATURES,
    COLLABORATIVE_NUMERIC_COLUMNS,
    NEIGHBOR_DISTANCE_DECAY,
    NEIGHBOR_K,
    NEIGHBOR_PRIOR_STRENGTH,
    STRATEGY_IDS,
)


MISSING_CATEGORY = "<STAGE2_MISSING>"


class ProfileNeighborStore:
    """Mixed-type reference profiles and their implicit strategy feedback."""

    def __init__(
        self,
        numeric_profiles: np.ndarray,
        categorical_profiles: np.ndarray,
        strategy_targets: np.ndarray,
        numeric_min: np.ndarray,
        numeric_max: np.ndarray,
        *,
        k: int = NEIGHBOR_K,
        distance_decay: float = NEIGHBOR_DISTANCE_DECAY,
        prior_strength: float = NEIGHBOR_PRIOR_STRENGTH,
    ) -> None:
        if numeric_profiles.ndim != 2 or categorical_profiles.ndim != 2:
            raise ValueError("Neighbor feature arrays must be two-dimensional.")
        if strategy_targets.ndim != 2 or strategy_targets.shape[1] != len(STRATEGY_IDS):
            raise ValueError("Neighbor targets must have one column for each strategy.")
        profile_count = numeric_profiles.shape[0]
        if profile_count == 0 or categorical_profiles.shape[0] != profile_count:
            raise ValueError("Neighbor profiles must contain at least one aligned row.")
        if strategy_targets.shape[0] != profile_count:
            raise ValueError("Neighbor profiles and strategy targets must align by row.")
        if numeric_profiles.shape[1] != len(COLLABORATIVE_NUMERIC_COLUMNS):
            raise ValueError("Unexpected collaborative numeric feature count.")
        if categorical_profiles.shape[1] != len(COLLABORATIVE_FEATURES) - len(
            COLLABORATIVE_NUMERIC_COLUMNS
        ):
            raise ValueError("Unexpected collaborative categorical feature count.")
        if numeric_min.shape != (numeric_profiles.shape[1],) or numeric_max.shape != (
            numeric_profiles.shape[1],
        ):
            raise ValueError("Numeric training ranges do not match the profile schema.")
        if k < 1 or distance_decay < 0 or prior_strength < 0:
            raise ValueError("Neighbor settings must be nonnegative and K must be positive.")
        if not np.isin(strategy_targets, [0, 1]).all():
            raise ValueError("Neighbor strategy targets must be binary.")

        self.numeric_profiles = np.asarray(numeric_profiles, dtype=float)
        self.categorical_profiles = np.asarray(categorical_profiles, dtype=object)
        self.strategy_targets = np.asarray(strategy_targets, dtype=float)
        self.numeric_min = np.asarray(numeric_min, dtype=float)
        self.numeric_max = np.asarray(numeric_max, dtype=float)
        self.k = int(k)
        self.distance_decay = float(distance_decay)
        self.prior_strength = float(prior_strength)
        self.strategy_prevalence = self.strategy_targets.mean(axis=0)

    @property
    def profile_count(self) -> int:
        return int(self.strategy_targets.shape[0])

    def score(
        self,
        context_features: pd.DataFrame,
    ) -> pd.DataFrame:
        """Score rows from their nearest stored reference profiles."""
        context = context_features.loc[:, list(COLLABORATIVE_FEATURES)]
        query_numeric = context.loc[:, list(COLLABORATIVE_NUMERIC_COLUMNS)].to_numpy(
            dtype=float
        )
        query_numeric[~np.isfinite(query_numeric)] = np.nan
        query_categorical = _categorical_array(context)

        scores = np.empty((len(context), len(STRATEGY_IDS)), dtype=float)
        profile_positions = np.arange(self.profile_count, dtype=np.int64)
        numeric_ranges = self.numeric_max - self.numeric_min
        numeric_ranges[~np.isfinite(numeric_ranges)] = 0.0

        for query_position in range(len(context)):
            distances = self._distances(
                query_numeric[query_position],
                query_categorical[query_position],
                numeric_ranges,
            )
            candidates = profile_positions
            # The index is the secondary key so equal-distance neighbors are stable.
            order = np.lexsort((candidates, distances[candidates]))
            neighbor_positions = candidates[order[: min(self.k, candidates.size)]]
            neighbor_distances = distances[neighbor_positions]
            weights = np.exp(-self.distance_decay * neighbor_distances)
            weighted_votes = weights @ self.strategy_targets[neighbor_positions]
            total_weight = float(weights.sum())
            denominator = total_weight + self.prior_strength
            if denominator <= 0:
                scores[query_position] = self.strategy_prevalence
            else:
                scores[query_position] = (
                    weighted_votes + self.prior_strength * self.strategy_prevalence
                ) / denominator

        if not np.isfinite(scores).all():
            raise RuntimeError("Collaborative branch produced non-finite scores.")
        return pd.DataFrame(scores, index=context_features.index, columns=list(STRATEGY_IDS))

    def _distances(
        self,
        query_numeric: np.ndarray,
        query_categorical: np.ndarray,
        numeric_ranges: np.ndarray,
    ) -> np.ndarray:
        distance_sum = np.zeros(self.profile_count, dtype=float)

        for column_index in range(self.numeric_profiles.shape[1]):
            training_values = self.numeric_profiles[:, column_index]
            observed_training = np.isfinite(training_values)
            query_value = query_numeric[column_index]
            if not np.isfinite(query_value):
                field_distance = np.where(observed_training, 1.0, 0.0)
            else:
                if numeric_ranges[column_index] > 0:
                    difference = np.abs(training_values - query_value) / numeric_ranges[
                        column_index
                    ]
                    difference = np.clip(difference, 0.0, 1.0)
                else:
                    difference = (training_values != query_value).astype(float)
                field_distance = np.where(observed_training, difference, 1.0)
            distance_sum += field_distance

        for column_index in range(self.categorical_profiles.shape[1]):
            field_distance = (
                self.categorical_profiles[:, column_index]
                != query_categorical[column_index]
            ).astype(float)
            distance_sum += field_distance

        return distance_sum / len(COLLABORATIVE_FEATURES)


def _categorical_array(context: pd.DataFrame) -> np.ndarray:
    categorical_columns = [
        column for column in COLLABORATIVE_FEATURES if column not in COLLABORATIVE_NUMERIC_COLUMNS
    ]
    values = np.empty((len(context), len(categorical_columns)), dtype=object)
    for column_index, column in enumerate(categorical_columns):
        raw_values = context[column].to_numpy(dtype=object)
        values[:, column_index] = [
            MISSING_CATEGORY if pd.isna(value) else str(value) for value in raw_values
        ]
    return values
