from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import (
    CONTENT_FUSION_WEIGHT,
    FAMILY_NAMES,
    FAMILY_STRATEGIES,
    STRATEGY_IDS,
)


def _validate_score_frame(scores: pd.DataFrame) -> None:
    missing_columns = [strategy_id for strategy_id in STRATEGY_IDS if strategy_id not in scores]
    if missing_columns:
        raise ValueError(f"Strategy scores are missing columns: {missing_columns}")
    values = scores.loc[:, list(STRATEGY_IDS)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Strategy scores must be finite.")


def within_family_ranks(scores: pd.DataFrame) -> pd.DataFrame:
    """Map each family's scores to average-tie ranks from 0 to 1."""
    _validate_score_frame(scores)
    result = pd.DataFrame(index=scores.index, columns=list(STRATEGY_IDS), dtype=float)
    for family in FAMILY_NAMES:
        strategy_ids = list(FAMILY_STRATEGIES[family])
        family_scores = scores.loc[:, strategy_ids]
        ranks = family_scores.rank(axis=1, method="average", ascending=True)
        denominator = max(len(strategy_ids) - 1, 1)
        result.loc[:, strategy_ids] = (ranks - 1.0) / denominator
    return result


def fuse_branch_scores(
    content_scores: pd.DataFrame,
    collaborative_scores: pd.DataFrame,
    *,
    content_weight: float = CONTENT_FUSION_WEIGHT,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return the two family-local rank frames and their weighted mean."""
    if not content_scores.index.equals(collaborative_scores.index):
        raise ValueError("Content and collaborative scores must share the same row index.")
    if not 0.0 <= content_weight <= 1.0:
        raise ValueError("content_weight must be between zero and one.")
    content_ranks = within_family_ranks(content_scores)
    collaborative_ranks = within_family_ranks(collaborative_scores)
    hybrid_ranks = (
        content_weight * content_ranks + (1.0 - content_weight) * collaborative_ranks
    )
    return content_ranks, collaborative_ranks, hybrid_ranks


def select_top_k(
    family_counts: pd.DataFrame,
    strategy_scores: pd.DataFrame,
) -> pd.Series:
    """Select exactly the family quotas, breaking score ties by strategy ID."""
    if not family_counts.index.equals(strategy_scores.index):
        raise ValueError("Family counts and strategy scores must share the same row index.")
    _validate_score_frame(strategy_scores)

    count_columns = list(FAMILY_NAMES)
    missing_counts = [family for family in count_columns if family not in family_counts]
    if missing_counts:
        raise ValueError(f"Family counts are missing columns: {missing_counts}")
    counts = family_counts.loc[:, count_columns].to_numpy(dtype=float)
    if not np.isfinite(counts).all() or not np.equal(counts, np.floor(counts)).all():
        raise ValueError("Family counts must be finite integers.")
    counts = counts.astype(int)
    capacities = np.asarray([len(FAMILY_STRATEGIES[name]) for name in FAMILY_NAMES])
    if np.any(counts < 0) or np.any(counts > capacities):
        raise ValueError("Family counts exceed the available strategy capacity.")
    if not np.all(counts.sum(axis=1) == 3):
        raise ValueError("Every family-count row must sum to exactly three.")

    score_values = strategy_scores.loc[:, list(STRATEGY_IDS)].to_numpy(dtype=float)
    score_positions = {strategy_id: index for index, strategy_id in enumerate(STRATEGY_IDS)}
    selections: list[tuple[str, ...]] = []
    for row_position, row_counts in enumerate(counts):
        selected: list[str] = []
        for family_position, family in enumerate(FAMILY_NAMES):
            take_count = int(row_counts[family_position])
            if take_count == 0:
                continue
            strategy_ids = FAMILY_STRATEGIES[family]
            ordered_ids = sorted(
                strategy_ids,
                key=lambda strategy_id: (
                    -score_values[row_position, score_positions[strategy_id]],
                    int(strategy_id),
                ),
            )
            selected.extend(ordered_ids[:take_count])
        selected_tuple = tuple(sorted(selected, key=int))
        if len(selected_tuple) != 3 or len(set(selected_tuple)) != 3:
            raise RuntimeError("Family-quota selection must produce three unique strategies.")
        selections.append(selected_tuple)

    return pd.Series(
        selections,
        index=strategy_scores.index,
        name="selected_strategy_ids",
        dtype=object,
    )
