"""Score the packaged family-local content models."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from .schema import CONTENT_FEATURES_BY_FAMILY, STRATEGY_IDS, STRATEGY_TO_FAMILY


def score_content_models(
    models: Mapping[str, Any],
    features: pd.DataFrame,
) -> pd.DataFrame:
    """Return independent positive-class scores for all 19 strategies."""
    missing_models = [
        strategy_id for strategy_id in STRATEGY_IDS if strategy_id not in models
    ]
    if missing_models:
        raise ValueError(f"Content model bundle is missing strategies: {missing_models}")

    scores = np.empty((len(features), len(STRATEGY_IDS)), dtype=float)
    for column_index, strategy_id in enumerate(STRATEGY_IDS):
        family = STRATEGY_TO_FAMILY[strategy_id]
        feature_columns = CONTENT_FEATURES_BY_FAMILY[family]
        model = models[strategy_id]
        classifier = model.named_steps["classifier"]
        positive_columns = np.flatnonzero(classifier.classes_ == 1)
        if positive_columns.size != 1:
            raise RuntimeError(
                f"Content model for strategy {strategy_id} has no unique positive class."
            )
        scores[:, column_index] = model.predict_proba(
            features.loc[:, list(feature_columns)]
        )[:, int(positive_columns[0])]

    if not np.isfinite(scores).all():
        raise RuntimeError("Content models produced non-finite scores.")
    return pd.DataFrame(scores, index=features.index, columns=list(STRATEGY_IDS))
