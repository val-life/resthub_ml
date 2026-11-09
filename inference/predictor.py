"""Inference pipeline for the packaged recommendation model bundle."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .bundle import load_and_verify_manifest
from .content import score_content_models
from .family_counts import Stage1FamilyCountPredictor
from .inputs import prepare_inference_features
from .neighbors import ProfileNeighborStore
from .pickle_compat import register_legacy_pickle_modules
from .ranking import fuse_branch_scores, select_top_k
from .schema import CONTENT_FUSION_WEIGHT


@dataclass(frozen=True)
class PredictionBatch:
    """Row-aligned Stage 1 counts, branch scores, hybrid ranks, and selections."""

    family_counts: pd.DataFrame
    content_scores: pd.DataFrame
    collaborative_scores: pd.DataFrame
    hybrid_rank_scores: pd.DataFrame
    selected_strategy_ids: pd.Series


class RecommendationPipeline:
    """Load the inference bundle and return three family-quota strategies."""

    def __init__(
        self,
        content_models: dict[str, Any],
        neighbor_store: ProfileNeighborStore,
        stage1_predictor: Stage1FamilyCountPredictor,
        *,
        artifact_dir: str | Path | None = None,
    ) -> None:
        self.content_models = content_models
        self.neighbor_store = neighbor_store
        self.stage1_predictor = stage1_predictor
        self.artifact_dir = Path(artifact_dir) if artifact_dir is not None else None

    @classmethod
    def load(cls, artifact_dir: str | Path) -> "RecommendationPipeline":
        output_dir = Path(artifact_dir)
        manifest = load_and_verify_manifest(output_dir)
        content_filename = manifest["artifacts"]["content_models"]
        neighbor_filename = manifest["artifacts"]["neighbor_store"]
        stage1_filename = manifest["artifacts"]["stage1_model"]

        register_legacy_pickle_modules()
        content_models = joblib.load(output_dir / content_filename)
        neighbor_store = joblib.load(output_dir / neighbor_filename)
        stage1_predictor = Stage1FamilyCountPredictor(output_dir / stage1_filename)
        return cls(
            content_models,
            neighbor_store,
            stage1_predictor,
            artifact_dir=output_dir,
        )

    def predict(self, raw_records: pd.DataFrame) -> PredictionBatch:
        """Predict family quotas and select three strategies for each raw row."""
        cleaned_features = prepare_inference_features(raw_records)
        family_counts = self.stage1_predictor.predict_counts(raw_records)
        content_scores = score_content_models(self.content_models, cleaned_features)
        collaborative_scores = self.neighbor_store.score(cleaned_features)
        _, _, hybrid_ranks = fuse_branch_scores(
            content_scores,
            collaborative_scores,
            content_weight=CONTENT_FUSION_WEIGHT,
        )
        selected = select_top_k(family_counts, hybrid_ranks)
        return PredictionBatch(
            family_counts=family_counts,
            content_scores=content_scores,
            collaborative_scores=collaborative_scores,
            hybrid_rank_scores=hybrid_ranks,
            selected_strategy_ids=selected,
        )
