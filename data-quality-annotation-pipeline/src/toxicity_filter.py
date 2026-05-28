"""
Toxicity and safety filtering using transformer classifiers.
"""

import logging
from typing import Dict, List, Tuple

import numpy as np
from transformers import pipeline as hf_pipeline

from .config import PipelineConfig

logger = logging.getLogger(__name__)


class ToxicityFilter:
    """Filter samples exceeding toxicity thresholds."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        logger.info("Loading toxicity model: %s", config.toxicity_model)
        self.classifier = hf_pipeline(
            "text-classification",
            model=config.toxicity_model,
            top_k=None,
            truncation=True,
            max_length=512,
        )

    def score_batch(self, texts: List[str]) -> List[float]:
        """Return toxicity scores (0–1) for a batch of texts."""
        scores = []
        for i in range(0, len(texts), self.config.batch_size):
            batch = texts[i : i + self.config.batch_size]
            results = self.classifier(batch)
            for result in results:
                # Find the 'toxic' label score
                toxic_score = 0.0
                for label_dict in result:
                    if "toxic" in label_dict["label"].lower():
                        toxic_score = max(toxic_score, label_dict["score"])
                scores.append(toxic_score)
        return scores

    def filter(self, records: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        """Split records into clean and toxic sets."""
        texts = [
            f"{r['instruction']} {r.get('output', '')}".strip()
            for r in records
        ]
        scores = self.score_batch(texts)

        clean, toxic = [], []
        for record, score in zip(records, scores):
            record["toxicity_score"] = round(score, 4)
            if score <= self.config.toxicity_threshold:
                clean.append(record)
            else:
                toxic.append(record)

        logger.info(
            "Toxicity filter: %d clean, %d toxic (threshold=%.2f)",
            len(clean), len(toxic), self.config.toxicity_threshold,
        )
        return clean, toxic
