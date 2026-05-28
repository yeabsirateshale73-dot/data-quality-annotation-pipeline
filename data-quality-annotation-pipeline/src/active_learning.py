"""
Active learning — select the most informative samples for human annotation.
"""

import logging
from typing import Dict, List

import numpy as np

from .config import PipelineConfig

logger = logging.getLogger(__name__)


class ActiveLearner:
    """Select samples for annotation using uncertainty-based strategies."""

    def __init__(self, config: PipelineConfig):
        self.config = config

    def select(self, records: List[Dict], budget: int = None) -> List[Dict]:
        """Select the most informative samples for human review."""
        budget = budget or self.config.active_learning_budget
        strategy = self.config.uncertainty_strategy

        if strategy == "entropy":
            return self._entropy_selection(records, budget)
        elif strategy == "margin":
            return self._margin_selection(records, budget)
        elif strategy == "random":
            return self._random_selection(records, budget)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    def _entropy_selection(self, records: List[Dict], budget: int) -> List[Dict]:
        """Select samples with highest quality-score uncertainty (near threshold)."""
        threshold = self.config.min_quality_score
        # Samples closest to the quality threshold are most uncertain
        scored = [
            (i, abs(r.get("quality_score", 0.5) - threshold))
            for i, r in enumerate(records)
        ]
        scored.sort(key=lambda x: x[1])  # Smallest distance = most uncertain
        selected_indices = [i for i, _ in scored[:budget]]

        selected = [records[i] for i in selected_indices]
        for s in selected:
            s["active_learning_selected"] = True
            s["selection_reason"] = "entropy_uncertainty"

        logger.info("Entropy selection: %d samples selected.", len(selected))
        return selected

    def _margin_selection(self, records: List[Dict], budget: int) -> List[Dict]:
        """Select samples with smallest margin between complexity and quality."""
        scored = []
        for i, r in enumerate(records):
            quality = r.get("quality_score", 0.5)
            complexity = r.get("complexity_score", 0.5)
            margin = abs(quality - complexity)
            scored.append((i, margin))
        scored.sort(key=lambda x: x[1])
        selected_indices = [i for i, _ in scored[:budget]]

        selected = [records[i] for i in selected_indices]
        for s in selected:
            s["active_learning_selected"] = True
            s["selection_reason"] = "margin_uncertainty"

        logger.info("Margin selection: %d samples selected.", len(selected))
        return selected

    def _random_selection(self, records: List[Dict], budget: int) -> List[Dict]:
        """Random baseline selection."""
        np.random.seed(self.config.seed)
        indices = np.random.choice(len(records), size=min(budget, len(records)), replace=False)
        selected = [records[i] for i in indices]
        for s in selected:
            s["active_learning_selected"] = True
            s["selection_reason"] = "random"

        logger.info("Random selection: %d samples selected.", len(selected))
        return selected
