"""
Overall quality scoring — multi-dimensional assessment of instruction quality.
"""

import logging
import re
from typing import Dict, List

from .config import PipelineConfig

logger = logging.getLogger(__name__)


class QualityScorer:
    """Score instruction-output pairs on coherence, specificity, completeness, formatting."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.weights = config.quality_weights

    def _coherence_score(self, record: Dict) -> float:
        """Check if instruction and output are topically related."""
        instruction = record["instruction"].lower().split()
        output = record.get("output", "").lower().split()
        if not output:
            return 0.5  # No output to evaluate
        overlap = len(set(instruction) & set(output))
        return min(overlap / max(len(instruction), 1) * 2, 1.0)

    def _specificity_score(self, record: Dict) -> float:
        """Reward specific, actionable instructions over vague ones."""
        instruction = record["instruction"]
        # Vague patterns
        vague_patterns = ["tell me about", "what do you think", "anything about", "something"]
        for vp in vague_patterns:
            if vp in instruction.lower():
                return 0.3
        # Reward specifics: numbers, proper nouns, technical terms
        specifics = len(re.findall(r"\b[A-Z][a-z]+\b|\d+|\.py|\.js|SQL|API|HTTP", instruction))
        return min(0.4 + specifics * 0.1, 1.0)

    def _completeness_score(self, record: Dict) -> float:
        """Check if the output adequately addresses the instruction."""
        output = record.get("output", "")
        if not output.strip():
            return 0.0
        instruction_len = len(record["instruction"].split())
        output_len = len(output.split())
        # Output should generally be longer than instruction for substantial tasks
        ratio = output_len / max(instruction_len, 1)
        return min(ratio / 3, 1.0)

    def _formatting_score(self, record: Dict) -> float:
        """Assess formatting quality of the output."""
        output = record.get("output", "")
        score = 0.5
        if output and output[0].isupper():
            score += 0.1
        if output.endswith((".", "!", "?", "```")):
            score += 0.1
        if len(output) > 20:
            score += 0.2
        if not re.search(r"(.)\1{5,}", output):  # No excessive repetition
            score += 0.1
        return min(score, 1.0)

    def score(self, record: Dict) -> float:
        """Compute weighted quality score."""
        scores = {
            "coherence": self._coherence_score(record),
            "specificity": self._specificity_score(record),
            "completeness": self._completeness_score(record),
            "formatting": self._formatting_score(record),
        }
        total = sum(scores[k] * self.weights.get(k, 0.25) for k in scores)
        return round(total, 4)

    def score_batch(self, records: List[Dict]) -> List[Dict]:
        """Score and filter records by quality threshold."""
        scored = []
        rejected = []
        for r in records:
            r["quality_score"] = self.score(r)
            if r["quality_score"] >= self.config.min_quality_score:
                scored.append(r)
            else:
                rejected.append(r)

        logger.info(
            "Quality scoring: %d passed, %d rejected (threshold=%.2f)",
            len(scored), len(rejected), self.config.min_quality_score,
        )
        return scored, rejected
