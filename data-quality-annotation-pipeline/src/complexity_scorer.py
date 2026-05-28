"""
Instruction complexity ranking — score how difficult/complex an instruction is.
"""

import logging
import re
from typing import Dict, List

import numpy as np

from .config import PipelineConfig

logger = logging.getLogger(__name__)

# Indicators of higher complexity
COMPLEXITY_KEYWORDS = {
    "high": ["analyze", "compare", "evaluate", "design", "implement", "optimize",
             "debug", "refactor", "architect", "synthesize", "critique"],
    "medium": ["explain", "describe", "summarize", "calculate", "convert",
               "classify", "outline", "demonstrate"],
    "low": ["list", "name", "define", "what is", "who is", "when", "where",
            "translate", "repeat"],
}


class ComplexityScorer:
    """Rank instructions by estimated difficulty."""

    def __init__(self, config: PipelineConfig):
        self.config = config

    def score(self, record: Dict) -> float:
        """Return a complexity score between 0 and 1."""
        instruction = record["instruction"].lower()
        score = 0.0
        factors = 0

        # 1. Length-based complexity
        word_count = len(instruction.split())
        length_score = min(word_count / 100, 1.0)
        score += length_score
        factors += 1

        # 2. Keyword-based complexity
        keyword_score = 0.0
        for kw in COMPLEXITY_KEYWORDS["high"]:
            if kw in instruction:
                keyword_score = 1.0
                break
        if keyword_score == 0:
            for kw in COMPLEXITY_KEYWORDS["medium"]:
                if kw in instruction:
                    keyword_score = 0.5
                    break
        if keyword_score == 0:
            for kw in COMPLEXITY_KEYWORDS["low"]:
                if kw in instruction:
                    keyword_score = 0.2
                    break
        score += keyword_score
        factors += 1

        # 3. Multi-step detection (numbered lists, "then", "after that")
        multi_step_patterns = [
            r"\d+\.", r"first.*then", r"step \d", r"after that", r"finally",
        ]
        has_multi_step = any(re.search(p, instruction) for p in multi_step_patterns)
        if has_multi_step:
            score += 0.8
        factors += 1

        # 4. Constraint count (specific requirements)
        constraints = len(re.findall(r"must|should|ensure|at least|no more than|exactly", instruction))
        constraint_score = min(constraints / 5, 1.0)
        score += constraint_score
        factors += 1

        # 5. Code / technical markers
        if any(kw in instruction for kw in ["```", "function", "class", "algorithm", "sql", "api"]):
            score += 0.7
            factors += 1

        return round(score / factors, 4)

    def score_batch(self, records: List[Dict]) -> List[Dict]:
        """Score and annotate all records with complexity."""
        for r in records:
            r["complexity_score"] = self.score(r)

        # Assign bins
        scores = [r["complexity_score"] for r in records]
        if scores:
            bins = np.linspace(0, max(scores) + 0.001, self.config.complexity_bins + 1)
            for r in records:
                r["complexity_bin"] = int(np.digitize(r["complexity_score"], bins)) - 1

        logger.info(
            "Complexity scoring complete — mean=%.3f, std=%.3f",
            np.mean(scores) if scores else 0,
            np.std(scores) if scores else 0,
        )
        return records
