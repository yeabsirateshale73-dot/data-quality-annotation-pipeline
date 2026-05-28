"""
Embedding-based deduplication — detect and remove near-duplicate instructions.
"""

import logging
from typing import Dict, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

from .config import PipelineConfig

logger = logging.getLogger(__name__)


class Deduplicator:
    """Remove near-duplicate samples using embedding similarity."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.model = SentenceTransformer(config.embedding_model)
        self._embeddings: np.ndarray = None

    def deduplicate(self, records: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        """Return (unique_records, duplicate_records)."""
        logger.info("Computing embeddings for %d records …", len(records))
        texts = [r[self.config.dedup_field] for r in records]
        embeddings = self.model.encode(
            texts, batch_size=self.config.batch_size, show_progress_bar=True,
            normalize_embeddings=True,
        )
        self._embeddings = embeddings

        # Build FAISS index
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)  # Inner product = cosine for normalized vectors
        index.add(embeddings.astype(np.float32))

        # Find duplicates
        k = min(10, len(records))
        scores, indices = index.search(embeddings.astype(np.float32), k)

        duplicates = set()
        for i in range(len(records)):
            if i in duplicates:
                continue
            for j_idx in range(1, k):  # Skip self-match at position 0
                j = indices[i][j_idx]
                sim = scores[i][j_idx]
                if sim >= self.config.dedup_threshold and j > i and j not in duplicates:
                    duplicates.add(j)

        unique = [r for i, r in enumerate(records) if i not in duplicates]
        dupes = [r for i, r in enumerate(records) if i in duplicates]

        logger.info(
            "Deduplication: %d → %d unique (%d duplicates removed)",
            len(records), len(unique), len(dupes),
        )
        return unique, dupes

    @property
    def embeddings(self) -> np.ndarray:
        return self._embeddings
