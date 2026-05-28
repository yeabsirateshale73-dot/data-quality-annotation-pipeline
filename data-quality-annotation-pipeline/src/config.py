"""
Configuration for the Data Quality & Annotation Pipeline.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class PipelineConfig:
    """Top-level pipeline configuration."""
    input_path: str = "data/raw_instructions.jsonl"
    output_path: str = "data/curated_dataset.jsonl"
    batch_size: int = 512
    seed: int = 42

    # Deduplication
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    dedup_threshold: float = 0.92       # Cosine similarity threshold
    dedup_field: str = "instruction"

    # Toxicity
    toxicity_model: str = "unitary/toxic-bert"
    toxicity_threshold: float = 0.3     # Max allowed toxicity score

    # Complexity
    complexity_bins: int = 5            # Number of difficulty levels
    min_instruction_length: int = 10
    max_instruction_length: int = 2048

    # Quality scoring
    min_quality_score: float = 0.5
    quality_weights: dict = field(default_factory=lambda: {
        "coherence": 0.3,
        "specificity": 0.3,
        "completeness": 0.2,
        "formatting": 0.2,
    })

    # Active learning
    active_learning_budget: int = 1000  # Samples to select for annotation
    uncertainty_strategy: str = "entropy"  # "entropy" | "margin" | "random"

    # Output
    save_rejected: bool = True
    rejected_path: str = "data/rejected_samples.jsonl"
    report_path: str = "data/quality_report.json"
