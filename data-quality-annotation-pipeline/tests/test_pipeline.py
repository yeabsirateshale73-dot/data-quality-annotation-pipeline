"""Unit tests for the Data Quality & Annotation Pipeline."""

import pytest
from src.config import PipelineConfig
from src.ingestion import DataIngestion
from src.complexity_scorer import ComplexityScorer
from src.quality_scorer import QualityScorer


class TestConfig:
    def test_defaults(self):
        cfg = PipelineConfig()
        assert cfg.dedup_threshold == 0.92
        assert cfg.toxicity_threshold == 0.3


class TestIngestion:
    def test_validate_records(self):
        loader = DataIngestion()
        records = [
            {"instruction": "Hello world", "output": "Hi!"},
            {"no_instruction": "broken"},
            {"instruction": "", "output": "empty"},
        ]
        valid = loader._validate(records)
        assert len(valid) == 1
        assert valid[0]["instruction"] == "Hello world"


class TestComplexityScorer:
    def test_simple_instruction(self):
        cfg = PipelineConfig()
        scorer = ComplexityScorer(cfg)
        record = {"instruction": "What is Python?"}
        score = scorer.score(record)
        assert 0 <= score <= 1

    def test_complex_instruction(self):
        cfg = PipelineConfig()
        scorer = ComplexityScorer(cfg)
        record = {"instruction": "Analyze and compare the performance of three sorting algorithms, then implement the most efficient one in Python with step-by-step optimization."}
        score = scorer.score(record)
        assert score > 0.3


class TestQualityScorer:
    def test_good_quality(self):
        cfg = PipelineConfig()
        scorer = QualityScorer(cfg)
        record = {"instruction": "Explain Python decorators.", "output": "Python decorators are a powerful feature that allows you to modify the behavior of functions."}
        score = scorer.score(record)
        assert score > 0.3

    def test_empty_output(self):
        cfg = PipelineConfig()
        scorer = QualityScorer(cfg)
        record = {"instruction": "Explain something.", "output": ""}
        score = scorer.score(record)
        assert score < 0.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
