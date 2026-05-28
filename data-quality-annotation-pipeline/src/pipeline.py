"""
End-to-end data quality and annotation pipeline.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Optional

from .config import PipelineConfig
from .ingestion import DataIngestion
from .deduplication import Deduplicator
from .toxicity_filter import ToxicityFilter
from .complexity_scorer import ComplexityScorer
from .quality_scorer import QualityScorer
from .active_learning import ActiveLearner

logger = logging.getLogger(__name__)


class AnnotationPipeline:
    """Orchestrate the full data quality pipeline."""

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.ingestion = DataIngestion()
        self.deduplicator = Deduplicator(self.config)
        self.toxicity_filter = ToxicityFilter(self.config)
        self.complexity_scorer = ComplexityScorer(self.config)
        self.quality_scorer = QualityScorer(self.config)
        self.active_learner = ActiveLearner(self.config)

    def run(self, input_path: Optional[str] = None) -> Dict:
        """Execute the full pipeline and return a summary report."""
        path = input_path or self.config.input_path
        report = {}

        # 1. Ingest
        logger.info("Step 1: Ingestion")
        records = self.ingestion.load(path)
        report["input_count"] = len(records)

        # 2. Length filter
        logger.info("Step 2: Length filtering")
        records = [
            r for r in records
            if self.config.min_instruction_length
               <= len(r["instruction"])
               <= self.config.max_instruction_length
        ]
        report["after_length_filter"] = len(records)

        # 3. Deduplication
        logger.info("Step 3: Deduplication")
        records, duplicates = self.deduplicator.deduplicate(records)
        report["duplicates_removed"] = len(duplicates)
        report["after_dedup"] = len(records)

        # 4. Toxicity filtering
        logger.info("Step 4: Toxicity filtering")
        records, toxic = self.toxicity_filter.filter(records)
        report["toxic_removed"] = len(toxic)
        report["after_toxicity"] = len(records)

        # 5. Complexity scoring
        logger.info("Step 5: Complexity scoring")
        records = self.complexity_scorer.score_batch(records)

        # 6. Quality scoring
        logger.info("Step 6: Quality scoring")
        records, low_quality = self.quality_scorer.score_batch(records)
        report["low_quality_removed"] = len(low_quality)
        report["output_count"] = len(records)

        # 7. Active learning selection
        logger.info("Step 7: Active learning selection")
        al_samples = self.active_learner.select(records)
        report["active_learning_selected"] = len(al_samples)

        # Save outputs
        self.ingestion.save_jsonl(records, self.config.output_path)

        if self.config.save_rejected:
            rejected = duplicates + toxic + low_quality
            self.ingestion.save_jsonl(rejected, self.config.rejected_path)

        # Save report
        Path(self.config.report_path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.config.report_path, "w") as f:
            json.dump(report, f, indent=2)

        logger.info("Pipeline complete — %d → %d samples", report["input_count"], report["output_count"])
        self._print_report(report)
        return report

    @staticmethod
    def _print_report(report: Dict):
        print("\n" + "=" * 50)
        print("  DATA QUALITY PIPELINE REPORT")
        print("=" * 50)
        print(f"  Input samples:          {report['input_count']}")
        print(f"  After length filter:    {report['after_length_filter']}")
        print(f"  Duplicates removed:     {report['duplicates_removed']}")
        print(f"  Toxic removed:          {report['toxic_removed']}")
        print(f"  Low quality removed:    {report['low_quality_removed']}")
        print(f"  Final output:           {report['output_count']}")
        print(f"  Active learning batch:  {report['active_learning_selected']}")
        print("=" * 50)
