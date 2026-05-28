"""
Data ingestion — load and parse instruction datasets from various formats.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class DataIngestion:
    """Load instruction-tuning data from JSON, JSONL, CSV, and Parquet."""

    REQUIRED_FIELDS = {"instruction"}
    OPTIONAL_FIELDS = {"input", "output", "category", "source"}

    def load(self, path: str) -> List[Dict]:
        """Load data based on file extension."""
        ext = Path(path).suffix.lower()
        loaders = {
            ".jsonl": self._load_jsonl,
            ".json": self._load_json,
            ".csv": self._load_csv,
            ".parquet": self._load_parquet,
        }
        loader = loaders.get(ext)
        if loader is None:
            raise ValueError(f"Unsupported format: {ext}")

        records = loader(path)
        records = self._validate(records)
        logger.info("Loaded %d valid records from %s", len(records), path)
        return records

    def _load_jsonl(self, path: str) -> List[Dict]:
        records = []
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    def _load_json(self, path: str) -> List[Dict]:
        with open(path, "r") as f:
            data = json.load(f)
        return data if isinstance(data, list) else [data]

    def _load_csv(self, path: str) -> List[Dict]:
        df = pd.read_csv(path)
        return df.to_dict(orient="records")

    def _load_parquet(self, path: str) -> List[Dict]:
        df = pd.read_parquet(path)
        return df.to_dict(orient="records")

    def _validate(self, records: List[Dict]) -> List[Dict]:
        """Keep only records with required fields and non-empty instruction."""
        valid = []
        skipped = 0
        for r in records:
            if not self.REQUIRED_FIELDS.issubset(r.keys()):
                skipped += 1
                continue
            if not r["instruction"] or not isinstance(r["instruction"], str):
                skipped += 1
                continue
            # Normalize optional fields
            for field in self.OPTIONAL_FIELDS:
                r.setdefault(field, "")
            valid.append(r)
        if skipped:
            logger.warning("Skipped %d invalid records.", skipped)
        return valid

    @staticmethod
    def save_jsonl(records: List[Dict], path: str):
        """Save records to JSONL."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        logger.info("Saved %d records to %s", len(records), path)
