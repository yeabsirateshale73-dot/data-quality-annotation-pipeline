# Automated Data Quality & Annotation Pipeline for LLM Training

An end-to-end pipeline for curating, cleaning, and annotating instruction-tuning datasets at scale. Features embedding-based deduplication, toxicity filtering, instruction complexity ranking, and active learning feedback loops.

## Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  Raw Data    │────▶│  Ingestion   │────▶│  Dedup &     │
│  (JSON/JSONL)│     │  & Parsing   │     │  Near-Match  │
└──────────────┘     └──────────────┘     └──────┬───────┘
                                                  │
                     ┌──────────────┐     ┌──────▼───────┐
                     │  Complexity  │◀────│  Toxicity &  │
                     │  Ranking     │     │  Safety      │
                     └──────┬───────┘     │  Filtering   │
                            │             └──────────────┘
                     ┌──────▼───────┐     ┌──────────────┐
                     │  Quality     │────▶│  Curated     │
                     │  Scoring     │     │  Dataset     │
                     └──────┬───────┘     └──────────────┘
                            │
                     ┌──────▼───────┐
                     │  Active      │
                     │  Learning    │
                     └──────────────┘
```

## Project Structure

```
data-quality-annotation-pipeline/
├── src/
│   ├── __init__.py
│   ├── config.py              # Pipeline configuration
│   ├── ingestion.py           # Data loading & format parsing
│   ├── deduplication.py       # Embedding-based deduplication
│   ├── toxicity_filter.py     # Toxicity & safety scoring
│   ├── complexity_scorer.py   # Instruction complexity ranking
│   ├── quality_scorer.py      # Overall quality assessment
│   ├── active_learning.py     # Active learning sample selection
│   ├── pipeline.py            # End-to-end orchestration
│   └── utils.py               # Utility functions
├── tests/
│   └── test_pipeline.py
├── configs/
│   └── default.yaml
├── data/
│   └── README.md
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

```bash
git clone https://github.com/yeabsirateshale/data-quality-annotation-pipeline.git
cd data-quality-annotation-pipeline
pip install -r requirements.txt
```

## Quick Start

```python
from src.pipeline import AnnotationPipeline
from src.config import PipelineConfig

config = PipelineConfig(
    input_path="data/raw_instructions.jsonl",
    output_path="data/curated_dataset.jsonl",
    dedup_threshold=0.92,
    toxicity_threshold=0.3,
)

pipeline = AnnotationPipeline(config)
results = pipeline.run()
print(f"Input: {results['input_count']} → Output: {results['output_count']} samples")
```

## Key Features

- **Embedding-based deduplication**: Detect near-duplicate instructions using cosine similarity
- **Toxicity filtering**: Score and filter harmful content using transformer classifiers
- **Complexity ranking**: Rank instructions by difficulty for curriculum-style training
- **Quality scoring**: Multi-dimensional quality assessment (coherence, specificity, completeness)
- **Active learning**: Smart sample selection for human annotation to maximize labeling efficiency
- **Scalable**: Processes 500K+ samples with batch processing and FAISS indexing

## Technologies

- Python 3.10+
- Hugging Face Transformers & Sentence-Transformers
- FAISS (similarity search)
- scikit-learn
- pandas / NumPy

## License

MIT License
