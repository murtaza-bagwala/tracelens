"""Golden dataset management for LLM agent evaluation.

Provides:
- Versioned JSONL format for datasets
- Dataset generation from documents
- Review workflow (accept/edit/reject)
- Dataset health checks
- Duplicate detection

Format: Each line is a JSON object with:
{
    "id": "unique_id",
    "question": "The question or task",
    "expected": "The expected/golden answer",
    "tags": ["tag1", "tag2"],
    "status": "golden",  # or "draft", "rejected"
    "metadata": {...}
}
"""

from tracelens.dataset.golden import (
    GoldenDataset,
    GoldenItem,
    load_dataset,
    save_dataset,
)
from tracelens.dataset.health import DatasetHealthReport, check_dataset_health

__all__ = [
    "GoldenDataset",
    "GoldenItem",
    "load_dataset",
    "save_dataset",
    "DatasetHealthReport",
    "check_dataset_health",
]
