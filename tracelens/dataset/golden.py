"""Golden dataset format and management.

The golden dataset is the source of truth for evaluation. It contains
human-verified question/answer pairs that the agent should correctly handle.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional, Union

DATASET_VERSION = "1.0"


@dataclass
class GoldenItem:
    """A single item in the golden dataset."""

    id: str
    question: str
    expected: str
    tags: list[str] = field(default_factory=list)
    status: str = "golden"  # golden, draft, rejected
    metadata: dict[str, Any] = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)
    created_at: Optional[str] = None
    updated_at: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc).isoformat()
        self.updated_at = datetime.now(timezone.utc).isoformat()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GoldenItem":
        return cls(
            id=data.get("id", str(uuid.uuid4())[:8]),
            question=data.get("question", ""),
            expected=data.get("expected", ""),
            tags=data.get("tags", []),
            status=data.get("status", "golden"),
            metadata=data.get("metadata", {}),
            sources=data.get("sources", []),
            created_at=data.get("created_at"),
            updated_at=data.get("updated_at"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "question": self.question,
            "expected": self.expected,
            "tags": self.tags,
            "status": self.status,
            "metadata": self.metadata,
            "sources": self.sources,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    def is_golden(self) -> bool:
        return self.status == "golden"

    def is_draft(self) -> bool:
        return self.status == "draft"


@dataclass
class GoldenDataset:
    """A versioned collection of golden items."""

    name: str
    version: str = DATASET_VERSION
    description: str = ""
    items: list[GoldenItem] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: Optional[str] = None
    updated_at: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc).isoformat()
        self.updated_at = datetime.now(timezone.utc).isoformat()

    @property
    def golden_items(self) -> list[GoldenItem]:
        """Get only items with status='golden'."""
        return [item for item in self.items if item.is_golden()]

    @property
    def draft_items(self) -> list[GoldenItem]:
        """Get only items with status='draft'."""
        return [item for item in self.items if item.is_draft()]

    def add_item(self, item: GoldenItem) -> None:
        """Add an item to the dataset."""
        self.items.append(item)
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def get_item(self, item_id: str) -> Optional[GoldenItem]:
        """Get an item by ID."""
        for item in self.items:
            if item.id == item_id:
                return item
        return None

    def update_item(self, item_id: str, **updates: Any) -> bool:
        """Update an item's fields."""
        item = self.get_item(item_id)
        if not item:
            return False

        for key, value in updates.items():
            if hasattr(item, key):
                setattr(item, key, value)

        item.updated_at = datetime.now(timezone.utc).isoformat()
        self.updated_at = datetime.now(timezone.utc).isoformat()
        return True

    def promote_to_golden(self, item_id: str) -> bool:
        """Change an item's status from draft to golden."""
        return self.update_item(item_id, status="golden")

    def reject_item(self, item_id: str) -> bool:
        """Change an item's status to rejected."""
        return self.update_item(item_id, status="rejected")

    def get_tags(self) -> set[str]:
        """Get all unique tags in the dataset."""
        tags = set()
        for item in self.items:
            tags.update(item.tags)
        return tags

    def filter_by_tag(self, tag: str) -> list[GoldenItem]:
        """Get items with a specific tag."""
        return [item for item in self.items if tag in item.tags]

    def filter_by_status(self, status: str) -> list[GoldenItem]:
        """Get items with a specific status."""
        return [item for item in self.items if item.status == status]

    def to_manifest(self) -> dict[str, Any]:
        """Generate a manifest/header for the dataset."""
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "metadata": self.metadata,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "stats": {
                "total_items": len(self.items),
                "golden_items": len(self.golden_items),
                "draft_items": len(self.draft_items),
                "tags": sorted(self.get_tags()),
            },
        }

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self) -> Iterator[GoldenItem]:
        return iter(self.items)


def load_dataset(path: Union[str, Path]) -> GoldenDataset:
    """Load a golden dataset from JSONL file.

    Format:
    - First line (optional): manifest with dataset metadata
    - Remaining lines: one GoldenItem per line

    Args:
        path: Path to the JSONL file

    Returns:
        GoldenDataset instance
    """
    path = Path(path)
    items: list[GoldenItem] = []
    manifest: dict[str, Any] = {}

    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            try:
                data = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {i + 1}: {e}") from e

            # Check if this is a manifest line
            if i == 0 and "version" in data and "name" in data and "question" not in data:
                manifest = data
            else:
                items.append(GoldenItem.from_dict(data))

    return GoldenDataset(
        name=manifest.get("name", path.stem),
        version=manifest.get("version", DATASET_VERSION),
        description=manifest.get("description", ""),
        items=items,
        metadata=manifest.get("metadata", {}),
        created_at=manifest.get("created_at"),
        updated_at=manifest.get("updated_at"),
    )


def save_dataset(dataset: GoldenDataset, path: Union[str, Path]) -> None:
    """Save a golden dataset to JSONL file.

    Args:
        dataset: The dataset to save
        path: Output path
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Update timestamp
    dataset.updated_at = datetime.now(timezone.utc).isoformat()

    with open(path, "w", encoding="utf-8") as f:
        # Write manifest as first line
        manifest = dataset.to_manifest()
        f.write(json.dumps(manifest) + "\n")

        # Write each item
        for item in dataset.items:
            f.write(item.to_json() + "\n")


def create_dataset(
    name: str,
    description: str = "",
    metadata: Optional[dict[str, Any]] = None,
) -> GoldenDataset:
    """Create a new empty golden dataset.

    Args:
        name: Dataset name
        description: Optional description
        metadata: Optional additional metadata

    Returns:
        New GoldenDataset instance
    """
    return GoldenDataset(
        name=name,
        description=description,
        metadata=metadata or {},
    )
