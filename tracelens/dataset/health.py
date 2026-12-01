"""Dataset health checks and quality analysis.

Provides:
- Duplicate detection (exact and near-duplicate questions)
- Coverage analysis by tag
- Missing field detection
- Saturated item detection (items all variants get right)
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Optional

from tracelens.dataset.golden import GoldenDataset, GoldenItem


def _normalize_text(text: str) -> str:
    """Normalize text for comparison."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _similarity(text1: str, text2: str) -> float:
    """Calculate text similarity using stdlib SequenceMatcher."""
    return SequenceMatcher(None, text1, text2).ratio()


@dataclass
class DuplicateGroup:
    """A group of similar/duplicate questions."""

    items: list[GoldenItem]
    similarity: float
    is_exact: bool


@dataclass
class CoverageReport:
    """Tag coverage analysis."""

    tag: str
    count: int
    percentage: float
    item_ids: list[str]


@dataclass
class DatasetHealthReport:
    """Full health report for a dataset."""

    dataset_name: str
    total_items: int
    golden_items: int
    draft_items: int
    rejected_items: int

    # Duplicates
    exact_duplicates: list[DuplicateGroup] = field(default_factory=list)
    near_duplicates: list[DuplicateGroup] = field(default_factory=list)

    # Coverage
    tag_coverage: list[CoverageReport] = field(default_factory=list)
    untagged_items: list[str] = field(default_factory=list)

    # Missing fields
    missing_expected: list[str] = field(default_factory=list)
    missing_question: list[str] = field(default_factory=list)
    empty_expected: list[str] = field(default_factory=list)

    # Saturated items (optional, from past run)
    saturated_items: list[str] = field(default_factory=list)

    # Summary
    issues_found: int = 0
    health_score: float = 1.0

    def __post_init__(self) -> None:
        self._calculate_issues()

    def _calculate_issues(self) -> None:
        """Calculate total issues and health score."""
        issues = 0
        issues += len(self.exact_duplicates) * 3  # Exact dupes are serious
        issues += len(self.near_duplicates)
        issues += len(self.untagged_items)
        issues += len(self.missing_expected) * 2
        issues += len(self.missing_question) * 2
        issues += len(self.empty_expected)
        issues += len(self.saturated_items)

        self.issues_found = issues

        # Health score: 1.0 is perfect, 0.0 is very unhealthy
        if self.total_items == 0:
            self.health_score = 0.0
        else:
            issue_ratio = min(1.0, issues / self.total_items)
            self.health_score = max(0.0, 1.0 - issue_ratio)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "total_items": self.total_items,
            "golden_items": self.golden_items,
            "draft_items": self.draft_items,
            "rejected_items": self.rejected_items,
            "exact_duplicates_count": len(self.exact_duplicates),
            "near_duplicates_count": len(self.near_duplicates),
            "tag_coverage": [
                {"tag": c.tag, "count": c.count, "percentage": c.percentage}
                for c in self.tag_coverage
            ],
            "untagged_items_count": len(self.untagged_items),
            "missing_expected_count": len(self.missing_expected),
            "missing_question_count": len(self.missing_question),
            "empty_expected_count": len(self.empty_expected),
            "saturated_items_count": len(self.saturated_items),
            "issues_found": self.issues_found,
            "health_score": self.health_score,
        }

    def render_text(self) -> str:
        """Render as human-readable text report."""
        lines = [
            "=" * 50,
            f"Dataset Health Report: {self.dataset_name}",
            "=" * 50,
            "",
            f"Total items: {self.total_items}",
            f"  Golden: {self.golden_items}",
            f"  Drafts: {self.draft_items}",
            f"  Rejected: {self.rejected_items}",
            "",
            f"Health Score: {self.health_score:.0%}",
            f"Issues Found: {self.issues_found}",
            "",
        ]

        if self.exact_duplicates:
            lines.append(f"Exact Duplicates: {len(self.exact_duplicates)} groups")
            for group in self.exact_duplicates[:3]:
                ids = ", ".join(item.id for item in group.items)
                lines.append(f"  - {ids}")

        if self.near_duplicates:
            lines.append(f"Near Duplicates: {len(self.near_duplicates)} groups")
            for group in self.near_duplicates[:3]:
                ids = ", ".join(item.id for item in group.items)
                lines.append(f"  - {ids} ({group.similarity:.0%} similar)")

        if self.tag_coverage:
            lines.append("")
            lines.append("Tag Coverage:")
            for cov in sorted(self.tag_coverage, key=lambda c: -c.count)[:10]:
                lines.append(f"  {cov.tag}: {cov.count} items ({cov.percentage:.0%})")

        if self.untagged_items:
            lines.append(f"\nUntagged Items: {len(self.untagged_items)}")
            if len(self.untagged_items) <= 5:
                lines.append(f"  IDs: {', '.join(self.untagged_items)}")

        if self.missing_expected or self.empty_expected:
            lines.append("\nMissing/Empty Expected Answers:")
            for item_id in (self.missing_expected + self.empty_expected)[:5]:
                lines.append(f"  - {item_id}")

        if self.saturated_items:
            lines.append(f"\nSaturated Items (all variants pass): {len(self.saturated_items)}")
            if len(self.saturated_items) <= 5:
                lines.append(f"  IDs: {', '.join(self.saturated_items)}")

        lines.append("")
        lines.append("=" * 50)

        return "\n".join(lines)


def check_dataset_health(
    dataset: GoldenDataset,
    similarity_threshold: float = 0.85,
    past_run_results: Optional[dict[str, dict[str, bool]]] = None,
) -> DatasetHealthReport:
    """Analyze dataset health and generate a report.

    Args:
        dataset: The dataset to analyze
        similarity_threshold: Threshold for near-duplicate detection (0.0-1.0)
        past_run_results: Optional dict of {item_id: {variant_name: passed}}
                          for detecting saturated items

    Returns:
        DatasetHealthReport with all findings
    """
    # Basic counts
    status_counts = Counter(item.status for item in dataset.items)

    # Find duplicates
    exact_dupes, near_dupes = _find_duplicates(dataset.items, similarity_threshold)

    # Tag coverage
    tag_coverage = _analyze_tag_coverage(dataset)

    # Missing fields
    missing_expected = []
    missing_question = []
    empty_expected = []
    untagged = []

    for item in dataset.items:
        if not item.question:
            missing_question.append(item.id)
        if item.expected is None:
            missing_expected.append(item.id)
        elif not item.expected.strip():
            empty_expected.append(item.id)
        if not item.tags:
            untagged.append(item.id)

    # Saturated items
    saturated = []
    if past_run_results:
        for item_id, variant_results in past_run_results.items():
            if variant_results and all(variant_results.values()):
                saturated.append(item_id)

    return DatasetHealthReport(
        dataset_name=dataset.name,
        total_items=len(dataset.items),
        golden_items=status_counts.get("golden", 0),
        draft_items=status_counts.get("draft", 0),
        rejected_items=status_counts.get("rejected", 0),
        exact_duplicates=exact_dupes,
        near_duplicates=near_dupes,
        tag_coverage=tag_coverage,
        untagged_items=untagged,
        missing_expected=missing_expected,
        missing_question=missing_question,
        empty_expected=empty_expected,
        saturated_items=saturated,
    )


def _find_duplicates(
    items: list[GoldenItem],
    similarity_threshold: float,
) -> tuple[list[DuplicateGroup], list[DuplicateGroup]]:
    """Find exact and near-duplicate questions."""
    exact_groups: dict[str, list[GoldenItem]] = {}
    near_groups: list[DuplicateGroup] = []

    # Find exact duplicates by normalized question
    for item in items:
        normalized = _normalize_text(item.question)
        if normalized in exact_groups:
            exact_groups[normalized].append(item)
        else:
            exact_groups[normalized] = [item]

    exact_duplicates = [
        DuplicateGroup(items=group, similarity=1.0, is_exact=True)
        for group in exact_groups.values()
        if len(group) > 1
    ]

    # Find near-duplicates (slower, O(n^2))
    # Only check items that aren't already exact duplicates
    unique_items = [items[0] for items in exact_groups.values()]
    checked_pairs: set[tuple[str, str]] = set()

    for i, item1 in enumerate(unique_items):
        norm1 = _normalize_text(item1.question)

        for item2 in unique_items[i + 1 :]:
            norm2 = _normalize_text(item2.question)

            # Skip if already checked
            pair = tuple(sorted([item1.id, item2.id]))
            if pair in checked_pairs:
                continue
            checked_pairs.add(pair)

            # Check similarity
            sim = _similarity(norm1, norm2)
            if sim >= similarity_threshold and sim < 1.0:
                # Find if there's an existing group
                found_group = False
                for group in near_groups:
                    if any(item.id == item1.id or item.id == item2.id for item in group.items):
                        if item1 not in group.items:
                            group.items.append(item1)
                        if item2 not in group.items:
                            group.items.append(item2)
                        found_group = True
                        break

                if not found_group:
                    near_groups.append(
                        DuplicateGroup(
                            items=[item1, item2],
                            similarity=sim,
                            is_exact=False,
                        )
                    )

    return exact_duplicates, near_groups


def _analyze_tag_coverage(dataset: GoldenDataset) -> list[CoverageReport]:
    """Analyze tag distribution in the dataset."""
    tag_items: dict[str, list[str]] = {}

    for item in dataset.items:
        for tag in item.tags:
            if tag not in tag_items:
                tag_items[tag] = []
            tag_items[tag].append(item.id)

    total = len(dataset.items)
    if total == 0:
        return []

    return [
        CoverageReport(
            tag=tag,
            count=len(item_ids),
            percentage=len(item_ids) / total,
            item_ids=item_ids,
        )
        for tag, item_ids in tag_items.items()
    ]
