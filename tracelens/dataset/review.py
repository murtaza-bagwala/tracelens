"""Interactive review workflow for promoting drafts to golden status.

Provides a simple terminal-based accept/edit/reject loop for reviewing
generated Q&A pairs before adding them to the golden dataset.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import TextIO

from tracelens.dataset.golden import GoldenDataset, GoldenItem


@dataclass
class ReviewResult:
    """Result of reviewing a dataset."""

    accepted: int
    edited: int
    rejected: int
    skipped: int

    @property
    def total_reviewed(self) -> int:
        return self.accepted + self.edited + self.rejected

    def summary(self) -> str:
        return (
            f"Review complete: {self.accepted} accepted, {self.edited} edited, "
            f"{self.rejected} rejected, {self.skipped} skipped"
        )


def _get_input(prompt: str, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> str:
    """Get input from user with prompt."""
    stdout.write(prompt)
    stdout.flush()
    return stdin.readline().strip()


def _display_item(item: GoldenItem, index: int, total: int, stdout: TextIO = sys.stdout) -> None:
    """Display an item for review."""
    stdout.write("\n" + "=" * 60 + "\n")
    stdout.write(f"Item {index + 1}/{total} [{item.id}]\n")
    stdout.write("=" * 60 + "\n")
    stdout.write(f"\nQuestion: {item.question}\n")
    stdout.write(f"\nExpected Answer: {item.expected}\n")
    stdout.write(f"\nTags: {', '.join(item.tags)}\n")
    stdout.write(f"Sources: {', '.join(item.sources)}\n")
    stdout.write(f"Status: {item.status}\n")
    stdout.write("\n" + "-" * 60 + "\n")
    stdout.flush()


def review_item(
    item: GoldenItem,
    index: int,
    total: int,
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
) -> tuple[GoldenItem | None, str]:
    """Review a single item interactively.

    Returns:
        Tuple of (updated_item or None if rejected, action taken)
    """
    _display_item(item, index, total, stdout)

    stdout.write("Actions: [a]ccept, [e]dit, [r]eject, [s]kip, [q]uit\n")
    action = _get_input("Choice: ", stdin, stdout).lower()

    if action == "a":
        # Accept as-is, promote to golden
        return GoldenItem(
            id=item.id,
            question=item.question,
            expected=item.expected,
            tags=item.tags,
            status="golden",
            sources=item.sources,
            metadata=item.metadata,
            created_at=item.created_at,
        ), "accepted"

    elif action == "e":
        # Edit the item
        stdout.write("\nEditing item (press Enter to keep current value):\n")

        new_question = _get_input(f"Question [{item.question[:50]}...]: ", stdin, stdout)
        if not new_question:
            new_question = item.question

        new_expected = _get_input(f"Expected [{item.expected[:50]}...]: ", stdin, stdout)
        if not new_expected:
            new_expected = item.expected

        new_tags = _get_input(f"Tags [{', '.join(item.tags)}]: ", stdin, stdout)
        if new_tags:
            tags = [t.strip() for t in new_tags.split(",")]
        else:
            tags = item.tags

        return GoldenItem(
            id=item.id,
            question=new_question,
            expected=new_expected,
            tags=tags,
            status="golden",
            sources=item.sources,
            metadata={**item.metadata, "edited": True},
            created_at=item.created_at,
        ), "edited"

    elif action == "r":
        # Reject the item
        return GoldenItem(
            id=item.id,
            question=item.question,
            expected=item.expected,
            tags=item.tags,
            status="rejected",
            sources=item.sources,
            metadata=item.metadata,
            created_at=item.created_at,
        ), "rejected"

    elif action == "s":
        # Skip, keep as draft
        return item, "skipped"

    elif action == "q":
        return None, "quit"

    else:
        stdout.write("Invalid action. Skipping.\n")
        return item, "skipped"


def review_dataset(
    dataset: GoldenDataset,
    filter_status: str = "draft",
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
) -> tuple[GoldenDataset, ReviewResult]:
    """Interactively review items in a dataset.

    Args:
        dataset: Dataset to review
        filter_status: Only review items with this status
        stdin: Input stream
        stdout: Output stream

    Returns:
        Tuple of (updated dataset, review results)
    """
    items_to_review = [i for i in dataset.items if i.status == filter_status]
    other_items = [i for i in dataset.items if i.status != filter_status]

    if not items_to_review:
        stdout.write(f"No items with status '{filter_status}' to review.\n")
        return dataset, ReviewResult(0, 0, 0, 0)

    stdout.write(f"\nReviewing {len(items_to_review)} items with status '{filter_status}'.\n")
    stdout.write("Press 'q' at any time to quit and save progress.\n")

    reviewed_items = []
    accepted = edited = rejected = skipped = 0

    for i, item in enumerate(items_to_review):
        updated_item, action = review_item(item, i, len(items_to_review), stdin, stdout)

        if action == "quit":
            # Keep remaining items as-is
            reviewed_items.append(item)
            reviewed_items.extend(items_to_review[i + 1 :])
            skipped += len(items_to_review) - i
            break

        if updated_item:
            reviewed_items.append(updated_item)

        if action == "accepted":
            accepted += 1
        elif action == "edited":
            edited += 1
        elif action == "rejected":
            rejected += 1
        elif action == "skipped":
            skipped += 1

    # Combine with non-reviewed items
    all_items = other_items + reviewed_items

    new_dataset = GoldenDataset(
        name=dataset.name,
        version=dataset.version,
        description=dataset.description,
        items=all_items,
        metadata=dataset.metadata,
        created_at=dataset.created_at,
    )

    result = ReviewResult(accepted, edited, rejected, skipped)
    stdout.write(f"\n{result.summary()}\n")

    return new_dataset, result


def batch_accept(dataset: GoldenDataset, item_ids: list[str] | None = None) -> GoldenDataset:
    """Accept multiple items at once (non-interactive).

    Args:
        dataset: Dataset to modify
        item_ids: Specific item IDs to accept, or None for all drafts

    Returns:
        Updated dataset
    """
    new_items = []
    for item in dataset.items:
        if item.status == "draft":
            if item_ids is None or item.id in item_ids:
                new_items.append(
                    GoldenItem(
                        id=item.id,
                        question=item.question,
                        expected=item.expected,
                        tags=item.tags,
                        status="golden",
                        sources=item.sources,
                        metadata=item.metadata,
                        created_at=item.created_at,
                    )
                )
            else:
                new_items.append(item)
        else:
            new_items.append(item)

    return GoldenDataset(
        name=dataset.name,
        version=dataset.version,
        description=dataset.description,
        items=new_items,
        metadata=dataset.metadata,
        created_at=dataset.created_at,
    )


def batch_reject(dataset: GoldenDataset, item_ids: list[str]) -> GoldenDataset:
    """Reject multiple items at once (non-interactive).

    Args:
        dataset: Dataset to modify
        item_ids: Item IDs to reject

    Returns:
        Updated dataset
    """
    new_items = []
    for item in dataset.items:
        if item.id in item_ids:
            new_items.append(
                GoldenItem(
                    id=item.id,
                    question=item.question,
                    expected=item.expected,
                    tags=item.tags,
                    status="rejected",
                    sources=item.sources,
                    metadata=item.metadata,
                    created_at=item.created_at,
                )
            )
        else:
            new_items.append(item)

    return GoldenDataset(
        name=dataset.name,
        version=dataset.version,
        description=dataset.description,
        items=new_items,
        metadata=dataset.metadata,
        created_at=dataset.created_at,
    )
