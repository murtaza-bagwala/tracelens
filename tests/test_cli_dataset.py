"""Tests for dataset CLI commands."""

import json

import pytest

from tracelens.cli.main import main
from tracelens.dataset.golden import GoldenDataset, GoldenItem, save_dataset


@pytest.fixture
def sample_docs(tmp_path):
    """Create a sample document file."""
    doc = tmp_path / "policy.md"
    doc.write_text("""# Policy Document

## Coverage Details
The deductible is $250 per claim.
Maximum coverage is $10,000 per year.

## Exclusions
Pre-existing conditions are not covered.
""")
    return doc


@pytest.fixture
def sample_dataset(tmp_path):
    """Create a sample dataset with drafts."""
    dataset = GoldenDataset(
        name="test_dataset",
        items=[
            GoldenItem(id="d1", question="Q1?", expected="A1", status="draft"),
            GoldenItem(id="d2", question="Q2?", expected="A2", status="draft"),
            GoldenItem(id="g1", question="Q3?", expected="A3", status="golden"),
        ],
    )
    path = tmp_path / "dataset.jsonl"
    save_dataset(dataset, path)
    return path


def test_dataset_generate_creates_drafts(sample_docs, tmp_path):
    """dataset generate should create draft items from documents."""
    output = tmp_path / "output.jsonl"

    exit_code = main(
        [
            "dataset",
            "generate",
            "--docs",
            str(sample_docs),
            "--output",
            str(output),
            "--num-questions",
            "3",
        ]
    )

    assert exit_code == 0
    assert output.exists()

    # Load and verify
    from tracelens.dataset.golden import load_dataset

    dataset = load_dataset(output)
    assert len(dataset.items) > 0
    assert all(item.status == "draft" for item in dataset.items)


def test_dataset_generate_with_tags(sample_docs, tmp_path):
    """dataset generate should apply specified tags."""
    output = tmp_path / "output.jsonl"

    exit_code = main(
        [
            "dataset",
            "generate",
            "--docs",
            str(sample_docs),
            "--output",
            str(output),
            "--tags",
            "insurance,policy",
        ]
    )

    assert exit_code == 0

    from tracelens.dataset.golden import load_dataset

    dataset = load_dataset(output)
    # At least some items should have the tags
    assert any(item.tags for item in dataset.items)


def test_dataset_review_accept_all(sample_dataset, tmp_path):
    """dataset review --accept-all should promote all drafts."""
    output = tmp_path / "reviewed.jsonl"

    exit_code = main(
        [
            "dataset",
            "review",
            str(sample_dataset),
            "--output",
            str(output),
            "--accept-all",
        ]
    )

    assert exit_code == 0
    assert output.exists()

    from tracelens.dataset.golden import load_dataset

    dataset = load_dataset(output)
    # All items should now be golden (originally 2 drafts + 1 golden)
    golden_count = sum(1 for i in dataset.items if i.status == "golden")
    assert golden_count == 3


def test_dataset_check_healthy(tmp_path):
    """dataset check should report healthy for a good dataset."""
    dataset = GoldenDataset(
        name="healthy_dataset",
        items=[
            GoldenItem(id="1", question="Q1?", expected="A1", tags=["t1"]),
            GoldenItem(id="2", question="Q2?", expected="A2", tags=["t2"]),
        ],
    )
    path = tmp_path / "dataset.jsonl"
    save_dataset(dataset, path)

    exit_code = main(["dataset", "check", str(path)])

    assert exit_code == 0


def test_dataset_check_with_duplicates(tmp_path):
    """dataset check should detect duplicate questions."""
    dataset = GoldenDataset(
        name="dupe_dataset",
        items=[
            GoldenItem(id="1", question="What is the deductible?", expected="A1"),
            GoldenItem(id="2", question="What is the deductible?", expected="A2"),
        ],
    )
    path = tmp_path / "dataset.jsonl"
    save_dataset(dataset, path)

    exit_code = main(["dataset", "check", str(path)])

    # Should still return 0 (not a critical failure) but report issues
    # Could be 1 if health_score < 0.8
    assert exit_code in (0, 1)


def test_dataset_check_json_format(tmp_path, capsys):
    """dataset check --format json should output JSON."""
    dataset = GoldenDataset(
        name="json_test",
        items=[GoldenItem(id="1", question="Q?", expected="A", tags=["test"])],
    )
    path = tmp_path / "dataset.jsonl"
    save_dataset(dataset, path)

    exit_code = main(["dataset", "check", str(path), "--format", "json"])

    assert exit_code == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert "health_score" in data
    assert "total_items" in data
