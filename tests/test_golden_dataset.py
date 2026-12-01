"""Tests for golden dataset functionality."""

import json
import tempfile
from pathlib import Path

from tracelens.dataset import (
    GoldenDataset,
    GoldenItem,
    check_dataset_health,
    load_dataset,
    save_dataset,
)


def test_golden_item_creation():
    item = GoldenItem(
        id="test1",
        question="What is the deductible?",
        expected="The deductible is $250.",
        tags=["insurance", "basic"],
    )

    assert item.id == "test1"
    assert item.question == "What is the deductible?"
    assert item.status == "golden"
    assert item.is_golden()
    assert not item.is_draft()


def test_golden_item_from_dict():
    data = {
        "id": "item1",
        "question": "Question?",
        "expected": "Answer.",
        "tags": ["tag1"],
        "status": "draft",
    }

    item = GoldenItem.from_dict(data)

    assert item.id == "item1"
    assert item.status == "draft"
    assert item.is_draft()


def test_golden_item_to_json():
    item = GoldenItem(id="json1", question="Q?", expected="A.")
    json_str = item.to_json()

    parsed = json.loads(json_str)
    assert parsed["id"] == "json1"
    assert parsed["question"] == "Q?"


def test_golden_dataset_basic():
    dataset = GoldenDataset(name="test_dataset")
    item1 = GoldenItem(id="1", question="Q1?", expected="A1")
    item2 = GoldenItem(id="2", question="Q2?", expected="A2", status="draft")

    dataset.add_item(item1)
    dataset.add_item(item2)

    assert len(dataset) == 2
    assert len(dataset.golden_items) == 1
    assert len(dataset.draft_items) == 1


def test_golden_dataset_get_item():
    dataset = GoldenDataset(name="test")
    item = GoldenItem(id="findme", question="Q?", expected="A")
    dataset.add_item(item)

    found = dataset.get_item("findme")
    assert found is not None
    assert found.id == "findme"

    not_found = dataset.get_item("nonexistent")
    assert not_found is None


def test_golden_dataset_update_item():
    dataset = GoldenDataset(name="test")
    item = GoldenItem(id="update", question="Old Q?", expected="Old A")
    dataset.add_item(item)

    success = dataset.update_item("update", question="New Q?")
    assert success
    assert dataset.get_item("update").question == "New Q?"


def test_golden_dataset_promote_to_golden():
    dataset = GoldenDataset(name="test")
    item = GoldenItem(id="promote", question="Q?", expected="A", status="draft")
    dataset.add_item(item)

    assert item.is_draft()

    dataset.promote_to_golden("promote")

    updated = dataset.get_item("promote")
    assert updated.is_golden()


def test_golden_dataset_tags():
    dataset = GoldenDataset(name="test")
    dataset.add_item(GoldenItem(id="1", question="Q1?", expected="A1", tags=["a", "b"]))
    dataset.add_item(GoldenItem(id="2", question="Q2?", expected="A2", tags=["b", "c"]))

    tags = dataset.get_tags()
    assert tags == {"a", "b", "c"}

    b_items = dataset.filter_by_tag("b")
    assert len(b_items) == 2


def test_save_and_load_dataset():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test.jsonl"

        # Create and save
        dataset = GoldenDataset(name="roundtrip", description="Test dataset")
        dataset.add_item(GoldenItem(id="1", question="Q1?", expected="A1", tags=["t1"]))
        dataset.add_item(GoldenItem(id="2", question="Q2?", expected="A2", status="draft"))

        save_dataset(dataset, path)

        # Verify file exists and is JSONL
        assert path.exists()
        lines = path.read_text().strip().split("\n")
        assert len(lines) == 3  # manifest + 2 items

        # Load and verify
        loaded = load_dataset(path)

        assert loaded.name == "roundtrip"
        assert loaded.description == "Test dataset"
        assert len(loaded) == 2
        assert loaded.get_item("1").tags == ["t1"]
        assert loaded.get_item("2").status == "draft"


def test_dataset_health_basic():
    dataset = GoldenDataset(name="health_test")
    dataset.add_item(GoldenItem(id="1", question="Q1?", expected="A1", tags=["t1"]))
    dataset.add_item(GoldenItem(id="2", question="Q2?", expected="A2", tags=["t2"]))

    report = check_dataset_health(dataset)

    assert report.total_items == 2
    assert report.golden_items == 2
    assert report.issues_found == 0
    assert report.health_score == 1.0


def test_dataset_health_exact_duplicates():
    dataset = GoldenDataset(name="dupe_test")
    dataset.add_item(GoldenItem(id="1", question="What is the deductible?", expected="A1"))
    dataset.add_item(GoldenItem(id="2", question="What is the deductible?", expected="A2"))

    report = check_dataset_health(dataset)

    assert len(report.exact_duplicates) == 1
    assert report.issues_found > 0


def test_dataset_health_near_duplicates():
    dataset = GoldenDataset(name="near_dupe_test")
    dataset.add_item(
        GoldenItem(id="1", question="What is the policy deductible amount?", expected="A1")
    )
    dataset.add_item(
        GoldenItem(id="2", question="What is the policy deductible amount please?", expected="A2")
    )

    report = check_dataset_health(dataset, similarity_threshold=0.80)

    assert len(report.near_duplicates) >= 1 or len(report.exact_duplicates) >= 1


def test_dataset_health_missing_fields():
    dataset = GoldenDataset(name="missing_test")
    dataset.add_item(GoldenItem(id="1", question="Q1?", expected=""))
    dataset.add_item(GoldenItem(id="2", question="", expected="A2"))

    report = check_dataset_health(dataset)

    assert len(report.empty_expected) == 1
    assert len(report.missing_question) == 1


def test_dataset_health_untagged():
    dataset = GoldenDataset(name="untag_test")
    dataset.add_item(GoldenItem(id="1", question="Q1?", expected="A1", tags=[]))
    dataset.add_item(GoldenItem(id="2", question="Q2?", expected="A2", tags=["t1"]))

    report = check_dataset_health(dataset)

    assert len(report.untagged_items) == 1
    assert "1" in report.untagged_items


def test_dataset_health_saturated_items():
    dataset = GoldenDataset(name="saturated_test")
    dataset.add_item(GoldenItem(id="easy", question="Q1?", expected="A1"))
    dataset.add_item(GoldenItem(id="hard", question="Q2?", expected="A2"))

    past_results = {
        "easy": {"variant_a": True, "variant_b": True},  # All pass = saturated
        "hard": {"variant_a": True, "variant_b": False},  # Not saturated
    }

    report = check_dataset_health(dataset, past_run_results=past_results)

    assert "easy" in report.saturated_items
    assert "hard" not in report.saturated_items


def test_dataset_health_report_text():
    dataset = GoldenDataset(name="text_report_test")
    dataset.add_item(GoldenItem(id="1", question="Q1?", expected="A1", tags=["t1"]))

    report = check_dataset_health(dataset)
    text = report.render_text()

    assert "text_report_test" in text
    assert "Health Score" in text


def test_dataset_manifest():
    dataset = GoldenDataset(name="manifest_test", description="Test")
    dataset.add_item(GoldenItem(id="1", question="Q?", expected="A", tags=["t1"]))

    manifest = dataset.to_manifest()

    assert manifest["name"] == "manifest_test"
    assert manifest["stats"]["total_items"] == 1
    assert manifest["stats"]["golden_items"] == 1
    assert "t1" in manifest["stats"]["tags"]
