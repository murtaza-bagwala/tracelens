"""Tests for judge CLI commands."""

import json

import pytest

from tracelens.cli.main import main


@pytest.fixture
def sample_labels_csv(tmp_path):
    """Create a sample labels CSV file."""
    csv = tmp_path / "labels.csv"
    csv.write_text("""item_id,human_label,judge_label
1,pass,pass
2,pass,pass
3,fail,fail
4,pass,fail
5,fail,pass
6,pass,pass
7,fail,fail
8,pass,pass
9,fail,fail
10,pass,pass
""")
    return csv


@pytest.fixture
def perfect_agreement_csv(tmp_path):
    """Create CSV with perfect agreement."""
    csv = tmp_path / "perfect.csv"
    csv.write_text("""item_id,human_label,judge_label
1,pass,pass
2,fail,fail
3,pass,pass
4,fail,fail
""")
    return csv


def test_judge_calibrate_text_output(sample_labels_csv, capsys):
    """judge calibrate should output calibration report."""
    exit_code = main(["judge", "calibrate", str(sample_labels_csv)])

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Cohen's kappa" in captured.out
    assert "Agreement rate" in captured.out


def test_judge_calibrate_json_output(sample_labels_csv, capsys):
    """judge calibrate --format json should output JSON."""
    exit_code = main(["judge", "calibrate", str(sample_labels_csv), "--format", "json"])

    assert exit_code == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert "cohens_kappa" in data
    assert "agreement_rate" in data
    assert "n_samples" in data
    assert data["n_samples"] == 10


def test_judge_calibrate_perfect_agreement(perfect_agreement_csv, capsys):
    """judge calibrate should report kappa of 1.0 for perfect agreement."""
    exit_code = main([
        "judge", "calibrate",
        str(perfect_agreement_csv),
        "--format", "json"
    ])

    assert exit_code == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["cohens_kappa"] == 1.0
    assert data["agreement_rate"] == 1.0


def test_judge_calibrate_missing_file(tmp_path, capsys):
    """judge calibrate should fail gracefully for missing file."""
    exit_code = main(["judge", "calibrate", str(tmp_path / "nonexistent.csv")])

    assert exit_code == 1
    captured = capsys.readouterr()
    assert "Error" in captured.err
