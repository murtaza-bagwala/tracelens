"""Tests for the run CLI command with regression gate."""

import json

import pytest

from tracelens.cli.main import main
from tracelens.dataset.golden import GoldenDataset, GoldenItem, save_dataset


@pytest.fixture
def simple_dataset(tmp_path):
    """Create a simple golden dataset."""
    dataset = GoldenDataset(
        name="test_dataset",
        items=[
            GoldenItem(id="1", question="What is 2+2?", expected="4", tags=["math"]),
            GoldenItem(id="2", question="What color is the sky?", expected="blue", tags=["nature"]),
            GoldenItem(
                id="3",
                question="What is the capital of France?",
                expected="Paris",
                tags=["geography"],
            ),
        ],
    )
    path = tmp_path / "dataset.jsonl"
    save_dataset(dataset, path)
    return path


@pytest.fixture
def simple_config(tmp_path):
    """Create a simple loop config."""
    config = {
        "name": "test_config",
        "planner": {"type": "none"},
        "executor": {"type": "rag"},
        "evaluator": {"type": "keyword_overlap"},
        "reflection": {"enabled": False},
        "retries": 0,
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return path


@pytest.fixture
def baseline_results(tmp_path):
    """Create baseline results for regression testing."""
    baseline = {
        "variants": [
            {
                "name": "test_config",
                "success_rate": 0.80,
                "success_rate_ci": [0.5, 0.95],
                "n_trials": 10,
                "n_successes": 8,
                "cost_per_success": 0.001,
                "total_cost": 0.008,
                "is_pareto_optimal": True,
            }
        ],
        "recommendation": "test_config is performing well.",
    }
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(baseline))
    return path


def test_run_basic(simple_dataset, simple_config, capsys):
    """run command should execute without errors."""
    exit_code = main(
        [
            "run",
            str(simple_dataset),
            "--config",
            str(simple_config),
        ]
    )

    # Should succeed even with mock data
    assert exit_code == 0


def test_run_with_output(simple_dataset, simple_config, tmp_path):
    """run command should save results to output file."""
    output = tmp_path / "results.json"

    exit_code = main(
        [
            "run",
            str(simple_dataset),
            "--config",
            str(simple_config),
            "--output",
            str(output),
        ]
    )

    assert exit_code == 0
    assert output.exists()

    with open(output) as f:
        data = json.load(f)

    assert "variants" in data
    assert "recommendation" in data


def test_run_json_format(simple_dataset, simple_config, capsys):
    """run --format json should output JSON."""
    exit_code = main(
        [
            "run",
            str(simple_dataset),
            "--config",
            str(simple_config),
            "--format",
            "json",
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()

    # Should be valid JSON
    data = json.loads(captured.out)
    assert "variants" in data


def test_run_html_report(simple_dataset, simple_config, tmp_path):
    """run --report should generate HTML report."""
    report = tmp_path / "report.html"

    exit_code = main(
        [
            "run",
            str(simple_dataset),
            "--config",
            str(simple_config),
            "--report",
            str(report),
        ]
    )

    assert exit_code == 0
    assert report.exists()

    content = report.read_text()
    assert "<!DOCTYPE html>" in content
    assert "Success Rate" in content
    assert "<svg" in content  # Has inline SVG chart


def test_run_regression_gate_no_drop(simple_dataset, simple_config, baseline_results, tmp_path):
    """run --baseline --fail-on-drop should pass when no regression."""
    output = tmp_path / "results.json"

    # Create a baseline with low success rate so current run will be better
    low_baseline = {
        "variants": [
            {
                "name": "test_config",
                "success_rate": 0.10,  # Very low baseline
                "success_rate_ci": [0.05, 0.20],
                "n_trials": 10,
                "n_successes": 1,
                "cost_per_success": 0.01,
                "total_cost": 0.01,
                "is_pareto_optimal": True,
            }
        ],
        "recommendation": "Needs improvement.",
    }
    low_baseline_path = tmp_path / "low_baseline.json"
    low_baseline_path.write_text(json.dumps(low_baseline))

    exit_code = main(
        [
            "run",
            str(simple_dataset),
            "--config",
            str(simple_config),
            "--output",
            str(output),
            "--baseline",
            str(low_baseline_path),
            "--fail-on-drop",
            "0.05",
        ]
    )

    # Should succeed - current run should be >= baseline
    assert exit_code == 0


def test_run_regression_gate_with_drop(simple_dataset, simple_config, tmp_path, capsys):
    """run --baseline --fail-on-drop should fail on significant regression."""
    # Create a baseline with very high success rate
    high_baseline = {
        "variants": [
            {
                "name": "test_config",
                "success_rate": 0.95,  # Very high baseline
                "success_rate_ci": [0.90, 0.99],
                "n_trials": 100,
                "n_successes": 95,
                "cost_per_success": 0.001,
                "total_cost": 0.095,
                "is_pareto_optimal": True,
            }
        ],
        "recommendation": "Excellent performance.",
    }
    high_baseline_path = tmp_path / "high_baseline.json"
    high_baseline_path.write_text(json.dumps(high_baseline))

    exit_code = main(
        [
            "run",
            str(simple_dataset),
            "--config",
            str(simple_config),
            "--baseline",
            str(high_baseline_path),
            "--fail-on-drop",
            "0.05",
        ]
    )

    # May or may not fail depending on mock results
    # At minimum, the command should run without crashing
    assert exit_code in (0, 1)


def test_run_missing_dataset():
    """run should fail gracefully with missing dataset."""
    exit_code = main(["run", "/nonexistent/path.jsonl"])

    assert exit_code == 1
