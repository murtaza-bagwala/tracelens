"""Tests for experiment configuration loading."""

import json
import tempfile

from tracelens.config import ExperimentConfig, load_config


def test_config_from_dict_minimal():
    config = ExperimentConfig.from_dict({"name": "test"})

    assert config.name == "test"
    assert config.repeats == 1
    assert len(config.graders) == 1  # Default keyword grader


def test_config_from_dict_full():
    data = {
        "name": "full_test",
        "description": "A test config",
        "dataset": "data.jsonl",
        "agent": "myagent",
        "variants": [
            {"name": "v1", "config": {"model": "gpt-4"}},
            {"name": "v2", "config": {"model": "gpt-3.5"}},
        ],
        "graders": [
            {"type": "keyword", "pass_threshold": 0.7},
            {"type": "llm_judge", "criteria": ["correct", "complete"]},
        ],
        "repeats": 3,
        "output": {"format": "html", "path": "results.html"},
        "baseline_path": "baseline.json",
        "fail_on_drop": 0.05,
    }

    config = ExperimentConfig.from_dict(data)

    assert config.name == "full_test"
    assert config.description == "A test config"
    assert config.dataset == "data.jsonl"
    assert len(config.variants) == 2
    assert config.variants[0].name == "v1"
    assert config.variants[0].config["model"] == "gpt-4"
    assert len(config.graders) == 2
    assert config.graders[0].type == "keyword"
    assert config.graders[0].pass_threshold == 0.7
    assert config.graders[1].criteria == ["correct", "complete"]
    assert config.repeats == 3
    assert config.output.format == "html"
    assert config.baseline_path == "baseline.json"
    assert config.fail_on_drop == 0.05


def test_config_from_json():
    json_str = '{"name": "json_test", "repeats": 5}'
    config = ExperimentConfig.from_json(json_str)

    assert config.name == "json_test"
    assert config.repeats == 5


def test_config_to_dict_roundtrip():
    original = ExperimentConfig.from_dict(
        {
            "name": "roundtrip",
            "variants": [{"name": "v1", "config": {"key": "value"}}],
            "graders": [{"type": "exact_match"}],
        }
    )

    as_dict = original.to_dict()
    restored = ExperimentConfig.from_dict(as_dict)

    assert restored.name == original.name
    assert len(restored.variants) == len(original.variants)
    assert restored.variants[0].name == original.variants[0].name


def test_config_to_json():
    config = ExperimentConfig.from_dict({"name": "json_out"})
    json_str = config.to_json()

    parsed = json.loads(json_str)
    assert parsed["name"] == "json_out"


def test_load_config_json_file():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump({"name": "file_test", "repeats": 2}, f)
        f.flush()

        config = load_config(f.name)

        assert config.name == "file_test"
        assert config.repeats == 2


def test_grader_config_defaults():
    config = ExperimentConfig.from_dict(
        {
            "name": "grader_test",
            "graders": [{"type": "keyword"}],
        }
    )

    grader = config.graders[0]
    assert grader.type == "keyword"
    assert grader.pass_threshold == 0.6
    assert grader.criteria == []


def test_variant_config_simple_string():
    """Variants can be simple strings (just names)."""
    config = ExperimentConfig.from_dict(
        {
            "name": "simple_variants",
            "variants": ["v1", "v2", "v3"],
        }
    )

    assert len(config.variants) == 3
    assert config.variants[0].name == "v1"
    assert config.variants[0].config == {}


def test_output_config_defaults():
    config = ExperimentConfig.from_dict({"name": "output_test"})

    assert config.output.format == "text"
    assert config.output.path is None
    assert config.output.include_per_item is True
