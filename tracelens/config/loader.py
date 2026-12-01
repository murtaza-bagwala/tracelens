"""Experiment configuration loading and validation.

Supports YAML (if PyYAML is installed) with JSON fallback.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

# Try to import YAML, fall back to JSON-only
try:
    import yaml

    HAS_YAML = True
except ImportError:
    HAS_YAML = False


@dataclass
class VariantConfig:
    """Configuration for a single agent variant."""

    name: str
    config: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VariantConfig":
        return cls(
            name=data.get("name", "unnamed"),
            config=data.get("config", {}),
        )


@dataclass
class GraderConfig:
    """Configuration for a grader."""

    type: str
    pass_threshold: float = 0.6
    criteria: list[str] = field(default_factory=list)
    custom_instructions: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GraderConfig":
        return cls(
            type=data.get("type", "keyword"),
            pass_threshold=data.get("pass_threshold", 0.6),
            criteria=data.get("criteria", []),
            custom_instructions=data.get("custom_instructions", ""),
            extra={
                k: v
                for k, v in data.items()
                if k not in ("type", "pass_threshold", "criteria", "custom_instructions")
            },
        )


@dataclass
class OutputConfig:
    """Configuration for output format and location."""

    format: str = "text"  # text, json, html
    path: Optional[str] = None
    include_per_item: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OutputConfig":
        return cls(
            format=data.get("format", "text"),
            path=data.get("path"),
            include_per_item=data.get("include_per_item", True),
        )


@dataclass
class ExperimentConfig:
    """Full experiment configuration."""

    name: str
    description: str = ""
    dataset: str = ""
    agent: str = ""
    variants: list[VariantConfig] = field(default_factory=list)
    graders: list[GraderConfig] = field(default_factory=list)
    repeats: int = 1
    output: OutputConfig = field(default_factory=OutputConfig)
    baseline_path: Optional[str] = None
    fail_on_drop: Optional[float] = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentConfig":
        """Create config from dictionary."""
        variants = [
            VariantConfig.from_dict(v) if isinstance(v, dict) else VariantConfig(name=str(v))
            for v in data.get("variants", [])
        ]

        graders = [
            GraderConfig.from_dict(g) if isinstance(g, dict) else GraderConfig(type=str(g))
            for g in data.get("graders", [{"type": "keyword"}])
        ]

        output_data = data.get("output", {})
        output = (
            OutputConfig.from_dict(output_data) if isinstance(output_data, dict) else OutputConfig()
        )

        known_keys = {
            "name",
            "description",
            "dataset",
            "agent",
            "variants",
            "graders",
            "repeats",
            "output",
            "baseline_path",
            "fail_on_drop",
        }
        extra = {k: v for k, v in data.items() if k not in known_keys}

        return cls(
            name=data.get("name", "unnamed_experiment"),
            description=data.get("description", ""),
            dataset=data.get("dataset", ""),
            agent=data.get("agent", ""),
            variants=variants,
            graders=graders,
            repeats=data.get("repeats", 1),
            output=output,
            baseline_path=data.get("baseline_path"),
            fail_on_drop=data.get("fail_on_drop"),
            extra=extra,
        )

    @classmethod
    def from_yaml(cls, content: str) -> "ExperimentConfig":
        """Parse config from YAML string."""
        if not HAS_YAML:
            raise ImportError(
                "PyYAML is not installed. Install it with: pip install pyyaml\n"
                "Or use a JSON config file instead."
            )
        data = yaml.safe_load(content)
        return cls.from_dict(data or {})

    @classmethod
    def from_json(cls, content: str) -> "ExperimentConfig":
        """Parse config from JSON string."""
        data = json.loads(content)
        return cls.from_dict(data)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ExperimentConfig":
        """Load config from file, auto-detecting format."""
        path = Path(path)
        content = path.read_text(encoding="utf-8")

        if path.suffix in (".yaml", ".yml"):
            return cls.from_yaml(content)
        elif path.suffix == ".json":
            return cls.from_json(content)
        else:
            # Try YAML first, then JSON
            if HAS_YAML:
                try:
                    return cls.from_yaml(content)
                except Exception:
                    pass
            return cls.from_json(content)

    def to_dict(self) -> dict[str, Any]:
        """Convert config to dictionary."""
        return {
            "name": self.name,
            "description": self.description,
            "dataset": self.dataset,
            "agent": self.agent,
            "variants": [{"name": v.name, "config": v.config} for v in self.variants],
            "graders": [
                {
                    "type": g.type,
                    "pass_threshold": g.pass_threshold,
                    "criteria": g.criteria,
                    "custom_instructions": g.custom_instructions,
                    **g.extra,
                }
                for g in self.graders
            ],
            "repeats": self.repeats,
            "output": {
                "format": self.output.format,
                "path": self.output.path,
                "include_per_item": self.output.include_per_item,
            },
            "baseline_path": self.baseline_path,
            "fail_on_drop": self.fail_on_drop,
            **self.extra,
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize config to JSON."""
        return json.dumps(self.to_dict(), indent=indent)

    def to_yaml(self) -> str:
        """Serialize config to YAML."""
        if not HAS_YAML:
            raise ImportError("PyYAML is not installed")
        return yaml.dump(self.to_dict(), default_flow_style=False, sort_keys=False)


def load_config(path: Union[str, Path]) -> ExperimentConfig:
    """Load experiment configuration from file.

    Supports YAML (.yaml, .yml) and JSON (.json) formats.
    If PyYAML is not installed, only JSON is supported.

    Args:
        path: Path to the config file

    Returns:
        Parsed ExperimentConfig

    Raises:
        FileNotFoundError: If the file doesn't exist
        ImportError: If YAML file but PyYAML not installed
        ValueError: If the config is invalid
    """
    return ExperimentConfig.load(path)
