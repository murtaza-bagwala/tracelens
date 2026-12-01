"""Base classes for the grading system."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol


@dataclass(frozen=True)
class GradeResult:
    """Result of grading a single response.

    Attributes:
        passed: Whether the response meets the grading criteria
        score: Numeric score from 0.0 to 1.0
        reason: Human-readable explanation of the grade
        details: Additional metadata (e.g., which keywords matched/missed)
        judge_model: If graded by LLM, which model was used
        judge_prompt: If graded by LLM, what prompt was used
    """

    passed: bool
    score: float
    reason: str
    details: dict[str, Any] = field(default_factory=dict)
    judge_model: Optional[str] = None
    judge_prompt: Optional[str] = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"Score must be between 0.0 and 1.0, got {self.score}")


@dataclass(frozen=True)
class GradeInput:
    """Input to a grader.

    Attributes:
        question: The original question/task
        expected: The expected/reference answer from the golden dataset
        actual: The actual response from the agent
        sources: Optional sources cited by the agent (for grounding checks)
        tags: Optional tags from the dataset item (for rule-based grading)
        metadata: Optional additional metadata
    """

    question: str
    expected: str
    actual: str
    sources: Optional[list[str]] = None
    tags: Optional[list[str]] = None
    metadata: Optional[dict[str, Any]] = None


class Grader(Protocol):
    """Protocol for all graders."""

    @property
    def name(self) -> str:
        """Human-readable name for this grader."""
        ...

    def grade(self, input: GradeInput) -> GradeResult:
        """Grade a single response against expected answer."""
        ...
