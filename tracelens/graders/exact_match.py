"""Exact match grader - checks if response exactly matches expected answer."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from tracelens.graders.base import GradeInput, GradeResult


@dataclass
class ExactMatchGrader:
    """Grader that checks for exact string match.

    Attributes:
        case_sensitive: Whether to compare case-sensitively (default: False)
        strip_whitespace: Whether to strip leading/trailing whitespace (default: True)
        normalize_whitespace: Whether to collapse multiple whitespace to single space
    """

    case_sensitive: bool = False
    strip_whitespace: bool = True
    normalize_whitespace: bool = True

    @property
    def name(self) -> str:
        return "exact_match"

    def _normalize(self, text: str) -> str:
        """Apply configured normalization to text."""
        if self.strip_whitespace:
            text = text.strip()
        if self.normalize_whitespace:
            text = re.sub(r"\s+", " ", text)
        if not self.case_sensitive:
            text = text.lower()
        return text

    def grade(self, input: GradeInput) -> GradeResult:
        """Grade response by checking for exact match with expected."""
        actual_normalized = self._normalize(input.actual)
        expected_normalized = self._normalize(input.expected)

        passed = actual_normalized == expected_normalized

        if passed:
            return GradeResult(
                passed=True,
                score=1.0,
                reason="Response exactly matches expected answer",
                details={"match_type": "exact"},
            )
        else:
            # Calculate simple character similarity for partial credit
            shorter = min(len(actual_normalized), len(expected_normalized))
            longer = max(len(actual_normalized), len(expected_normalized))
            if longer == 0:
                similarity = 1.0 if shorter == 0 else 0.0
            else:
                # Simple prefix match for partial score
                prefix_match = 0
                for a, b in zip(actual_normalized, expected_normalized):
                    if a == b:
                        prefix_match += 1
                    else:
                        break
                similarity = prefix_match / longer

            return GradeResult(
                passed=False,
                score=similarity * 0.5,  # Cap partial credit at 0.5
                reason=f"Response does not exactly match expected answer",
                details={
                    "match_type": "partial",
                    "actual_length": len(input.actual),
                    "expected_length": len(input.expected),
                    "similarity": similarity,
                },
            )
