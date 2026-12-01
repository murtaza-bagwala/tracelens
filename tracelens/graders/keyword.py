"""Keyword grader - checks for presence of required keywords in response."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from tracelens.graders.base import GradeInput, GradeResult

# Default stopwords to exclude from keyword extraction
_STOPWORDS = frozenset(
    """
    a an the this that these those i you he she it we they what which who
    whom and but or if of in on at by for with about against between into
    through during before after above below to from up down off over under
    again further then once here there when where why how all any both
    each few more most other some such no nor not only own same so than
    too very can could may might must shall should will would do does did
    is are was were be been being have has had our your their its my
    within per us
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _extract_content_tokens(text: str) -> set[str]:
    """Extract meaningful content tokens from text, excluding stopwords."""
    tokens = _TOKEN_RE.findall(text.lower())
    return {t for t in tokens if t not in _STOPWORDS and len(t) > 2}


@dataclass
class KeywordGrader:
    """Grader that checks for presence of keywords from expected answer.

    By default, extracts keywords from the expected answer automatically.
    Optionally accepts explicit required_keywords list.

    Attributes:
        pass_threshold: Minimum fraction of keywords that must be present (0.0-1.0)
        required_keywords: Optional explicit list of required keywords
        case_sensitive: Whether keyword matching is case-sensitive
        extract_from_expected: Whether to extract keywords from expected answer
    """

    pass_threshold: float = 0.6
    required_keywords: Optional[list[str]] = None
    case_sensitive: bool = False
    extract_from_expected: bool = True

    @property
    def name(self) -> str:
        return "keyword"

    def _get_keywords(self, expected: str) -> set[str]:
        """Get the set of keywords to check for."""
        if self.required_keywords:
            keywords = set(self.required_keywords)
            if not self.case_sensitive:
                keywords = {k.lower() for k in keywords}
            return keywords

        if self.extract_from_expected:
            return _extract_content_tokens(expected)

        return set()

    def grade(self, input: GradeInput) -> GradeResult:
        """Grade response by checking for keyword coverage."""
        expected_keywords = self._get_keywords(input.expected)

        if not expected_keywords:
            return GradeResult(
                passed=True,
                score=1.0,
                reason="No keywords to check (empty expected answer)",
                details={"keywords_expected": 0, "keywords_found": 0},
            )

        # Extract keywords from actual response
        if self.case_sensitive:
            actual_text = input.actual
            actual_keywords = set(_TOKEN_RE.findall(actual_text))
        else:
            actual_keywords = _extract_content_tokens(input.actual)

        # Find matches
        matched = expected_keywords & actual_keywords
        missing = expected_keywords - actual_keywords

        coverage = len(matched) / len(expected_keywords)
        passed = coverage >= self.pass_threshold

        if passed:
            reason = f"Response contains {len(matched)}/{len(expected_keywords)} required keywords ({coverage:.0%})"
        else:
            reason = (
                f"Response missing {len(missing)}/{len(expected_keywords)} keywords "
                f"({coverage:.0%} coverage, {self.pass_threshold:.0%} required)"
            )

        return GradeResult(
            passed=passed,
            score=coverage,
            reason=reason,
            details={
                "keywords_expected": len(expected_keywords),
                "keywords_found": len(matched),
                "keywords_matched": sorted(matched),
                "keywords_missing": sorted(missing),
                "coverage": coverage,
                "threshold": self.pass_threshold,
            },
        )
