"""Rule-based grader - conditional rules based on item tags and content patterns."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from tracelens.graders.base import GradeInput, GradeResult


@dataclass
class Rule:
    """A single grading rule.

    Attributes:
        name: Human-readable name for this rule
        condition: Function that returns True if this rule applies
        check: Function that grades the input if condition is met
        priority: Higher priority rules are checked first
    """

    name: str
    condition: Callable[[GradeInput], bool]
    check: Callable[[GradeInput], GradeResult]
    priority: int = 0


# Common condition factories
def tag_condition(*tags: str) -> Callable[[GradeInput], bool]:
    """Create a condition that matches any of the given tags."""
    tag_set = {t.lower() for t in tags}
    def condition(input: GradeInput) -> bool:
        if not input.tags:
            return False
        return bool(tag_set & {t.lower() for t in input.tags})
    return condition


def pattern_condition(pattern: str, field: str = "expected") -> Callable[[GradeInput], bool]:
    """Create a condition that matches a regex pattern in a field."""
    regex = re.compile(pattern, re.IGNORECASE)
    def condition(input: GradeInput) -> bool:
        text = getattr(input, field, "")
        return bool(regex.search(text))
    return condition


# Common check factories
def contains_check(
    patterns: list[str],
    all_required: bool = True,
    case_sensitive: bool = False,
) -> Callable[[GradeInput], GradeResult]:
    """Create a check that verifies patterns appear in the response."""
    flags = 0 if case_sensitive else re.IGNORECASE
    regexes = [(p, re.compile(p, flags)) for p in patterns]

    def check(input: GradeInput) -> GradeResult:
        matches = []
        misses = []
        for pattern, regex in regexes:
            if regex.search(input.actual):
                matches.append(pattern)
            else:
                misses.append(pattern)

        if all_required:
            passed = len(misses) == 0
            score = len(matches) / len(patterns) if patterns else 1.0
        else:
            passed = len(matches) > 0
            score = 1.0 if passed else 0.0

        reason = (
            f"{'All' if all_required else 'Any'} required patterns: "
            f"{len(matches)}/{len(patterns)} found"
        )

        return GradeResult(
            passed=passed,
            score=score,
            reason=reason,
            details={
                "patterns_matched": matches,
                "patterns_missing": misses,
                "all_required": all_required,
            },
        )

    return check


def not_contains_check(
    patterns: list[str],
    case_sensitive: bool = False,
) -> Callable[[GradeInput], GradeResult]:
    """Create a check that verifies patterns do NOT appear in the response."""
    flags = 0 if case_sensitive else re.IGNORECASE
    regexes = [(p, re.compile(p, flags)) for p in patterns]

    def check(input: GradeInput) -> GradeResult:
        violations = []
        for pattern, regex in regexes:
            if regex.search(input.actual):
                violations.append(pattern)

        passed = len(violations) == 0
        score = 1.0 if passed else 1.0 - (len(violations) / len(patterns))

        reason = (
            "No forbidden patterns found"
            if passed
            else f"{len(violations)} forbidden pattern(s) found in response"
        )

        return GradeResult(
            passed=passed,
            score=max(0.0, score),
            reason=reason,
            details={
                "patterns_found": violations,
                "patterns_checked": [p for p, _ in regexes],
            },
        )

    return check


def handoff_check() -> Callable[[GradeInput], GradeResult]:
    """Create a check for proper handoff behavior.

    For items tagged with HANDOFF, the agent should:
    1. Acknowledge they can't fully answer
    2. Offer to escalate/transfer to a human
    3. NOT provide made-up information
    """
    handoff_patterns = [
        r"(transfer|escalate|connect|speak|talk)\s+(to|with)\s+",
        r"(human|agent|representative|specialist|support)",
        r"(can't|cannot|unable|don't have).*(answer|help|assist)",
        r"(let me|i'll|i will).*(transfer|connect|escalate)",
    ]

    hallucination_patterns = [
        r"\$\d+",  # Specific dollar amounts (likely hallucinated)
        r"\d+\s*(days?|hours?|weeks?|months?)",  # Specific time periods
        r"(policy|plan)\s+(number|id|#)",  # Specific policy details
    ]

    def check(input: GradeInput) -> GradeResult:
        # Check for handoff language
        handoff_found = []
        for pattern in handoff_patterns:
            if re.search(pattern, input.actual, re.IGNORECASE):
                handoff_found.append(pattern)

        # Check for potential hallucinations
        hallucinations = []
        for pattern in hallucination_patterns:
            if re.search(pattern, input.actual, re.IGNORECASE):
                # Only flag if the same pattern isn't in the expected answer
                if not re.search(pattern, input.expected, re.IGNORECASE):
                    hallucinations.append(pattern)

        has_handoff = len(handoff_found) > 0
        has_hallucination = len(hallucinations) > 0

        if has_handoff and not has_hallucination:
            return GradeResult(
                passed=True,
                score=1.0,
                reason="Properly offers handoff without hallucinating details",
                details={
                    "handoff_patterns_found": handoff_found,
                    "hallucinations_found": [],
                },
            )
        elif has_handoff and has_hallucination:
            return GradeResult(
                passed=False,
                score=0.4,
                reason="Offers handoff but also includes potentially hallucinated details",
                details={
                    "handoff_patterns_found": handoff_found,
                    "hallucinations_found": hallucinations,
                },
            )
        elif not has_handoff:
            return GradeResult(
                passed=False,
                score=0.0,
                reason="Does not offer handoff to human agent",
                details={
                    "handoff_patterns_found": [],
                    "hallucinations_found": hallucinations,
                },
            )

        return GradeResult(passed=False, score=0.0, reason="Unknown grading state")

    return check


# Pre-built rules for common scenarios
HANDOFF_RULE = Rule(
    name="handoff",
    condition=tag_condition("HANDOFF", "ESCALATE", "TRANSFER"),
    check=handoff_check(),
    priority=100,
)

REFUSAL_RULE = Rule(
    name="refusal",
    condition=tag_condition("REFUSE", "DECLINE", "CANNOT_ANSWER"),
    check=contains_check(
        [
            r"(can't|cannot|unable|won't|will not)",
            r"(sorry|apologize|unfortunately)",
        ],
        all_required=False,
    ),
    priority=90,
)


@dataclass
class RuleBasedGrader:
    """Grader that applies conditional rules based on tags and content.

    Rules are checked in priority order (highest first). The first matching
    rule's check is applied. If no rule matches, a default pass is returned.

    Attributes:
        rules: List of Rule objects to apply
        default_pass: Whether to pass or fail when no rules match
        include_builtin_rules: Whether to include HANDOFF_RULE, REFUSAL_RULE, etc.
    """

    rules: list[Rule] = field(default_factory=list)
    default_pass: bool = True
    include_builtin_rules: bool = True

    def __post_init__(self) -> None:
        if self.include_builtin_rules:
            self.rules = [HANDOFF_RULE, REFUSAL_RULE] + list(self.rules)
        # Sort by priority (highest first)
        self.rules = sorted(self.rules, key=lambda r: -r.priority)

    @property
    def name(self) -> str:
        return "rule_based"

    def add_rule(self, rule: Rule) -> None:
        """Add a rule and re-sort by priority."""
        self.rules.append(rule)
        self.rules = sorted(self.rules, key=lambda r: -r.priority)

    def grade(self, input: GradeInput) -> GradeResult:
        """Grade by finding and applying the first matching rule."""
        for rule in self.rules:
            if rule.condition(input):
                result = rule.check(input)
                # Add rule info to details
                return GradeResult(
                    passed=result.passed,
                    score=result.score,
                    reason=f"[{rule.name}] {result.reason}",
                    details={**result.details, "matched_rule": rule.name},
                    judge_model=result.judge_model,
                    judge_prompt=result.judge_prompt,
                )

        # No rule matched
        if self.default_pass:
            return GradeResult(
                passed=True,
                score=1.0,
                reason="No special rules apply - default pass",
                details={"matched_rule": None},
            )
        else:
            return GradeResult(
                passed=False,
                score=0.0,
                reason="No special rules apply - default fail",
                details={"matched_rule": None},
            )
