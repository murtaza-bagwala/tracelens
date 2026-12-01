"""Detect repeated/retried steps, per-step errors, and overall task failure."""

from __future__ import annotations

from collections import Counter

from tracelens.models.review import Issue
from tracelens.models.trace import ExecutionTrace

RUNAWAY_THRESHOLD = 5


def detect_repeated_steps(
    trace: ExecutionTrace,
    configured_retries: int | None = None,
) -> list[Issue]:
    """Flag step names that appear more often than expected.

    Distinguishes between:
    1. Configured retries: When steps have sequential 'attempt' markers in their
       extra metadata, this indicates intentional retry behavior. These are only
       flagged if the count exceeds configured_retries+1 (runaway loop).
    2. No attempt markers: Steps without attempt metadata running multiple times
       are flagged as potential issues (legacy behavior or unstructured retries).
    3. Runaway loops: Any step running more than RUNAWAY_THRESHOLD times is always
       flagged, regardless of configuration.
    """
    counts = Counter(step.name for step in trace.steps)
    issues = []

    for name, count in counts.items():
        if count <= 1:
            continue

        # Check if this step has attempt markers (indicates configured retry behavior)
        step_instances = [s for s in trace.steps if s.name == name]
        attempt_numbers = [
            s.extra.get("attempt")
            for s in step_instances
            if s.extra and s.extra.get("attempt") is not None
        ]
        has_attempt_markers = len(attempt_numbers) == len(step_instances)

        if has_attempt_markers:
            max_attempt = max(attempt_numbers)
            # Configured retries: only flag if it exceeds threshold or is runaway
            expected_max = (configured_retries or 2) + 1
            if count > RUNAWAY_THRESHOLD:
                issues.append(
                    Issue(
                        category="repeated_step",
                        message=(
                            f"'{name}' step executed {count} times across {max_attempt} attempts "
                            f"— runaway retry loop (exceeds threshold of {RUNAWAY_THRESHOLD})."
                        ),
                        step_name=name,
                        severity="critical",
                    )
                )
            elif count > expected_max:
                issues.append(
                    Issue(
                        category="repeated_step",
                        message=(
                            f"'{name}' step executed {count} times across {max_attempt} attempts "
                            f"— exceeds expected retry count."
                        ),
                        step_name=name,
                        severity="warning",
                    )
                )
            # else: within expected retry bounds, don't flag
        else:
            # No attempt markers: flag any repetition as potential issue
            if count > RUNAWAY_THRESHOLD:
                severity = "critical"
                qualifier = "runaway retry loop"
            else:
                severity = "warning"
                qualifier = "possible retry loop or unstable step"

            issues.append(
                Issue(
                    category="repeated_step",
                    message=f"'{name}' step executed {count} times — {qualifier}.",
                    step_name=name,
                    severity=severity,
                )
            )

    return issues


def detect_step_errors(trace: ExecutionTrace) -> list[Issue]:
    """Flag individual steps that reported their own error, independent of overall success."""
    issues = []
    for step in trace.steps:
        if step.error:
            issues.append(
                Issue(
                    category="step_error",
                    message=f"'{step.name}' step reported an error: {step.error}",
                    step_name=step.name,
                    severity="critical",
                )
            )
    return issues


def detect_failure(trace: ExecutionTrace, prior_issues: list[Issue]) -> list[Issue]:
    """If the overall task failed, report it and, if possible, correlate it with an
    earlier step that was already flagged by another detector."""
    if trace.success:
        return []

    flagged_step_names = {issue.step_name for issue in prior_issues if issue.step_name}

    correlated_step_name = None
    for step in trace.steps:
        if step.name in flagged_step_names:
            correlated_step_name = step.name
            break

    error_text = trace.error or "no error message provided"
    if correlated_step_name:
        message = (
            f"Failure occurred after the '{correlated_step_name}' step "
            f"(error: {error_text}), which was already flagged above as a "
            "potential issue."
        )
    else:
        message = f"Task failed: {error_text}"

    return [
        Issue(
            category="failure",
            message=message,
            step_name=correlated_step_name,
            severity="critical",
        )
    ]
