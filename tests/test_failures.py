from tracelens.analyzer.failures import (
    detect_failure,
    detect_repeated_steps,
    detect_step_errors,
)
from tracelens.models.review import Issue
from tracelens.models.trace import ExecutionTrace


def test_detect_repeated_steps_without_attempt_markers():
    """Steps without attempt markers are flagged as potential retry issues."""
    trace = ExecutionTrace.from_dict(
        {
            "task": "t",
            "steps": [
                {"name": "call_llm", "type": "llm", "duration_ms": 10},
                {"name": "call_llm", "type": "llm", "duration_ms": 10},
                {"name": "call_llm", "type": "llm", "duration_ms": 10},
                {"name": "call_tool", "type": "tool", "duration_ms": 10},
            ],
        }
    )
    issues = detect_repeated_steps(trace)
    assert len(issues) == 1
    assert issues[0].step_name == "call_llm"
    assert "3 times" in issues[0].message


def test_detect_repeated_steps_with_configured_retries():
    """Steps with attempt markers within configured retry count are NOT flagged."""
    trace = ExecutionTrace.from_dict(
        {
            "task": "t",
            "steps": [
                {"name": "executor", "type": "llm", "extra": {"attempt": 1}},
                {"name": "evaluator", "type": "llm", "extra": {"attempt": 1}},
                {"name": "executor", "type": "llm", "extra": {"attempt": 2}},
                {"name": "evaluator", "type": "llm", "extra": {"attempt": 2}},
                {"name": "executor", "type": "llm", "extra": {"attempt": 3}},
                {"name": "evaluator", "type": "llm", "extra": {"attempt": 3}},
            ],
        }
    )
    # With configured_retries=2, we expect 3 attempts max (initial + 2 retries)
    # 3 executions of each step is within bounds
    issues = detect_repeated_steps(trace, configured_retries=2)
    assert len(issues) == 0


def test_detect_repeated_steps_exceeds_configured_retries():
    """Steps exceeding configured retry count are flagged."""
    trace = ExecutionTrace.from_dict(
        {
            "task": "t",
            "steps": [
                {"name": "executor", "type": "llm", "extra": {"attempt": 1}},
                {"name": "executor", "type": "llm", "extra": {"attempt": 2}},
                {"name": "executor", "type": "llm", "extra": {"attempt": 3}},
                {"name": "executor", "type": "llm", "extra": {"attempt": 4}},
                {"name": "executor", "type": "llm", "extra": {"attempt": 5}},
            ],
        }
    )
    # With configured_retries=2, we expect max 3 attempts; 5 exceeds this
    issues = detect_repeated_steps(trace, configured_retries=2)
    assert len(issues) == 1
    assert issues[0].step_name == "executor"
    assert "5 times" in issues[0].message


def test_detect_repeated_steps_runaway_loop():
    """Steps running excessively are flagged as critical runaway loop."""
    trace = ExecutionTrace.from_dict(
        {
            "task": "t",
            "steps": [
                {"name": "loop", "type": "llm", "extra": {"attempt": i}}
                for i in range(1, 8)  # 7 iterations - exceeds RUNAWAY_THRESHOLD (5)
            ],
        }
    )
    issues = detect_repeated_steps(trace, configured_retries=10)
    assert len(issues) == 1
    assert issues[0].severity == "critical"
    assert "runaway" in issues[0].message.lower()


def test_detect_repeated_steps_none():
    trace = ExecutionTrace.from_dict(
        {
            "task": "t",
            "steps": [{"name": "a", "type": "llm"}, {"name": "b", "type": "tool"}],
        }
    )
    assert detect_repeated_steps(trace) == []


def test_detect_step_errors():
    trace = ExecutionTrace.from_dict(
        {
            "task": "t",
            "steps": [
                {"name": "a", "type": "tool", "error": "timeout"},
                {"name": "b", "type": "llm"},
            ],
        }
    )
    issues = detect_step_errors(trace)
    assert len(issues) == 1
    assert issues[0].step_name == "a"
    assert "timeout" in issues[0].message


def test_detect_failure_success_no_issue():
    trace = ExecutionTrace.from_dict({"task": "t", "steps": [], "success": True})
    assert detect_failure(trace, prior_issues=[]) == []


def test_detect_failure_no_correlation():
    trace = ExecutionTrace.from_dict(
        {"task": "t", "steps": [{"name": "a", "type": "llm"}], "success": False, "error": "boom"}
    )
    issues = detect_failure(trace, prior_issues=[])
    assert len(issues) == 1
    assert issues[0].step_name is None
    assert "Task failed: boom" in issues[0].message


def test_detect_failure_with_correlation(sample_trace_dict):
    trace = ExecutionTrace.from_dict(sample_trace_dict)
    prior = [
        Issue(
            category="low_retrieval_documents",
            message="'retrieve_policy' step returned only 2 document(s).",
            step_name="retrieve_policy",
        )
    ]
    issues = detect_failure(trace, prior_issues=prior)
    assert len(issues) == 1
    assert issues[0].step_name == "retrieve_policy"
    assert "retrieve_policy" in issues[0].message
    assert "Incorrect policy recommendation" in issues[0].message
