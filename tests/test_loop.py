from collections import Counter

from tracelens.analyzer.engine import analyze_trace
from tracelens.models.dataset import DatasetRow
from tracelens.models.loop_config import LoopConfig
from tracelens.runtime.loop import run_loop
from tracelens.runtime.model_client import MockModelClient

ROW = DatasetRow(
    id="deductible",
    input="What is the deductible on the Basic Travel plan?",
    reference="The Basic Travel plan has a $250 deductible per claim.",
    context="The Basic Travel plan is our entry-level travel insurance product, "
    "covering trip cancellation and baggage loss.",
)


def test_baseline_config_fails_with_minimal_steps():
    config = LoopConfig(
        name="baseline",
        planner={"type": "none"},
        executor={"type": "single_call"},
        reflection={"enabled": False},
        retries=0,
    )

    trace = run_loop(ROW, config, MockModelClient())

    assert trace.success is False
    assert trace.error is not None
    assert [step.name for step in trace.steps] == ["executor", "evaluator"]


def test_reflective_config_runs_reflection_without_leaking_keywords():
    """Verify reflection runs but doesn't trivially pass by leaking reference keywords.

    With a mock client, the executor is deterministic and can't actually use the
    critique to generate a better answer. This is honest behavior: the reflection
    provides guidance but doesn't leak the reference answer. With a real model,
    the critique would help the agent improve through genuine reasoning.

    Key assertion: the reflection critique must NOT contain the missing keywords
    (that would be cheating). It should only contain generic improvement guidance.
    """
    config = LoopConfig(
        name="reflective",
        planner={"type": "llm"},
        executor={"type": "rag"},
        reflection={"enabled": True},
        retries=2,
    )

    trace = run_loop(ROW, config, MockModelClient())

    # With honest reflection (no keyword leakage), the mock executor can't improve
    # This is correct behavior - mock is labeled as mock
    assert trace.success is False

    step_names = [step.name for step in trace.steps]
    assert Counter(step_names)["executor"] == 3  # Initial + 2 retries
    assert "reflect" in step_names

    # Verify reflection steps don't contain the missing keywords from reference
    # (that would leak the answer and allow trivial cheating)
    reflect_steps = [s for s in trace.steps if s.name == "reflect"]
    for step in reflect_steps:
        assert "250" not in step.output
        assert "deductible" not in step.output
        assert "claim" not in step.output


def test_retries_without_reflection_do_not_help():
    """Retries alone (without reflection) don't help the mock executor improve.

    The trace shows configured retries happening (3 attempts), but since the
    analyzer now understands configured retries via attempt markers, it won't
    flag this as a problem when configured_retries is set appropriately.
    """
    config = LoopConfig(
        name="retries_only",
        planner={"type": "llm"},
        executor={"type": "rag"},
        reflection={"enabled": False},
        retries=2,
    )

    trace = run_loop(ROW, config, MockModelClient())

    assert trace.success is False
    step_names = [step.name for step in trace.steps]
    assert Counter(step_names)["executor"] == 3
    assert "reflect" not in step_names

    # Verify the trace has proper attempt markers (indicating configured retries)
    executor_steps = [s for s in trace.steps if s.name == "executor"]
    attempts = [s.extra.get("attempt") for s in executor_steps]
    assert attempts == [1, 2, 3]  # Proper attempt progression

    # With configured_retries known, the analyzer should NOT flag this as an issue
    from tracelens.analyzer.engine import AnalyzerConfig

    review = analyze_trace(trace, AnalyzerConfig(configured_retries=2))
    assert not any(issue.category == "repeated_step" for issue in review.issues)

    # Without configured_retries hint, with attempt markers present, it still won't
    # flag within default threshold because attempt markers indicate intentional retries
    review_no_config = analyze_trace(trace)
    assert not any(issue.category == "repeated_step" for issue in review_no_config.issues)


def test_retries_exhausted_without_reflection_reports_last_evaluator_reason():
    config = LoopConfig(
        name="retries_only",
        planner={"type": "none"},
        executor={"type": "single_call"},
        reflection={"enabled": False},
        retries=1,
    )

    trace = run_loop(ROW, config, MockModelClient())

    assert trace.success is False
    assert "missing" in trace.error
