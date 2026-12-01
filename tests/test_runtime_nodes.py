from tracelens.runtime.evaluator import KeywordOverlapEvaluator
from tracelens.runtime.executor import RagExecutor, SingleCallExecutor
from tracelens.runtime.model_client import MockModelClient
from tracelens.runtime.node import LoopContext
from tracelens.runtime.planner import MockPlanner
from tracelens.runtime.reflection import MockReflection


def _ctx(**overrides) -> LoopContext:
    defaults = dict(task="What is the deductible?", reference="The plan has a $250 deductible.")
    defaults.update(overrides)
    return LoopContext(**defaults)


def test_planner_is_deterministic():
    planner = MockPlanner(MockModelClient())
    ctx = _ctx()

    first = planner.run(ctx)
    second = planner.run(ctx)

    assert first == second
    assert first.decision == "ok"


def test_single_call_executor_ignores_context():
    executor = SingleCallExecutor(MockModelClient())
    with_context = executor.run(_ctx(context="The plan has a $250 deductible per claim."))
    without_context = executor.run(_ctx(context=""))

    assert with_context.output == without_context.output


def test_rag_executor_folds_in_context_and_documents_found():
    executor = RagExecutor(MockModelClient())

    grounded = executor.run(_ctx(context="The plan has a $250 deductible per claim."))
    ungrounded = executor.run(_ctx(context=""))

    assert "deductible" in grounded.output
    assert grounded.documents_found == 1
    assert ungrounded.documents_found == 0


def test_rag_executor_appends_critique():
    executor = RagExecutor(MockModelClient())

    result = executor.run(_ctx(context="Some context.", critique="Include these terms: 250"))

    assert "Include these terms: 250" in result.output


def test_evaluator_passes_when_answer_covers_reference():
    evaluator = KeywordOverlapEvaluator(MockModelClient(), pass_threshold=0.6)

    result = evaluator.run(
        _ctx(
            reference="The plan has a $250 deductible.",
            draft_answer="Your plan has a 250 deductible.",
        )
    )

    assert result.decision == "pass"
    assert result.metadata["missing_keywords"] == []


def test_evaluator_fails_and_reports_missing_keywords():
    evaluator = KeywordOverlapEvaluator(MockModelClient(), pass_threshold=0.6)

    result = evaluator.run(
        _ctx(
            reference="The plan has a $250 deductible per claim.",
            draft_answer="Please consult the relevant documentation.",
        )
    )

    assert result.decision == "fail"
    # Keywords are still tracked internally for diagnostics, but NOT leaked to reflection
    assert "deductible" in result.metadata["missing_keywords"]
    # The reason should NOT reveal the actual missing keywords (prevents cheating)
    assert result.reason is not None
    assert "deductible" not in result.reason
    assert "key term(s) missing" in result.reason


def test_reflection_provides_non_revealing_guidance():
    """Reflection must NOT see reference keywords (that would leak the answer).
    It only gets the score and provides generic improvement guidance."""
    reflection = MockReflection(MockModelClient())

    # Low score should give "missing key information" guidance
    result = reflection.run(_ctx(eval_score=0.2, draft_answer="Some bad answer"))
    assert "missing key information" in result.output
    # Must NOT contain any reference-specific keywords
    assert "deductible" not in result.output
    assert "250" not in result.output

    # Medium score should give "partially addresses" guidance
    result = reflection.run(_ctx(eval_score=0.4, draft_answer="Partial answer here"))
    assert "partially addresses" in result.output


def test_reflection_falls_back_when_no_score():
    reflection = MockReflection(MockModelClient())

    # When no score is available, should give generic guidance
    result = reflection.run(_ctx(eval_score=None))

    assert result.output
    assert "clarity and completeness" in result.output
