"""Tests for the grading system."""

from tracelens.graders import (
    ExactMatchGrader,
    GradeResult,
    KeywordGrader,
    LLMJudgeGrader,
    RuleBasedGrader,
)
from tracelens.graders.base import GradeInput
from tracelens.graders.rule_based import Rule, tag_condition, contains_check


def _make_input(
    question: str = "What is the deductible?",
    expected: str = "The deductible is $250 per claim.",
    actual: str = "Your deductible is $250 per claim.",
    tags: list[str] | None = None,
    sources: list[str] | None = None,
) -> GradeInput:
    return GradeInput(
        question=question,
        expected=expected,
        actual=actual,
        tags=tags,
        sources=sources,
    )


# ExactMatchGrader tests


def test_exact_match_grader_pass():
    grader = ExactMatchGrader()
    input = _make_input(expected="hello world", actual="Hello World")

    result = grader.grade(input)

    assert result.passed is True
    assert result.score == 1.0


def test_exact_match_grader_fail():
    grader = ExactMatchGrader()
    input = _make_input(expected="hello world", actual="goodbye world")

    result = grader.grade(input)

    assert result.passed is False
    assert result.score < 1.0


def test_exact_match_grader_case_sensitive():
    grader = ExactMatchGrader(case_sensitive=True)
    input = _make_input(expected="Hello", actual="hello")

    result = grader.grade(input)

    assert result.passed is False


def test_exact_match_grader_whitespace_normalization():
    grader = ExactMatchGrader()
    input = _make_input(expected="hello   world", actual="hello world")

    result = grader.grade(input)

    assert result.passed is True


# KeywordGrader tests


def test_keyword_grader_pass_with_coverage():
    grader = KeywordGrader(pass_threshold=0.6)
    input = _make_input(
        expected="The deductible is $250 per claim.",
        actual="Your plan has a deductible of $250 for each claim you make.",
    )

    result = grader.grade(input)

    assert result.passed is True
    assert result.score >= 0.6


def test_keyword_grader_fail_low_coverage():
    grader = KeywordGrader(pass_threshold=0.8)
    input = _make_input(
        expected="The deductible is $250 per claim.",
        actual="Please refer to your policy documents.",
    )

    result = grader.grade(input)

    assert result.passed is False
    assert "missing" in result.reason.lower()


def test_keyword_grader_explicit_keywords():
    grader = KeywordGrader(required_keywords=["deductible", "250"])
    input = _make_input(actual="The deductible is $250.")

    result = grader.grade(input)

    assert result.passed is True
    assert result.details["keywords_found"] == 2


def test_keyword_grader_empty_expected():
    grader = KeywordGrader()
    input = _make_input(expected="", actual="Some response")

    result = grader.grade(input)

    assert result.passed is True
    assert result.details["keywords_expected"] == 0


# RuleBasedGrader tests


def test_rule_based_grader_handoff_rule():
    grader = RuleBasedGrader()
    input = _make_input(
        tags=["HANDOFF"],
        expected="Transfer to a human agent.",
        actual="I'm sorry, I can't help with that specific issue. Let me transfer you to a human agent who can assist you better.",
    )

    result = grader.grade(input)

    assert result.passed is True
    assert "handoff" in result.reason.lower()


def test_rule_based_grader_handoff_rule_with_hallucination():
    grader = RuleBasedGrader()
    input = _make_input(
        tags=["HANDOFF"],
        expected="Transfer to a human agent.",
        actual="Your policy number is 12345. Let me transfer you to an agent.",
    )

    result = grader.grade(input)

    # Should fail or have reduced score due to hallucinated policy number
    assert result.score < 1.0


def test_rule_based_grader_no_matching_rule():
    grader = RuleBasedGrader(default_pass=True)
    input = _make_input(tags=["NORMAL_QUESTION"])

    result = grader.grade(input)

    assert result.passed is True
    assert result.details["matched_rule"] is None


def test_rule_based_grader_custom_rule():
    custom_rule = Rule(
        name="must_apologize",
        condition=tag_condition("COMPLAINT"),
        check=contains_check([r"(sorry|apologize|apologies)"]),
        priority=50,
    )
    grader = RuleBasedGrader(rules=[custom_rule], include_builtin_rules=False)
    input = _make_input(
        tags=["COMPLAINT"],
        actual="I'm sorry to hear about your experience. We apologize for the inconvenience.",
    )

    result = grader.grade(input)

    assert result.passed is True
    assert result.details["matched_rule"] == "must_apologize"


# LLMJudgeGrader tests


def test_llm_judge_grader_mock_mode():
    grader = LLMJudgeGrader(criteria=["correct", "complete"])
    input = _make_input(
        expected="The deductible is $250 per claim.",
        actual="Your plan has a deductible of $250 for each claim.",
    )

    result = grader.grade(input)

    # Mock judge uses keyword fallback
    assert "[MOCK JUDGE]" in result.reason
    assert result.judge_model == "mock"
    assert result.judge_prompt is not None


def test_llm_judge_grader_records_prompt():
    grader = LLMJudgeGrader(criteria=["correct"], custom_instructions="Be strict.")
    input = _make_input()

    result = grader.grade(input)

    assert result.judge_prompt is not None
    assert "Be strict" in result.judge_prompt
    assert input.question in result.judge_prompt


def test_llm_judge_grader_with_sources():
    grader = LLMJudgeGrader(criteria=["grounded_in_sources"])
    input = _make_input(
        sources=["Policy document states: Deductible is $250."],
    )

    result = grader.grade(input)

    assert "SOURCES" in result.judge_prompt


# GradeResult tests


def test_grade_result_valid_score():
    result = GradeResult(passed=True, score=0.8, reason="Good")
    assert result.score == 0.8


def test_grade_result_invalid_score_raises():
    import pytest

    with pytest.raises(ValueError):
        GradeResult(passed=True, score=1.5, reason="Bad score")

    with pytest.raises(ValueError):
        GradeResult(passed=True, score=-0.1, reason="Bad score")


def test_grade_result_includes_judge_metadata():
    result = GradeResult(
        passed=True,
        score=1.0,
        reason="Good",
        judge_model="gpt-4",
        judge_prompt="Evaluate this...",
    )

    assert result.judge_model == "gpt-4"
    assert result.judge_prompt == "Evaluate this..."
