"""Grading system for evaluating agent responses against golden dataset answers.

Provides multiple grader types:
- ExactMatchGrader: Exact string match (case-insensitive by default)
- KeywordGrader: Check presence of required keywords in response
- RuleBasedGrader: Conditional rules based on item tags (e.g., HANDOFF scenarios)
- LLMJudgeGrader: LLM-as-judge with configurable evaluation criteria

Graders return a GradeResult containing:
- passed: Whether the response meets the grading criteria
- score: Numeric score (0.0-1.0)
- reason: Human-readable explanation
- details: Additional metadata for debugging/analysis
"""

from tracelens.graders.base import Grader, GradeResult
from tracelens.graders.exact_match import ExactMatchGrader
from tracelens.graders.keyword import KeywordGrader
from tracelens.graders.llm_judge import LLMJudgeGrader
from tracelens.graders.rule_based import RuleBasedGrader

__all__ = [
    "GradeResult",
    "Grader",
    "ExactMatchGrader",
    "KeywordGrader",
    "RuleBasedGrader",
    "LLMJudgeGrader",
]
