"""Mock agent implementation using the built-in mock loop.

This serves as an example agent and is used for testing. Its outputs are
clearly labeled as [MOCK] to distinguish from real agent outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from tracelens.agents.adapter import AgentResult, variant
from tracelens.runtime.model_client import MockModelClient


@dataclass
class MockAgent:
    """Example agent using the built-in mock model client.

    This is a simple agent that uses the MockModelClient to generate
    responses. It's useful for testing the evaluation framework without
    making real API calls.

    Config options:
        pass_rate: Probability of generating a "correct" answer (0.0-1.0)
        include_sources: Whether to include mock sources
    """

    pass_rate: float = 0.5
    include_sources: bool = True

    def __call__(self, question: str, config: Optional[dict[str, Any]] = None) -> AgentResult:
        """Run the mock agent on a question."""
        config = config or {}
        pass_rate = config.get("pass_rate", self.pass_rate)
        include_sources = config.get("include_sources", self.include_sources)

        client = MockModelClient()
        response = client.complete(question)

        # Generate deterministic "pass/fail" based on question hash
        question_hash = sum(ord(c) for c in question)
        should_pass = (question_hash % 100) < (pass_rate * 100)

        if should_pass:
            answer = (
                f"[MOCK ANSWER] Based on the information available, {question.lower().rstrip('?')}."
            )
        else:
            answer = (
                "[MOCK ANSWER] I don't have enough information to answer this question accurately."
            )

        sources = None
        if include_sources:
            sources = ["[MOCK SOURCE] policy_document.txt", "[MOCK SOURCE] faq.md"]

        return AgentResult(
            answer=answer,
            sources=sources,
            usage={
                "tokens_in": response.tokens_in,
                "tokens_out": response.tokens_out,
                "cost": response.cost,
                "latency_ms": response.latency_ms,
            },
            metadata={"is_mock": True, "pass_rate": pass_rate},
        )


# Register the mock agent as a variant
_mock_agent_instance = MockAgent()


@variant("mock")
def mock_agent(question: str, config: Optional[dict[str, Any]] = None) -> AgentResult:
    """Mock agent that generates deterministic responses.

    Config options:
        pass_rate: Probability of generating a "correct" answer (0.0-1.0)
        include_sources: Whether to include mock sources
    """
    return _mock_agent_instance(question, config)


@variant("mock_always_pass")
def mock_always_pass(question: str, config: Optional[dict[str, Any]] = None) -> AgentResult:
    """Mock agent that always generates 'passing' responses."""
    config = config or {}
    config["pass_rate"] = 1.0
    return _mock_agent_instance(question, config)


@variant("mock_always_fail")
def mock_always_fail(question: str, config: Optional[dict[str, Any]] = None) -> AgentResult:
    """Mock agent that always generates 'failing' responses."""
    config = config or {}
    config["pass_rate"] = 0.0
    return _mock_agent_instance(question, config)
