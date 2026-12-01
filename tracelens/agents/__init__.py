"""Bring-your-own-agent system for evaluating custom agent implementations.

Provides:
- @variant decorator to register agent implementations
- AgentAdapter to wrap custom agent functions
- MockAgent as an example agent using the built-in mock loop

Usage:

    from tracelens.agents import variant, AgentResult

    @variant("my_agent")
    def my_agent(question: str, config: dict | None = None) -> AgentResult:
        # Your agent implementation here
        answer = call_my_llm(question, **config or {})
        return AgentResult(
            answer=answer,
            sources=["doc1.txt", "doc2.txt"],
            usage={"tokens_in": 100, "tokens_out": 50, "cost": 0.001},
        )

    # Then in experiment config:
    # agent: my_agent
    # variants:
    #   - name: gpt4
    #     config: {model: gpt-4}
    #   - name: gpt35
    #     config: {model: gpt-3.5-turbo}
"""

from tracelens.agents.adapter import AgentAdapter, AgentResult, variant
from tracelens.agents.mock_agent import MockAgent

__all__ = [
    "AgentAdapter",
    "AgentResult",
    "variant",
    "MockAgent",
]
