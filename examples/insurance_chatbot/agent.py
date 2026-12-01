"""Example agent adapter for the insurance chatbot.

This demonstrates how to wrap a custom agent using the @variant decorator.
Run this example with the mock client (no API key required):

    cd examples/insurance_chatbot
    python agent.py

Or use it in an experiment config:

    agent: examples.insurance_chatbot.agent.insurance_bot
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from tracelens.agents import AgentResult, variant
from tracelens.runtime.model_client import MockModelClient

POLICY_DOCS = Path(__file__).parent / "policy_docs.md"


def load_policy_docs() -> str:
    """Load the policy documentation."""
    if POLICY_DOCS.exists():
        return POLICY_DOCS.read_text()
    return ""


@variant("insurance_bot")
def insurance_bot(question: str, config: Optional[dict[str, Any]] = None) -> AgentResult:
    """Example insurance chatbot agent.

    This is a simple RAG-style agent that:
    1. Loads policy documentation
    2. Uses a model to generate an answer
    3. Returns the answer with sources

    Config options:
        model: Model to use (default: mock)
        temperature: Temperature for generation
    """
    config = config or {}

    # Load context
    context = load_policy_docs()

    # For this example, we use the mock client
    # In production, you'd use OpenAIClient or similar
    client = MockModelClient()

    # Simulate RAG-style prompt
    prompt = f"""You are an insurance policy assistant. Answer the question based on the policy documentation.

Documentation:
{context[:1000]}...

Question: {question}

Answer:"""

    response = client.complete(prompt)

    # Generate a mock answer based on the question
    # In production, you'd use the actual model response
    if "deductible" in question.lower():
        if "premium" in question.lower():
            answer = "[MOCK] The Premium plan has a $100 deductible per claim."
        else:
            answer = "[MOCK] The Basic Travel plan has a $250 deductible per claim."
    elif "covid" in question.lower():
        answer = "[MOCK] Yes, COVID-19 cancellations are covered up to $1,000 per person on the Basic plan."
    elif "rental car" in question.lower():
        answer = (
            "[MOCK] The Premium plan covers rental car damage up to $50,000 with a $500 excess."
        )
    else:
        answer = f"[MOCK] Based on the policy documentation, {question.lower().rstrip('?')}."

    return AgentResult(
        answer=answer,
        sources=["policy_docs.md"],
        usage={
            "tokens_in": response.tokens_in,
            "tokens_out": response.tokens_out,
            "cost": response.cost,
            "latency_ms": response.latency_ms,
        },
        metadata={"model": "mock", "is_mock": True},
    )


if __name__ == "__main__":
    # Test the agent
    questions = [
        "What is the deductible on the Basic Travel plan?",
        "Is rental car damage covered under the Premium plan?",
        "Does the Basic Travel plan cover COVID-19?",
    ]

    print("Testing Insurance Bot Agent")
    print("=" * 50)

    for q in questions:
        result = insurance_bot(q)
        print(f"\nQ: {q}")
        print(f"A: {result.answer}")
        print(f"Sources: {result.sources}")
        print(f"Cost: ${result.usage['cost']:.6f}")
