"""Reflection node: turns the evaluator's verdict into a concrete critique
the executor can act on next attempt.

IMPORTANT: Reflection must NOT see reference answer details (such as missing
keywords) — that would trivially allow the agent to "cheat" by simply including
the leaked reference terms. The reflection step should only see:
  1. The model's own draft answer
  2. A non-revealing grader verdict (e.g., "incomplete", "factually off", score)

This ensures honest evaluation: the agent must actually improve its reasoning,
not just copy leaked answers."""

from __future__ import annotations

from tracelens.runtime.model_client import ModelClient
from tracelens.runtime.node import LoopContext, NodeResult


class MockReflection:
    """Deterministic critique built from the evaluator's non-revealing verdict.

    The critique does NOT include the missing reference terms (that would leak
    the answer). Instead, it provides generic guidance based on the evaluator's
    pass/fail decision and score, allowing the agent to reflect on its own
    answer without seeing what the "correct" terms are.
    """

    name = "reflect"
    step_type = "llm"

    def __init__(self, client: ModelClient) -> None:
        self.client = client

    def run(self, ctx: LoopContext) -> NodeResult:
        score = ctx.eval_score if hasattr(ctx, "eval_score") else None
        answer_preview = (
            (ctx.draft_answer[:100] + "...") if len(ctx.draft_answer) > 100 else ctx.draft_answer
        )

        if score is not None and score < 0.3:
            critique = (
                f"Your answer appears to be missing key information. "
                f"Re-read the context carefully and ensure you address the specific question. "
                f"Current answer: '{answer_preview}'"
            )
        elif score is not None and score < 0.6:
            critique = (
                f"Your answer partially addresses the question but lacks some details. "
                f"Check if there are specific facts, numbers, or policies mentioned in the context "
                f"that should be included. Current answer: '{answer_preview}'"
            )
        else:
            critique = (
                f"Revise the answer for clarity and completeness. "
                f"Make sure all relevant details from the context are included. "
                f"Current answer: '{answer_preview}'"
            )

        response = self.client.complete(critique)

        return NodeResult(
            output=critique,
            tokens_in=response.tokens_in,
            tokens_out=response.tokens_out,
            cost=response.cost,
            latency_ms=response.latency_ms,
        )
