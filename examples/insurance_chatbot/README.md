# Insurance Chatbot Example

This example demonstrates how to use TraceLens to evaluate an insurance policy chatbot.

## Contents

- `policy_docs.md` - Sample insurance policy documentation
- `golden_set.jsonl` - Golden dataset with verified Q&A pairs
- `experiment.yaml` - Experiment configuration
- `agent.py` - Example agent implementation using `@variant` decorator

## Running the Example

### 1. Test the agent directly

```bash
cd examples/insurance_chatbot
python agent.py
```

### 2. Run the experiment (with mock client)

```bash
# From the repository root
tracelens experiment examples/insurance_chatbot/golden_set.jsonl \
  --config examples/configs/baseline.json \
  --config examples/configs/reflective.json
```

### 3. Check dataset health

```bash
# Coming soon: tracelens dataset check examples/insurance_chatbot/golden_set.jsonl
```

## Understanding the Example

### Golden Dataset Format

The dataset uses JSONL format with a manifest header:

```json
{"name": "insurance_chatbot_golden", "version": "1.0", ...}
{"id": "deductible_basic", "question": "What is the deductible?", "expected": "$250", "tags": ["coverage"], ...}
```

### Agent Adapter

The `@variant` decorator registers the agent for use in experiments:

```python
from tracelens.agents import AgentResult, variant

@variant("insurance_bot")
def insurance_bot(question: str, config: dict | None = None) -> AgentResult:
    answer = generate_answer(question, config)
    return AgentResult(answer=answer, sources=["policy_docs.md"])
```

### HANDOFF Scenarios

Items tagged with `HANDOFF` are evaluated using the rule-based grader, which checks that the agent:
- Acknowledges it can't fully answer
- Offers to escalate to a human
- Doesn't hallucinate specific details

## Notes

This example uses the `MockModelClient` and doesn't require any API keys. To use real models, configure the `OpenAIClient` with your API key.
