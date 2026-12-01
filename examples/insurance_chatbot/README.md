# Insurance Chatbot Example

This example demonstrates how to use TraceLens to build, maintain, and test a golden evaluation dataset for an insurance policy chatbot.

## Contents

- `policy_docs.md` - Sample insurance policy documentation
- `golden_set.jsonl` - Golden dataset with verified Q&A pairs
- `experiment.yaml` - Experiment configuration
- `agent.py` - Example agent implementation using `@variant` decorator

## Complete Workflow Demo

This example walks through the full TraceLens workflow using the mock client (no API keys required).

### Step 1: Generate draft Q&A pairs from documents

```bash
# Generate 5 questions per document from policy_docs.md
tracelens dataset generate \
  --docs examples/insurance_chatbot/policy_docs.md \
  --output /tmp/drafts.jsonl \
  --num-questions 5 \
  --tags "insurance,coverage,claims"
```

### Step 2: Review and promote drafts to golden status

```bash
# Interactive review (press 'a' to accept, 'e' to edit, 'r' to reject, 's' to skip)
tracelens dataset review /tmp/drafts.jsonl --output /tmp/reviewed.jsonl

# Or accept all drafts without interactive review
tracelens dataset review /tmp/drafts.jsonl --accept-all
```

### Step 3: Check dataset health

```bash
# Check for duplicates, missing fields, coverage issues
tracelens dataset check examples/insurance_chatbot/golden_set.jsonl

# JSON output for CI integration
tracelens dataset check examples/insurance_chatbot/golden_set.jsonl --format json
```

### Step 4: Run evaluation

```bash
# Basic run
tracelens run examples/insurance_chatbot/golden_set.jsonl

# Run with HTML report
tracelens run examples/insurance_chatbot/golden_set.jsonl \
  --report /tmp/report.html \
  --output /tmp/results.json

# Run multiple configs
tracelens run examples/insurance_chatbot/golden_set.jsonl \
  --config examples/configs/baseline.json \
  --config examples/configs/reflective.json \
  --report /tmp/comparison.html
```

### Step 5: Regression testing in CI

```bash
# First, establish baseline
tracelens run examples/insurance_chatbot/golden_set.jsonl \
  --output baseline.json

# Later, test against baseline with regression gate
tracelens run examples/insurance_chatbot/golden_set.jsonl \
  --baseline baseline.json \
  --fail-on-drop 0.05  # Exit 1 if success rate drops >5% significantly

# This fails CI only on STATISTICALLY SIGNIFICANT drops
# (overlapping confidence intervals won't trigger failure)
```

### Step 6: Judge calibration

Create a CSV with human labels vs judge labels:
```csv
item_id,human_label,judge_label
1,pass,pass
2,fail,fail
3,pass,fail
```

```bash
# Calculate Cohen's kappa agreement
tracelens judge calibrate labels.csv

# JSON output
tracelens judge calibrate labels.csv --format json
```

## Understanding the Example

### Golden Dataset Format

The dataset uses JSONL format with a manifest header:

```json
{"name": "insurance_chatbot_golden", "version": "1.0", "description": "..."}
{"id": "deductible_basic", "question": "What is the deductible?", "expected": "$250", "tags": ["coverage"], "status": "golden"}
```

Fields:
- `id` - Unique identifier
- `question` - Input question
- `expected` - Expected answer (keywords or full text)
- `tags` - Categories for filtering and coverage analysis
- `status` - `draft`, `golden`, or `rejected`
- `sources` - Optional list of source documents

### Agent Adapter with @variant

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

### Honest Evaluation (No Keyword Leakage)

TraceLens ensures honest evaluation by NOT exposing reference keywords to the reflection loop. The reflection node only sees:
- The current draft answer
- A score (0.0-1.0)
- Generic guidance ("your answer appears to be missing key information")

This prevents the agent from "cheating" by extracting keywords from error messages.

### Regression Gate (Statistically Sound)

The `--fail-on-drop` flag only triggers failures when:
1. The success rate dropped by more than the threshold
2. The 95% confidence intervals don't overlap (statistically significant)

This prevents flaky CI from random variation in test results.

## Notes

This example uses the `MockModelClient` and doesn't require any API keys. Mock outputs are clearly labeled with `[MOCK:]` prefix. To use real models, configure the `OpenAIClient` with your API key.
