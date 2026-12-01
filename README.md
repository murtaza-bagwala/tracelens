# TraceLens

**Build, maintain, and test against golden datasets for your LLM agents.**

TraceLens is a CLI-first evaluation toolkit for LLM agents. It complements production observability tools like Langfuse and Phoenix: while they observe what happens in production, TraceLens builds the golden dataset, checks every change against it with honest statistics, and recommends which agent design to ship.

No server required. CI-friendly. Zero core dependencies.

## How It Works

![TraceLens Workflow](docs/diagrams/tracelens-workflow.png)

The workflow: generate draft Q&A pairs from your documents, review and promote them to golden status, then run your agent variants against the golden set. TraceLens computes confidence intervals, identifies Pareto-optimal designs, and fails CI only on statistically significant regressions.

[Interactive diagram](docs/diagrams/tracelens-workflow.html) (download and open locally, or use [htmlpreview.github.io](https://htmlpreview.github.io/))

## Quick Start

```bash
# Install
pip install tracelens  # or: agentgold, agentbench, goldenevals

# 1. Generate draft Q&A pairs from your documents
tracelens dataset generate \
  --docs my_docs/ \
  --output drafts.jsonl \
  --num-questions 10

# 2. Review and promote to golden status
tracelens dataset review drafts.jsonl --accept-all

# 3. Check dataset health
tracelens dataset check drafts.jsonl

# 4. Run evaluation with HTML report
tracelens run drafts.jsonl --report report.html --output results.json

# 5. Use as CI regression gate
tracelens run drafts.jsonl --baseline results.json --fail-on-drop 0.05
```

## Features

### Golden Dataset Management

Create and maintain versioned datasets of human-verified question/answer pairs:

```bash
# Check dataset health (duplicates, coverage, missing fields)
tracelens dataset check golden_set.jsonl

# Generate draft Q&A pairs from documents
tracelens dataset generate --docs policy_docs.md --output drafts.jsonl

# Review and promote drafts to golden status
tracelens dataset review drafts.jsonl --output golden_set.jsonl
```

### Honest Evaluation

TraceLens fixes common evaluation pitfalls:

- **No keyword leakage**: Reflection prompts don't reveal reference answer terms
- **Mock results labeled**: Mock client outputs are clearly marked `[MOCK]`
- **Statistical rigor**: Wilson score intervals, bootstrap CIs, Pareto ranking
- **Configured retry awareness**: Intentional retries aren't flagged as runaway loops

### Bring Your Own Agent

Wrap your agent with the `@variant` decorator:

```python
from tracelens.agents import AgentResult, variant


@variant("my_agent")
def my_agent(question: str, config: dict | None = None) -> AgentResult:
    answer = call_my_llm(question, **config or {})
    return AgentResult(answer=answer, sources=["doc1.txt"], usage={"tokens_in": 100, "cost": 0.001})
```

### Multiple Graders

- **Exact match**: Strict string comparison
- **Keyword**: Check for required terms from reference
- **Rule-based**: Conditional rules (e.g., HANDOFF scenarios)
- **LLM-as-judge**: Configurable evaluation criteria

### Statistical Analysis

```
Variant     Success Rate (95% CI)    Cost/Success    Pareto
─────────────────────────────────────────────────────────────
gpt-4       87% (79%-93%)            $0.0234         ✓
gpt-3.5     71% (62%-79%)            $0.0089         ✓
baseline    45% (36%-54%)            $0.0156         

Recommendation: gpt-4 is significantly better than gpt-3.5 (non-overlapping CIs).
However, gpt-3.5 has lower cost per success. Both are Pareto-optimal.
```

### CI Integration

```bash
# Establish baseline
tracelens run golden_set.jsonl --output baseline.json

# Regression gate: fail CI only on statistically significant drops
tracelens run golden_set.jsonl \
  --baseline baseline.json \
  --fail-on-drop 0.05 \
  --report report.html
```

The regression gate uses Wilson score intervals to avoid false positives from random variation. CI only fails when the confidence intervals don't overlap.

## How This Differs from Langfuse/Phoenix

| Tool | Purpose |
|------|---------|
| **Langfuse/Phoenix** | Observe production: traces, latency, costs, user feedback |
| **TraceLens** | Build the test suite: golden datasets, regression testing, ship decisions |

Langfuse tells you what happened. TraceLens tells you what to ship.

They're complementary: use Langfuse to observe production, then mine failures into your TraceLens golden set. Use TraceLens to validate changes before they reach production.

## Installation

```bash
# Core (zero dependencies)
pip install tracelens

# With YAML config support
pip install "tracelens[yaml]"

# With PDF document parsing for dataset generation
pip install "tracelens[pdf]"

# Everything
pip install "tracelens[all]"
```

## Example: Insurance Chatbot

See `examples/insurance_chatbot/` for a complete worked example:

```bash
cd examples/insurance_chatbot
python agent.py  # Test the agent

# Run evaluation
tracelens experiment golden_set.jsonl \
  --config ../../examples/configs/baseline.json \
  --config ../../examples/configs/reflective.json
```

## Documentation

- [DESIGN.md](DESIGN.md) - Architecture and roadmap
- [CONTRIBUTING.md](CONTRIBUTING.md) - How to contribute
- [CHANGELOG.md](CHANGELOG.md) - Version history
- [examples/](examples/) - Worked examples

## Roadmap

Completed:
- [x] Golden dataset management (generate, review, check)
- [x] Regression gate with statistical significance
- [x] Judge calibration (Cohen's kappa)
- [x] Self-contained HTML report with inline SVG
- [x] Pareto frontier cost/accuracy analysis
- [x] Wilson score intervals for success rates

Planned:
- [ ] OTel GenAI / Langfuse trace import
- [ ] Export traces back to Langfuse
- [ ] Mine production failures into golden set
- [ ] Documentation site
- [ ] Interactive chart filtering in HTML report

## License

MIT License - see [LICENSE](LICENSE)

---

*TraceLens: Because "it works on my prompt" isn't good enough for production.*
