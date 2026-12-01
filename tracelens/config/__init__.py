"""Experiment configuration system supporting YAML and JSON formats.

Provides:
- ExperimentConfig: Full experiment configuration
- load_config: Load from YAML or JSON file
- Validation and schema documentation

Example YAML config:

    name: insurance_chatbot_eval
    description: Evaluate insurance chatbot variants

    dataset: golden_set.jsonl

    agent: mypackage.agents.insurance_bot

    variants:
      - name: gpt4
        config:
          model: gpt-4
          temperature: 0.0
      - name: gpt35
        config:
          model: gpt-3.5-turbo
          temperature: 0.0

    graders:
      - type: keyword
        pass_threshold: 0.6
      - type: llm_judge
        criteria: [correct, grounded_in_sources]

    repeats: 3

    output:
      format: html
      path: results/experiment.html
"""

from tracelens.config.loader import ExperimentConfig, load_config

__all__ = ["ExperimentConfig", "load_config"]
