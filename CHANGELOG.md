# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Golden Dataset Features**: New JSONL format for versioned datasets with manifest, health checks, duplicate detection
- **OpenAI-Compatible Model Client**: HTTP client using stdlib urllib with disk caching for reproducible reruns
- **Grading System**: Multiple graders (exact match, keyword, rule-based, LLM-as-judge) with configurable criteria
- **@variant Decorator**: Bring-your-own-agent system for evaluating custom agent implementations  
- **YAML/JSON Config**: Experiment configuration supporting both formats (YAML requires PyYAML)
- **Statistical Analysis**: Wilson score intervals, bootstrap CIs, Pareto ranking, cost-per-success metrics
- **MIT License**: Added LICENSE file (Murtaza Bagwala)
- **GitHub Actions CI**: Automated testing on Python 3.10-3.13 with ruff linting
- **Contributing Guidelines**: CONTRIBUTING.md and CODE_OF_CONDUCT.md (Contributor Covenant)

### Changed
- **Reflection Node**: No longer leaks reference answer keywords to retry prompts (honest evaluation)
- **Repeated Step Analyzer**: Now distinguishes configured retries from runaway loops using attempt markers
- **Mock Output Labels**: MockModelClient outputs clearly labeled as "[MOCK]" to prevent confusion

### Fixed
- Keyword leak in reflection that allowed trivial "cheating" by agents
- False positives in repeated-step detection for intentional retry configurations

## [0.1.0] - Initial Release

### Added
- Core trace analysis engine
- Batch analysis and comparison
- Loop runtime with mock model client
- CLI commands: analyze, compare, experiment
- Text and JSON output formatters
- Detector modules: retrieval, bottlenecks, cost, token usage, failures
- Example datasets and loop configurations

[Unreleased]: https://github.com/your-username/tracelens/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/your-username/tracelens/releases/tag/v0.1.0
