# Contributing to TraceLens

Thank you for considering contributing to TraceLens! This document outlines how to contribute effectively.

## Development Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/tracelens.git
   cd tracelens
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -e ".[dev]"
   ```

3. Run tests to verify setup:
   ```bash
   pytest
   ```

## Code Style

We follow standard Python conventions:

- **Formatting**: Code should pass `ruff format`
- **Linting**: Code should pass `ruff check`
- **Type hints**: All public functions should have type annotations
- **Docstrings**: Public modules, classes, and functions need docstrings

Run the linter:
```bash
ruff check .
ruff format --check .
```

## Testing

- All new features should include tests
- Run the full test suite before submitting: `pytest`
- Aim for good coverage of edge cases
- Tests should not require network access or API keys (use mock clients)

## Pull Request Process

1. **Fork the repository** and create a feature branch
2. **Write tests** for your changes
3. **Run all tests** to ensure nothing is broken
4. **Update documentation** if needed
5. **Submit a PR** with a clear description of changes

### PR Guidelines

- Keep PRs focused on a single change
- Write clear commit messages
- Reference any related issues
- Be responsive to review feedback

## Reporting Issues

When reporting a bug, please include:

1. Python version
2. Operating system
3. Minimal code to reproduce
4. Expected vs actual behavior
5. Full error message/traceback

## Feature Requests

We welcome feature requests! Please include:

1. Use case description
2. Proposed API (if applicable)
3. Any alternatives you've considered

## Code of Conduct

Please read and follow our [Code of Conduct](CODE_OF_CONDUCT.md).

## Questions?

Feel free to open a discussion or issue if you have questions about contributing.
