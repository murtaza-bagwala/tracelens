"""Tests for the bring-your-own-agent system."""

import pytest

from tracelens.agents import AgentAdapter, AgentResult, MockAgent, variant
from tracelens.agents.adapter import (
    clear_registry,
    get_agent,
    list_agents,
    register_agent,
)


@pytest.fixture(autouse=True)
def reset_registry():
    """Clear and reset the registry before each test."""
    clear_registry()
    # Re-register the mock agents
    from tracelens.agents import mock_agent  # noqa: F401

    yield
    clear_registry()


def test_variant_decorator_registers_agent():
    @variant("test_agent")
    def my_agent(question, config=None):
        return AgentResult(answer="Test answer")

    assert "test_agent" in list_agents()
    assert get_agent("test_agent") is my_agent


def test_variant_decorator_raises_on_duplicate():
    @variant("unique_agent")
    def agent1(question, config=None):
        return AgentResult(answer="1")

    with pytest.raises(ValueError, match="already registered"):

        @variant("unique_agent")
        def agent2(question, config=None):
            return AgentResult(answer="2")


def test_get_agent_raises_on_unknown():
    with pytest.raises(KeyError, match="No agent registered"):
        get_agent("nonexistent_agent")


def test_register_agent_programmatic():
    def my_func(question, config=None):
        return AgentResult(answer="Programmatic")

    register_agent("programmatic", my_func)
    assert get_agent("programmatic") is my_func


def test_agent_result_dataclass():
    result = AgentResult(
        answer="Test",
        sources=["doc1.txt"],
        usage={"tokens_in": 100, "cost": 0.01},
        metadata={"key": "value"},
    )

    assert result.answer == "Test"
    assert result.sources == ["doc1.txt"]
    assert result.usage["tokens_in"] == 100
    assert result.metadata["key"] == "value"


def test_mock_agent_basic():
    agent = MockAgent()
    result = agent("What is the deductible?")

    assert "[MOCK" in result.answer
    assert result.usage is not None
    assert result.usage.get("tokens_in", 0) > 0


def test_mock_agent_pass_rate():
    agent = MockAgent(pass_rate=1.0)
    result = agent("Test question?", {"pass_rate": 1.0})

    # With pass_rate=1.0, should generate a "passing" answer
    assert "don't have enough information" not in result.answer


def test_mock_agent_sources():
    agent_with = MockAgent(include_sources=True)
    agent_without = MockAgent(include_sources=False)

    result_with = agent_with("Question?")
    result_without = agent_without("Question?")

    assert result_with.sources is not None
    assert len(result_with.sources) > 0
    assert result_without.sources is None


def test_agent_adapter_runs_agent():
    @variant("adapter_test")
    def test_agent(question, config=None):
        return AgentResult(answer=f"Answer to: {question}")

    adapter = AgentAdapter(agent_name="adapter_test")
    result = adapter.run("Test question")

    assert "Test question" in result.answer
    assert result.usage is not None
    assert "latency_ms" in result.usage


def test_agent_adapter_handles_errors():
    @variant("error_agent")
    def error_agent(question, config=None):
        raise ValueError("Test error")

    adapter = AgentAdapter(agent_name="error_agent")
    result = adapter.run("Will error")

    assert "[ERROR:" in result.answer
    assert result.usage.get("error") is True
    assert result.metadata["error_type"] == "ValueError"


def test_agent_adapter_passes_config():
    @variant("config_agent")
    def config_agent(question, config=None):
        model = (config or {}).get("model", "default")
        return AgentResult(answer=f"Using model: {model}")

    adapter = AgentAdapter(agent_name="config_agent", config={"model": "gpt-4"})
    result = adapter.run("Question")

    assert "gpt-4" in result.answer


def test_agent_adapter_from_config():
    @variant("from_config_agent")
    def from_config_agent(question, config=None):
        return AgentResult(answer="From config")

    adapter = AgentAdapter.from_config(
        {
            "agent": "from_config_agent",
            "config": {"key": "value"},
        }
    )

    assert adapter.agent_name == "from_config_agent"
    assert adapter.config == {"key": "value"}


def test_registered_mock_agents():
    """Test that mock agents are pre-registered."""
    import importlib

    # Clear and reload to get fresh mock agents
    clear_registry()
    import tracelens.agents.mock_agent as mock_module

    importlib.reload(mock_module)

    agents = list_agents()
    assert "mock" in agents
    assert "mock_always_pass" in agents
    assert "mock_always_fail" in agents


def test_mock_agent_via_registry():
    import importlib

    clear_registry()
    import tracelens.agents.mock_agent as mock_module

    importlib.reload(mock_module)

    agent_func = get_agent("mock")
    result = agent_func("Test question?")

    assert isinstance(result, AgentResult)
    assert "[MOCK" in result.answer
