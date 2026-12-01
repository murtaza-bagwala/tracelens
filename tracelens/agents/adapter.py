"""Agent adapter system for bring-your-own-agent evaluation.

The @variant decorator registers agent implementations that can be used
in experiments. Each agent is a function that takes a question and optional
config, and returns an AgentResult.
"""

from __future__ import annotations

import importlib
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, TypeVar

# Registry of registered agent variants
_AGENT_REGISTRY: dict[str, Callable] = {}


@dataclass(frozen=True)
class AgentResult:
    """Result from running an agent on a single question.

    Attributes:
        answer: The agent's response text
        sources: Optional list of sources/documents the agent cited
        usage: Optional usage metrics (tokens_in, tokens_out, cost, latency_ms)
        metadata: Optional additional metadata
    """

    answer: str
    sources: Optional[list[str]] = None
    usage: Optional[dict[str, float]] = None
    metadata: Optional[dict[str, Any]] = None


AgentFunc = Callable[[str, Optional[dict[str, Any]]], AgentResult]
F = TypeVar("F", bound=AgentFunc)


def variant(name: str) -> Callable[[F], F]:
    """Decorator to register an agent variant.

    Usage:

        @variant("my_agent")
        def my_agent(question: str, config: dict | None = None) -> AgentResult:
            # Implementation here
            return AgentResult(answer="Response")

    Args:
        name: Unique name for this agent variant

    Returns:
        Decorator that registers the function
    """
    def decorator(func: F) -> F:
        if name in _AGENT_REGISTRY:
            raise ValueError(f"Agent variant '{name}' is already registered")
        _AGENT_REGISTRY[name] = func
        return func
    return decorator


def get_agent(name: str) -> Callable:
    """Get a registered agent by name.

    Args:
        name: Name of the registered agent

    Returns:
        The agent function

    Raises:
        KeyError: If no agent is registered with that name
    """
    if name not in _AGENT_REGISTRY:
        raise KeyError(f"No agent registered with name '{name}'. "
                       f"Available: {list(_AGENT_REGISTRY.keys())}")
    return _AGENT_REGISTRY[name]


def list_agents() -> list[str]:
    """List all registered agent names."""
    return list(_AGENT_REGISTRY.keys())


def register_agent(name: str, func: Callable) -> None:
    """Programmatically register an agent function.

    Args:
        name: Unique name for this agent
        func: Agent function (question, config) -> AgentResult
    """
    if name in _AGENT_REGISTRY:
        raise ValueError(f"Agent variant '{name}' is already registered")
    _AGENT_REGISTRY[name] = func


def clear_registry() -> None:
    """Clear all registered agents (useful for testing)."""
    _AGENT_REGISTRY.clear()


def import_agent(import_path: str) -> Callable:
    """Import an agent from a module path.

    Args:
        import_path: Dot-separated path like 'mypackage.agents.my_agent'

    Returns:
        The agent function

    The import path should point to a module containing a @variant decorated
    function. The module is imported, which triggers registration.
    """
    parts = import_path.rsplit(".", 1)
    if len(parts) == 1:
        # Just a module name, import it
        module_path = parts[0]
        attr_name = None
    else:
        module_path, attr_name = parts

    try:
        module = importlib.import_module(module_path)
    except ImportError as e:
        raise ImportError(f"Could not import agent module '{module_path}': {e}") from e

    if attr_name:
        # Return specific attribute
        if not hasattr(module, attr_name):
            raise ImportError(f"Module '{module_path}' has no attribute '{attr_name}'")
        return getattr(module, attr_name)
    else:
        # Just importing the module registers any @variant decorated functions
        return None


@dataclass
class AgentAdapter:
    """Adapter to run a registered agent and produce evaluation-compatible output.

    Wraps the agent function to handle timing, error catching, and result
    normalization.
    """

    agent_name: str
    config: dict[str, Any] = field(default_factory=dict)
    _agent_func: Callable = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._agent_func = get_agent(self.agent_name)

    def run(self, question: str) -> AgentResult:
        """Run the agent on a question with timing.

        Args:
            question: The question/task to run

        Returns:
            AgentResult with answer and usage metrics
        """
        start = time.perf_counter()
        try:
            result = self._agent_func(question, self.config)
        except Exception as e:
            # Return error as a result
            elapsed_ms = (time.perf_counter() - start) * 1000
            return AgentResult(
                answer=f"[ERROR: {type(e).__name__}: {e}]",
                usage={"latency_ms": elapsed_ms, "error": True},
                metadata={"error_type": type(e).__name__, "error_message": str(e)},
            )

        elapsed_ms = (time.perf_counter() - start) * 1000

        # Ensure usage includes latency
        usage = dict(result.usage or {})
        if "latency_ms" not in usage:
            usage["latency_ms"] = elapsed_ms

        return AgentResult(
            answer=result.answer,
            sources=result.sources,
            usage=usage,
            metadata=result.metadata,
        )

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "AgentAdapter":
        """Create adapter from experiment config.

        Args:
            config: Dict with 'agent' (name or import path) and optional 'config'

        Returns:
            Configured AgentAdapter
        """
        agent_name = config.get("agent", "")
        agent_config = config.get("config", {})

        # Try to import if it looks like a path
        if "." in agent_name:
            import_agent(agent_name)
            # After import, the agent should be registered
            # Extract the actual agent name from the path
            agent_name = agent_name.rsplit(".", 1)[-1]

        return cls(agent_name=agent_name, config=agent_config)
