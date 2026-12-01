"""Pluggable LLM backend for loop nodes.

Provides:
- MockModelClient: Deterministic stand-in for testing (zero-dependency)
- OpenAIClient: OpenAI-compatible HTTP client with disk caching (stdlib only)

The MockModelClient is for fast, reproducible testing. Its outputs are clearly
labeled as "[MOCK]" to prevent confusion with real model outputs.

The OpenAIClient works with OpenAI, LiteLLM gateways, Ollama, OpenRouter, and
any OpenAI-compatible API. It uses stdlib urllib (no extra dependencies) and
includes disk-based response caching for reproducible reruns.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol


@dataclass(frozen=True)
class ModelResponse:
    """Result of one model call."""

    text: str
    tokens_in: int
    tokens_out: int
    cost: float
    latency_ms: float
    # Metadata about the source (mock vs real, model name, cached)
    model: str = ""
    is_mock: bool = False
    is_cached: bool = False


class ModelClient(Protocol):
    def complete(self, prompt: str) -> ModelResponse: ...


class MockModelClient:
    """Deterministic stand-in for a real model call: pure arithmetic over
    the prompt length, no `time.sleep`, no randomness. The same prompt
    always produces the same response, so loop execution is reproducible.

    Outputs are clearly labeled as "[MOCK]" to distinguish from real model outputs.
    """

    def __init__(
        self,
        cost_per_token: float = 2e-6,
        base_latency_ms: float = 50.0,
        ms_per_output_token: float = 2.0,
    ) -> None:
        self.cost_per_token = cost_per_token
        self.base_latency_ms = base_latency_ms
        self.ms_per_output_token = ms_per_output_token

    def complete(self, prompt: str) -> ModelResponse:
        tokens_in = max(1, len(prompt) // 4)
        tokens_out = max(1, tokens_in // 2)
        cost = (tokens_in + tokens_out) * self.cost_per_token
        latency_ms = self.base_latency_ms + tokens_out * self.ms_per_output_token

        return ModelResponse(
            text=f"[MOCK:{len(prompt)}]",
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost=cost,
            latency_ms=latency_ms,
            model="mock",
            is_mock=True,
            is_cached=False,
        )


# Default pricing per 1M tokens (input, output) for common models
# Models are sorted by specificity (longer names first) for correct matching
_MODEL_PRICING: list[tuple[str, float, float]] = [
    ("gpt-4o-mini", 0.15, 0.60),
    ("gpt-4-turbo", 10.00, 30.00),
    ("gpt-4o", 2.50, 10.00),
    ("gpt-4", 30.00, 60.00),
    ("gpt-3.5-turbo", 0.50, 1.50),
    ("claude-3-5-sonnet", 3.00, 15.00),
    ("claude-3-opus", 15.00, 75.00),
    ("claude-3-haiku", 0.25, 1.25),
]


def _estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    """Estimate cost based on known pricing, or use a conservative default."""
    model_key = model.lower()
    for known_model, in_price, out_price in _MODEL_PRICING:
        if known_model in model_key:
            return (tokens_in * in_price + tokens_out * out_price) / 1_000_000
    # Default conservative estimate ($5/M input, $15/M output)
    return (tokens_in * 5.0 + tokens_out * 15.0) / 1_000_000


@dataclass
class OpenAIClient:
    """OpenAI-compatible HTTP client with disk caching.

    Works with OpenAI, LiteLLM gateways, Ollama, OpenRouter, and any
    OpenAI-compatible API. Uses stdlib urllib (no external dependencies).

    Disk caching ensures reproducible reruns: the same request always returns
    the same cached response. Set cache_dir to enable caching.

    Environment variables:
    - OPENAI_API_KEY or the custom api_key_env: API key
    - OPENAI_BASE_URL or the custom base_url: Base URL for the API
    """

    model: str = "gpt-4o-mini"
    base_url: str = ""
    api_key: str = ""
    api_key_env: str = "OPENAI_API_KEY"
    base_url_env: str = "OPENAI_BASE_URL"
    cache_dir: Optional[str] = None
    temperature: float = 0.0
    max_tokens: int = 2048
    timeout_seconds: float = 60.0
    system_prompt: str = ""

    def __post_init__(self) -> None:
        # Resolve API key
        if not self.api_key:
            self.api_key = os.environ.get(self.api_key_env, "")
        # Resolve base URL
        if not self.base_url:
            self.base_url = os.environ.get(self.base_url_env, "https://api.openai.com/v1")
        # Ensure base URL doesn't have trailing slash
        self.base_url = self.base_url.rstrip("/")
        # Ensure cache directory exists
        if self.cache_dir:
            Path(self.cache_dir).mkdir(parents=True, exist_ok=True)

    def _cache_key(self, prompt: str) -> str:
        """Generate a unique cache key for the request."""
        content = json.dumps(
            {
                "model": self.model,
                "prompt": prompt,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "system_prompt": self.system_prompt,
            },
            sort_keys=True,
        )
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def _cache_path(self, cache_key: str) -> Optional[Path]:
        """Get the cache file path for a key."""
        if not self.cache_dir:
            return None
        return Path(self.cache_dir) / f"{cache_key}.json"

    def _load_from_cache(self, cache_key: str) -> Optional[ModelResponse]:
        """Try to load a cached response."""
        cache_path = self._cache_path(cache_key)
        if not cache_path or not cache_path.exists():
            return None
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return ModelResponse(
                text=data["text"],
                tokens_in=data["tokens_in"],
                tokens_out=data["tokens_out"],
                cost=data["cost"],
                latency_ms=data["latency_ms"],
                model=data.get("model", self.model),
                is_mock=False,
                is_cached=True,
            )
        except (OSError, json.JSONDecodeError, KeyError):
            return None

    def _save_to_cache(self, cache_key: str, response: ModelResponse) -> None:
        """Save a response to the cache."""
        cache_path = self._cache_path(cache_key)
        if not cache_path:
            return
        try:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "text": response.text,
                        "tokens_in": response.tokens_in,
                        "tokens_out": response.tokens_out,
                        "cost": response.cost,
                        "latency_ms": response.latency_ms,
                        "model": response.model,
                    },
                    f,
                    indent=2,
                )
        except OSError:
            pass  # Cache write failures are non-fatal

    def complete(self, prompt: str) -> ModelResponse:
        """Make a completion request to the OpenAI-compatible API."""
        cache_key = self._cache_key(prompt)

        # Try cache first
        cached = self._load_from_cache(cache_key)
        if cached is not None:
            return cached

        # Build request
        messages: list[dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})

        request_body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        headers = {
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url}/chat/completions"
        data = json.dumps(request_body).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")

        start_time = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                response_data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"API request failed ({e.code}): {error_body}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"API request failed: {e.reason}") from e

        latency_ms = (time.perf_counter() - start_time) * 1000

        # Parse response
        choice = response_data.get("choices", [{}])[0]
        text = choice.get("message", {}).get("content", "")
        usage = response_data.get("usage", {})
        tokens_in = usage.get("prompt_tokens", 0)
        tokens_out = usage.get("completion_tokens", 0)
        response_model = response_data.get("model", self.model)

        cost = _estimate_cost(response_model, tokens_in, tokens_out)

        response = ModelResponse(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost=cost,
            latency_ms=latency_ms,
            model=response_model,
            is_mock=False,
            is_cached=False,
        )

        # Cache the response
        self._save_to_cache(cache_key, response)

        return response


def create_client(
    model: str = "",
    base_url: str = "",
    api_key: str = "",
    cache_dir: Optional[str] = None,
    use_mock: bool = False,
    **kwargs: Any,
) -> ModelClient:
    """Factory function to create an appropriate model client.

    Args:
        model: Model name (e.g., "gpt-4o-mini")
        base_url: API base URL (defaults to OPENAI_BASE_URL env or OpenAI)
        api_key: API key (defaults to OPENAI_API_KEY env)
        cache_dir: Directory for disk-based response cache
        use_mock: If True, return MockModelClient regardless of other settings
        **kwargs: Additional arguments passed to OpenAIClient

    Returns:
        A ModelClient instance (MockModelClient or OpenAIClient)
    """
    if use_mock:
        return MockModelClient()

    return OpenAIClient(
        model=model or "gpt-4o-mini",
        base_url=base_url,
        api_key=api_key,
        cache_dir=cache_dir,
        **kwargs,
    )
