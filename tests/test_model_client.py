import json
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

from tracelens.runtime.model_client import (
    MockModelClient,
    OpenAIClient,
    _estimate_cost,
    create_client,
)


def test_mock_client_is_deterministic():
    client = MockModelClient()

    first = client.complete("What is the deductible?")
    second = client.complete("What is the deductible?")

    assert first == second


def test_mock_client_scales_tokens_with_prompt_length():
    client = MockModelClient()

    short = client.complete("hi")
    long = client.complete("a " * 200)

    assert long.tokens_in > short.tokens_in
    assert long.cost > short.cost
    assert long.latency_ms > short.latency_ms


def test_mock_client_never_returns_zero_tokens():
    client = MockModelClient()

    response = client.complete("")

    assert response.tokens_in >= 1
    assert response.tokens_out >= 1


def test_mock_client_output_labeled_as_mock():
    """Mock outputs should be clearly labeled to distinguish from real responses."""
    client = MockModelClient()

    response = client.complete("Test prompt")

    assert response.is_mock is True
    assert "[MOCK:" in response.text
    assert response.model == "mock"


def test_estimate_cost_known_models():
    """Cost estimation should work for known models."""
    # GPT-4o-mini pricing: $0.15/M input, $0.60/M output
    cost = _estimate_cost("gpt-4o-mini", 1000, 500)
    expected = (1000 * 0.15 + 500 * 0.60) / 1_000_000
    assert abs(cost - expected) < 1e-10


def test_estimate_cost_unknown_model_uses_default():
    """Unknown models should use a conservative default."""
    cost = _estimate_cost("unknown-model-xyz", 1000, 500)
    # Default: $5/M input, $15/M output
    expected = (1000 * 5.0 + 500 * 15.0) / 1_000_000
    assert abs(cost - expected) < 1e-10


def test_create_client_mock_mode():
    """create_client with use_mock=True should return MockModelClient."""
    client = create_client(use_mock=True)
    assert isinstance(client, MockModelClient)


def test_create_client_openai_mode():
    """create_client without use_mock should return OpenAIClient."""
    client = create_client(model="gpt-4o-mini", api_key="test-key")
    assert isinstance(client, OpenAIClient)


def test_openai_client_caching():
    """Test that OpenAIClient caches responses to disk."""
    with tempfile.TemporaryDirectory() as cache_dir:
        # Create a fake HTTP server to simulate OpenAI API
        class FakeHandler(BaseHTTPRequestHandler):
            call_count = 0

            def do_POST(self):
                FakeHandler.call_count += 1
                content_length = int(self.headers["Content-Length"])
                self.rfile.read(content_length)  # Read and discard

                response = {
                    "choices": [{"message": {"content": "Test response"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    "model": "test-model",
                }
                body = json.dumps(response).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", len(body))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                pass  # Suppress logging

        # Start fake server
        server = HTTPServer(("127.0.0.1", 0), FakeHandler)
        port = server.server_address[1]
        thread = Thread(target=server.handle_request)
        thread.start()

        # Create client and make first request
        client = OpenAIClient(
            model="test",
            base_url=f"http://127.0.0.1:{port}/v1",
            api_key="test",
            cache_dir=cache_dir,
        )

        first_response = client.complete("Test prompt")
        thread.join()

        assert first_response.text == "Test response"
        assert first_response.is_cached is False
        assert FakeHandler.call_count == 1

        # Verify cache file was created
        cache_files = list(Path(cache_dir).glob("*.json"))
        assert len(cache_files) == 1

        # Second request should use cache (no server call)
        second_response = client.complete("Test prompt")

        assert second_response.text == "Test response"
        assert second_response.is_cached is True
        assert FakeHandler.call_count == 1  # Still 1, no new call


def test_openai_client_cache_key_varies_by_prompt():
    """Different prompts should produce different cache keys."""
    with tempfile.TemporaryDirectory() as cache_dir:
        client = OpenAIClient(cache_dir=cache_dir)
        key1 = client._cache_key("prompt one")
        key2 = client._cache_key("prompt two")
        assert key1 != key2


def test_openai_client_cache_key_varies_by_config():
    """Same prompt with different config should produce different cache keys."""
    with tempfile.TemporaryDirectory() as cache_dir:
        client1 = OpenAIClient(model="gpt-4", cache_dir=cache_dir)
        client2 = OpenAIClient(model="gpt-3.5-turbo", cache_dir=cache_dir)
        key1 = client1._cache_key("test prompt")
        key2 = client2._cache_key("test prompt")
        assert key1 != key2
