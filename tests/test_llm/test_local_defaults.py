"""The default language model is a local server, configured through LLM_* variables."""

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from memoriant_patent_core.llm.openai_compat import OpenAICompatProvider
from memoriant_patent_core.models.config import UserConfig

VARIABLES = ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "OPENAI_API_KEY", "OPENAI_BASE_URL")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)


def test_user_config_defaults_to_local_models():
    cfg = UserConfig()
    assert (cfg.llm.provider, cfg.llm.model) == ("ollama", "llama3.1:8b")
    assert (cfg.embedding.provider, cfg.embedding.model, cfg.embedding.dimensions) == (
        "ollama", "nomic-embed-text", 768)


def test_provider_defaults_to_local_ollama():
    provider = OpenAICompatProvider()
    assert provider.model == "llama3.1:8b"
    assert str(provider._client.base_url) == "http://localhost:11434/v1/"
    assert provider._client.api_key == "not-needed"


def test_provider_reads_llm_variables_and_arguments_win(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:1234/v1")
    monkeypatch.setenv("LLM_MODEL", "from-env")
    monkeypatch.setenv("LLM_API_KEY", "env-key")
    provider = OpenAICompatProvider()
    assert (provider.model, provider._client.api_key) == ("from-env", "env-key")
    assert str(provider._client.base_url) == "http://localhost:1234/v1/"
    explicit = OpenAICompatProvider(base_url="http://localhost:8000/v1", model="m", api_key="k")
    assert (explicit.model, explicit._client.api_key) == ("m", "k")
    assert str(explicit._client.base_url) == "http://localhost:8000/v1/"


async def test_unreachable_server_names_url_and_variable():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    provider = OpenAICompatProvider(base_url=f"http://127.0.0.1:{port}/v1")
    provider._client.max_retries = 0
    with pytest.raises(RuntimeError) as err:
        await provider.generate("hello")
    assert f"http://127.0.0.1:{port}/v1" in str(err.value)
    assert "LLM_BASE_URL" in str(err.value)


async def test_missing_model_names_the_model_variable():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": {"message": "model 'nope' not found"}}).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        provider = OpenAICompatProvider(
            base_url=f"http://127.0.0.1:{server.server_port}/v1", model="nope")
        with pytest.raises(RuntimeError) as err:
            await provider.generate("hello")
    finally:
        server.shutdown()
    assert "not found" in str(err.value)
    assert "LLM_MODEL" in str(err.value)
