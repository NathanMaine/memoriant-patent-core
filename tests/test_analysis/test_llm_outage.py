"""A model that cannot be called must never be reported as a finding about the invention."""

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from memoriant_patent_core.analysis.claims import ClaimsAnalyzer
from memoriant_patent_core.analysis.eligibility import EligibilityAnalyzer
from memoriant_patent_core.analysis.novelty import NoveltyAnalyzer
from memoriant_patent_core.analysis.obviousness import ObviousnessAnalyzer
from memoriant_patent_core.analysis.prior_art import PriorArtAnalyzer
from memoriant_patent_core.analysis.quality_score import PatentQualityScorer
from memoriant_patent_core.analysis.specification import SpecificationAnalyzer
from memoriant_patent_core.drafting.nonprovisional import NonProvisionalDrafter
from memoriant_patent_core.drafting.pct import PCTDrafter
from memoriant_patent_core.drafting.provisional import ProvisionalDrafter
from memoriant_patent_core.llm.openai_compat import OpenAICompatProvider
from memoriant_patent_core.models.application import DraftApplication, FilingFormat, Specification
from memoriant_patent_core.models.patent import Claim, SearchResult, SearchStrategy

CLAIMS = [Claim(number=1, type="independent", text="A method comprising: step A; step B.")]
REFERENCES = [SearchResult(patent_id="US1", title="Reference", abstract="A method.",
                           provider="client", strategy=SearchStrategy.KEYWORD)]
ANALYZERS = [ClaimsAnalyzer, EligibilityAnalyzer, NoveltyAnalyzer, ObviousnessAnalyzer,
             PriorArtAnalyzer, SpecificationAnalyzer]


def _unreachable():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    provider = OpenAICompatProvider(base_url=f"http://127.0.0.1:{port}/v1")
    provider._client.max_retries = 0
    return provider


@pytest.mark.parametrize("analyzer", ANALYZERS, ids=lambda cls: cls.__name__)
async def test_outage_is_raised_not_scored(analyzer):
    with pytest.raises(RuntimeError, match="LLM_BASE_URL"):
        await analyzer(_unreachable()).analyze(
            "A widget.", REFERENCES, claims=CLAIMS, specification="A spec.")


async def test_outage_is_not_a_quality_score():
    draft = DraftApplication(
        filing_format=FilingFormat.PROVISIONAL, title="T", abstract="A.",
        specification=Specification(background="B", summary="S", detailed_description="D"),
        claims=CLAIMS)
    with pytest.raises(RuntimeError, match="LLM_BASE_URL"):
        await PatentQualityScorer(_unreachable()).score_draft(draft)


async def test_empty_reply_is_an_error_not_an_answer():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({
                "id": "x", "object": "chat.completion", "created": 0, "model": "m",
                "choices": [{"index": 0, "finish_reason": "length",
                             "message": {"role": "assistant", "content": ""}}],
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        provider = OpenAICompatProvider(base_url=f"http://127.0.0.1:{server.server_port}/v1")
        with pytest.raises(RuntimeError, match="empty"):
            await provider.generate("hello")
    finally:
        server.shutdown()
        server.server_close()


async def test_claude_api_errors_are_raised_not_scored():
    import anthropic
    import httpx

    from memoriant_patent_core.llm.claude import ClaudeProvider

    provider = ClaudeProvider(api_key="fake")

    async def fail(**kwargs):
        raise anthropic.APIConnectionError(request=httpx.Request("POST", "http://localhost"))

    provider._client.messages.create = fail
    with pytest.raises(RuntimeError, match="Claude"):
        await NoveltyAnalyzer(provider).analyze("A widget.", REFERENCES, claims=CLAIMS)


def _pipeline(analyzer):
    from unittest.mock import AsyncMock, MagicMock

    from memoriant_patent_core.pipeline import PatentPipeline
    from memoriant_patent_core.search.aggregator import AggregatedSearchResponse

    aggregator = MagicMock()
    aggregator.search = AsyncMock(return_value=AggregatedSearchResponse(
        results=REFERENCES, total_hits=1, provider_responses=[], duration_ms=1, errors=[]))
    drafter = MagicMock()
    drafter.draft = AsyncMock(return_value=DraftApplication(
        filing_format=FilingFormat.PROVISIONAL, title="T", abstract="A.",
        specification=Specification(background="B", summary="S", detailed_description="D"),
        claims=CLAIMS))
    return PatentPipeline(llm_provider=MagicMock(), search_aggregator=aggregator,
                          analysis_modules=[analyzer], drafter=drafter)


async def test_pipeline_reports_outage_as_an_error_not_a_blocked_gate():
    result = await _pipeline(PriorArtAnalyzer(_unreachable())).run("A widget.")
    assert "LLM_BASE_URL" in (result.error or "")
    assert not result.gate_blocked


async def test_pipeline_keeps_the_draft_when_the_review_cannot_call_the_model(monkeypatch):
    monkeypatch.setattr("memoriant_patent_core.pipeline.export_docx", lambda draft: b"docx")
    monkeypatch.setattr("memoriant_patent_core.pipeline.export_pdf", lambda draft: b"pdf")
    result = await _pipeline(NoveltyAnalyzer(_unreachable())).run("A widget.")
    assert result.error is None
    assert result.export_files["docx"] == b"docx"
    assert any("LLM_BASE_URL" in warning for warning in result.warnings)
    assert not any("CONFLICT" in warning for warning in result.warnings)


def _serve(status, content_type, body):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _completion(content):
    return json.dumps({
        "id": "x", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": content}}],
    }).encode()


async def _ask(status, content_type, body):
    server = _serve(status, content_type, body)
    try:
        url = f"http://127.0.0.1:{server.server_port}/v1"
        return await OpenAICompatProvider(base_url=url).generate("hello")
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("content_type,body", [
    ("application/json", b'{"error": "model not loaded"}'),
    ("application/json", b'{"choices": []}'),
    ("application/json", b"not json"),
    ("text/html", b"<html>proxy login</html>"),
    ("application/json", _completion("  \n ")),
    ("application/json", _completion("<think>hmm</think>\n")),
    ("application/json", _completion("<think>cut off before the answer")),
], ids=["error-body", "no-choices", "bad-json", "html", "blank", "thought-only", "cut-off-thought"])
async def test_a_reply_without_an_answer_is_a_failed_call(content_type, body):
    with pytest.raises(RuntimeError, match="LLM_BASE_URL"):
        await _ask(200, content_type, body)


async def test_leading_thinking_is_not_part_of_the_answer():
    reply = await _ask(200, "application/json", _completion("<think>SEVERITY: high</think>\nSEVERITY: low"))
    assert reply.content.strip() == "SEVERITY: low"


async def test_password_in_the_server_address_is_not_repeated_in_errors():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    provider = OpenAICompatProvider(base_url=f"http://someone:hunter2@127.0.0.1:{port}/v1")
    provider._client.max_retries = 0
    with pytest.raises(RuntimeError) as err:
        await provider.generate("hello")
    assert "hunter2" not in str(err.value)
    assert f"127.0.0.1:{port}/v1" in str(err.value)


@pytest.mark.parametrize("drafter", [ProvisionalDrafter, NonProvisionalDrafter, PCTDrafter],
                         ids=lambda cls: cls.__name__)
async def test_drafter_raises_instead_of_writing_a_placeholder(drafter):
    with pytest.raises(RuntimeError, match="LLM_BASE_URL"):
        await drafter(_unreachable()).draft("A widget.", [])
