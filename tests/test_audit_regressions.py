"""Regression tests for the end-to-end gaps recorded in AUDIT_AND_PLAN.md (F1-F5)."""
from __future__ import annotations

import argparse
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx

from memoriant_patent_core.cli import _run_search
from memoriant_patent_core.drafting.nonprovisional import NonProvisionalDrafter
from memoriant_patent_core.drafting.pct import PCTDrafter
from memoriant_patent_core.drafting.provisional import ProvisionalDrafter
from memoriant_patent_core.models.application import (
    DraftApplication,
    FilingFormat,
    Specification,
)
from memoriant_patent_core.models.patent import SearchResult, SearchStrategy
from memoriant_patent_core.pipeline import PatentPipeline, PipelineStage
from memoriant_patent_core.search.aggregator import AggregatedSearchResponse, SearchAggregator
from memoriant_patent_core.search.base import SearchQuery, SearchResponse
from memoriant_patent_core.search.semantic_scholar import SemanticScholarProvider
from memoriant_patent_core.search.serpapi import SerpAPIProvider
from memoriant_patent_core.search.uspto_odp import USPTOODPProvider


def _result() -> SearchResult:
    return SearchResult(
        patent_id="US1234567",
        title="Test Patent",
        patent_date="2020-05-01",
        provider="patentsview",
        strategy=SearchStrategy.KEYWORD,
    )


def _draft() -> DraftApplication:
    return DraftApplication(
        filing_format=FilingFormat.PROVISIONAL,
        title="Test Invention",
        specification=Specification(background="b", summary="s", detailed_description="d"),
    )


def _pipeline(drafter=None, errors: list[str] | None = None) -> PatentPipeline:
    aggregator = MagicMock()
    aggregator.search = AsyncMock(
        return_value=AggregatedSearchResponse(
            results=[], total_hits=0, provider_responses=[], duration_ms=1, errors=errors or []
        )
    )
    if drafter is None:
        drafter = MagicMock()
        drafter.draft = AsyncMock(return_value=_draft())
    return PatentPipeline(MagicMock(), aggregator, [], drafter)


# F1: CLI output formats -----------------------------------------------------


@pytest.mark.parametrize("fmt", ["table", "markdown"])
async def test_cli_search_prints_results(fmt, monkeypatch, capsys):
    monkeypatch.setenv("PATENTSVIEW_API_KEY", "test-key")
    response = SearchResponse(results=[_result()], provider="patentsview", duration_ms=1)
    args = argparse.Namespace(query="widget", max_results=5, format=fmt)
    with patch(
        "memoriant_patent_core.search.patentsview.PatentsViewProvider.search",
        AsyncMock(return_value=response),
    ):
        await _run_search(args)
    out = capsys.readouterr().out
    assert "US1234567" in out
    assert "2020-05-01" in out


# F2: synchronous providers through the aggregator ---------------------------


@pytest.mark.parametrize(
    ("provider", "payload"),
    [
        (USPTOODPProvider(), {"results": [{"patentNumber": "1", "patentTitle": "t"}]}),
        (SerpAPIProvider(api_key="k"), {"organic_results": [{"patent_id": "1", "title": "t"}]}),
        (SemanticScholarProvider(), {"data": [{"paperId": "1", "title": "t"}]}),
    ],
    ids=["uspto_odp", "serpapi", "semantic_scholar"],
)
async def test_aggregator_returns_results_from_sync_providers(provider, payload):
    with respx.mock:
        respx.route().mock(return_value=httpx.Response(200, json=payload))
        response = await SearchAggregator([provider]).search(SearchQuery(query="widget"))
    assert response.errors == []
    assert len(response.results) == 1


# F3: failed drafting must fail the pipeline ----------------------------------


@pytest.mark.parametrize("drafter_cls", [ProvisionalDrafter, NonProvisionalDrafter, PCTDrafter])
async def test_pipeline_reports_drafter_llm_failure(drafter_cls):
    llm = MagicMock()
    llm.generate = AsyncMock(side_effect=RuntimeError("LLM timed out"))
    result = await _pipeline(drafter=drafter_cls(llm)).run("A widget")
    assert result.error is not None and "LLM timed out" in result.error
    assert result.current_stage == PipelineStage.DRAFT
    assert result.export_files is None
    assert PipelineStage.COMPLETE not in result.stages_completed


# F4: missing PDF support must not discard the DOCX ---------------------------


async def test_pipeline_keeps_docx_when_pdf_support_is_missing():
    with patch(
        "memoriant_patent_core.pipeline.export_pdf",
        side_effect=ImportError("WeasyPrint system dependencies are not available."),
    ):
        result = await _pipeline().run("A widget")
    assert result.error is None
    assert result.current_stage == PipelineStage.COMPLETE
    assert result.export_files["docx"].startswith(b"PK")
    assert "pdf" not in result.export_files
    assert any("PDF" in w for w in result.warnings)


# F5: search provider errors must be visible ----------------------------------


async def test_pipeline_surfaces_search_provider_errors():
    pipeline = _pipeline(errors=["patentsview: 403 Invalid API key or access forbidden"])
    with patch("memoriant_patent_core.pipeline.export_pdf", return_value=b"%PDF"):
        result = await pipeline.run("A widget")
    assert any("403 Invalid API key" in w for w in result.warnings)


async def test_cli_search_exits_nonzero_on_provider_error(monkeypatch, capsys):
    monkeypatch.setenv("PATENTSVIEW_API_KEY", "bad-key")
    response = SearchResponse(
        results=[], provider="patentsview", duration_ms=1, error="403 Invalid API key"
    )
    args = argparse.Namespace(query="widget", max_results=5, format="json")
    search = "memoriant_patent_core.search.patentsview.PatentsViewProvider.search"
    with patch(search, AsyncMock(return_value=response)), pytest.raises(SystemExit) as exc:
        await _run_search(args)
    assert exc.value.code == 1
    assert "403 Invalid API key" in capsys.readouterr().out
