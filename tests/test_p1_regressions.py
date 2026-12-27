"""Second-pass P1 regressions: unreadable verdicts, unchecked analyses,
default SQLite path, and README examples."""
from __future__ import annotations

import asyncio
import re
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from memoriant_patent_core.analysis.claims import ClaimsAnalyzer
from memoriant_patent_core.analysis.eligibility import EligibilityAnalyzer
from memoriant_patent_core.analysis.formalities import FormalitiesAnalyzer
from memoriant_patent_core.analysis.novelty import NoveltyAnalyzer
from memoriant_patent_core.analysis.obviousness import ObviousnessAnalyzer
from memoriant_patent_core.analysis.prior_art import PriorArtAnalyzer
from memoriant_patent_core.analysis.specification import SpecificationAnalyzer
from memoriant_patent_core.drafting.provisional import ProvisionalDrafter
from memoriant_patent_core.llm.base import LLMResponse
from memoriant_patent_core.models.patent import Claim, SearchResult
from memoriant_patent_core.pipeline import PatentPipeline
from memoriant_patent_core.search.base import SearchResponse
from memoriant_patent_core.storage.sqlite import SQLiteStorage

ALL = [PriorArtAnalyzer, NoveltyAnalyzer, ObviousnessAnalyzer, EligibilityAnalyzer,
       ClaimsAnalyzer, SpecificationAnalyzer]
CLAIM = Claim(number=1, type="independent", text="A widget comprising a gear.")
REF = SearchResult(patent_id="US1", title="Gear", abstract="A gear.",
                   provider="fake", strategy="keyword")

DRAFT = """TITLE: Geared Widget
ABSTRACT: A widget with a gear.
BACKGROUND: Widgets exist.
SUMMARY: A geared widget.
DETAILED_DESCRIPTION: The widget has a gear.
EMBODIMENT 1:
Title: Basic
Description: One gear.
CLAIM 1 (independent):
A widget comprising a gear.
"""


def llm(text: str) -> MagicMock:
    mock = MagicMock()
    mock.generate = AsyncMock(return_value=LLMResponse(content=text, model="m", tokens_used=1))
    return mock


def status_for(cls, reply: str) -> str:
    result = asyncio.run(cls(llm(reply)).analyze("a widget", [REF], [CLAIM], "spec text"))
    return result.status.value


@pytest.mark.parametrize("cls", ALL)
@pytest.mark.parametrize("reply,expected", [
    ("**SEVERITY:** high", "conflict"),
    ("- Severity: **High**", "conflict"),
    ("I cannot assess this.", "caution"),
    ("SEVERITY: severe", "caution"),
    ("SEVERITY: low to high", "caution"),
    ("SEVERITY: <low|medium|high>", "caution"),
    ("SEVERITY: low - no overlap", "clear"),
])
def test_verdict_parsing(cls, reply, expected):
    assert status_for(cls, reply) == expected


@pytest.mark.parametrize("cls", ALL)
def test_nothing_to_examine_is_not_clear(cls):
    result = asyncio.run(cls(llm("SEVERITY: low")).analyze("a widget", []))
    assert result.status.value == "not_checked"


def make_pipeline(analysis_reply: str, results=(REF,)):
    analyzer_llm = llm(analysis_reply)
    aggregator = MagicMock()
    aggregator.search = AsyncMock(return_value=MagicMock(results=list(results), errors=[]))
    modules = [cls(analyzer_llm) for cls in ALL] + [FormalitiesAnalyzer()]
    return PatentPipeline(
        llm_provider=analyzer_llm, search_aggregator=aggregator,
        analysis_modules=modules, drafter=ProvisionalDrafter(llm(DRAFT)),
    ), analyzer_llm


def test_review_checks_the_drafted_claims():
    pipeline, _ = make_pipeline("SEVERITY: low")
    result = asyncio.run(pipeline.run("a widget"))
    assert result.error is None and result.current_stage == "complete"
    statuses = {a.module: a.status.value for a in result.analysis_results}
    assert len(result.analysis_results) == 7
    for name in ("novelty", "obviousness", "eligibility", "claims", "specification"):
        assert statuses[name] == "clear", name
    assert next(a for a in result.analysis_results if a.module == "claims").findings
    assert statuses["formalities"] != "not_checked"


def test_review_reports_conflict_in_draft():
    pipeline, _ = make_pipeline("SEVERITY: high", results=())
    result = asyncio.run(pipeline.run("a widget"))
    assert not result.gate_blocked
    assert any("Review found CONFLICT" in w for w in result.warnings)
    assert any("Not checked" in w and "novelty" in w for w in result.warnings)


def test_supplied_claims_are_gated_before_drafting():
    pipeline, _ = make_pipeline("SEVERITY: high")
    result = asyncio.run(pipeline.run("a widget", claims=[CLAIM]))
    assert result.gate_blocked
    assert result.draft_application is None
    statuses = {a.module: a.status.value for a in result.analysis_results}
    assert statuses["novelty"] == "conflict"
    assert statuses["formalities"] == "not_checked"


def test_default_sqlite_path_is_expanded_and_created(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    async def go():
        storage = SQLiteStorage("~/.memoriant-patent/data.db")
        await storage.initialize()
        await storage.close()

    asyncio.run(go())
    assert (tmp_path / ".memoriant-patent" / "data.db").is_file()


README = Path(__file__).resolve().parents[1] / "README.md"
BLOCKS = re.findall(r"```python\n(.*?)```", README.read_text(), re.DOTALL)


def test_readme_python_examples_run_in_order(tmp_path, monkeypatch):
    """Run every README example, with model and search calls faked."""
    from memoriant_patent_core.drafting import nonprovisional, pct, provisional
    from memoriant_patent_core.llm.claude import ClaudeProvider
    from memoriant_patent_core.llm.openai_compat import OpenAICompatProvider
    from memoriant_patent_core.search.patentsview import PatentsViewProvider

    drafter_prompts = {m._SYSTEM_PROMPT for m in (nonprovisional, pct, provisional)}

    async def generate(self, prompt, system=None, max_tokens=4096, temperature=0.0):
        text = DRAFT if system in drafter_prompts else "SEVERITY: low"
        return LLMResponse(content=text, model="m", tokens_used=1)

    def search(self, query):
        return SearchResponse(results=[REF], provider="patentsview", duration_ms=0)

    monkeypatch.setattr(ClaudeProvider, "generate", generate)
    monkeypatch.setattr(OpenAICompatProvider, "generate", generate)
    monkeypatch.setattr(PatentsViewProvider, "search", search)
    monkeypatch.setenv("PATENTSVIEW_API_KEY", "test")
    monkeypatch.chdir(tmp_path)

    namespace: dict = {"__name__": "__main__"}
    assert BLOCKS
    for block in BLOCKS:
        exec(compile(block, "README.md", "exec"), namespace)  # noqa: S102
