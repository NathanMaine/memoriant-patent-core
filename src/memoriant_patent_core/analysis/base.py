"""Shared types for all analysis modules.

Every analysis module returns an AnalysisResult built from AnalysisFinding
instances and is implemented as a concrete AnalysisModule subclass.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from enum import StrEnum

from pydantic import BaseModel

from memoriant_patent_core.models.patent import Claim, SearchResult


class AnalysisSeverity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class AnalysisStatus(StrEnum):
    CLEAR = "clear"
    CAUTION = "caution"
    CONFLICT = "conflict"
    NOT_CHECKED = "not_checked"  # nothing was examined; not a clearance


class AnalysisFinding(BaseModel):
    """A single finding produced by an analysis module."""

    prior_art_id: str | None = None
    description: str
    severity: AnalysisSeverity
    suggestion: str
    statute: str  # e.g., "35 USC 102", "MPEP 608"


class AnalysisResult(BaseModel):
    """The aggregated output of one analysis module run."""

    module: str  # e.g., "novelty", "obviousness", "claims"
    status: AnalysisStatus
    findings: list[AnalysisFinding]
    recommendation: str


class AnalysisModule(ABC):
    """Abstract base class all concrete analysis modules must implement."""

    module_name: str
    # True if the module can only examine a drafted application.
    requires_draft: bool = False

    @abstractmethod
    async def analyze(
        self,
        invention_description: str,
        search_results: list[SearchResult],
        claims: list[Claim] | None = None,
        specification: str | None = None,
    ) -> AnalysisResult: ...


def not_checked(module: str, reason: str) -> AnalysisResult:
    """Result for a check that had nothing to examine."""
    return AnalysisResult(
        module=module,
        status=AnalysisStatus.NOT_CHECKED,
        findings=[],
        recommendation=f"Not checked: {reason}. This is not a clearance.",
    )


def parse_fields(text: str) -> dict[str, str]:
    """Parse ``KEY: value`` lines, tolerating markdown around keys and values."""
    fields: dict[str, str] = {}
    for line in text.splitlines():
        if ":" in line:
            key, _, value = line.partition(":")
            key = key.strip(" \t*_#>`-.0123456789)").upper()
            fields[key] = value.strip().strip("*_`").strip()
    return fields


# One level, not followed by an alternative such as "low|medium" or "low to high".
_SEVERITY_RE = re.compile(
    r"(low|medium|high)\b(?![\s*_-]*(?:[|/]|to\b|or\b|and\b|medium\b|high\b))"
)


def read_severity(fields: dict[str, str]) -> str:
    """Read the SEVERITY verdict.

    A missing or ambiguous verdict is ``medium`` (caution): it must never clear.
    """
    value = fields.get("SEVERITY", "").strip("*_`[]<>. ").lower()
    match = _SEVERITY_RE.match(value)
    return match.group(1) if match else "medium"
