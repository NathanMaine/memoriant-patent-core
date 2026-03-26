"""Memoriant Patent Core — AI-powered patent workflow library."""

__version__ = "0.1.0"

from .pipeline import PatentPipeline, PipelineResult, PipelineStage
from .models.patent import Patent, Claim, SearchResult, SearchStrategy
from .models.application import DraftApplication, FilingFormat, Specification
from .models.config import UserConfig
from .llm.base import LLMProvider, LLMResponse
from .llm.claude import ClaudeProvider
from .llm.openai_compat import OpenAICompatProvider
from .search.aggregator import SearchAggregator
from .search.base import SearchQuery, SearchResponse
from .drafting.provisional import ProvisionalDrafter
from .drafting.nonprovisional import NonProvisionalDrafter
from .drafting.pct import PCTDrafter
from .export.docx_export import export_docx
from .export.pdf_export import export_pdf

__all__ = [
    "PatentPipeline", "PipelineResult", "PipelineStage",
    "Patent", "Claim", "SearchResult", "SearchStrategy",
    "DraftApplication", "FilingFormat", "Specification",
    "UserConfig", "LLMProvider", "LLMResponse",
    "ClaudeProvider", "OpenAICompatProvider",
    "SearchAggregator", "SearchQuery", "SearchResponse",
    "ProvisionalDrafter", "NonProvisionalDrafter", "PCTDrafter",
    "export_docx", "export_pdf",
]
