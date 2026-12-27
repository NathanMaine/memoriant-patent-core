"""Abstract base interface for patent application drafters.

All concrete drafters must subclass Drafter and implement the draft() method.
"""
from __future__ import annotations

import re

from abc import ABC, abstractmethod

import structlog

from memoriant_patent_core.llm.base import LLMCallError, LLMProvider
from memoriant_patent_core.models.application import DraftApplication
from memoriant_patent_core.models.patent import SearchResult

logger = structlog.get_logger(__name__)


class Drafter(ABC):
    """Abstract base class for all patent application drafters.

    Subclasses receive an LLMProvider at construction time and must implement
    the draft() method to produce a DraftApplication from an invention description.
    """

    def __init__(self, llm_provider: LLMProvider) -> None:
        self.llm_provider = llm_provider

    @abstractmethod
    async def draft(
        self,
        invention_description: str,
        prior_art_results: list[SearchResult] | None = None,
        preferences: dict | None = None,
    ) -> DraftApplication:
        """Generate a DraftApplication from an invention description.

        Args:
            invention_description: Free-text description of the invention.
            prior_art_results: Optional list of prior art search results to
                               inform claim differentiation and specification.
            preferences: Optional dict of user/workflow preferences (e.g.
                         claim_breadth, num_embodiments).

        Returns:
            A DraftApplication populated with the drafter's output.
        """

    def _build_prior_art_context(self, results: list[SearchResult] | None) -> str:
        """Summarize prior art search results for inclusion in an LLM prompt.

        Args:
            results: A list of SearchResult objects or None.

        Returns:
            A formatted string summarising the prior art, or an empty string
            if no results are provided.
        """
        if not results:
            return ""

        log = logger.bind(num_prior_art=len(results))
        log.debug("drafter.prior_art_context.building")

        lines: list[str] = ["PRIOR ART REFERENCES:"]
        for i, sr in enumerate(results, start=1):
            lines.append(f"\n[{i}] Patent ID: {sr.patent_id}")
            lines.append(f"    Title: {sr.title}")
            if sr.abstract:
                lines.append(f"    Abstract: {sr.abstract}")
            if sr.relevance_score is not None:
                lines.append(f"    Relevance score: {sr.relevance_score:.2f}")
            if sr.relevance_notes:
                lines.append(f"    Notes: {sr.relevance_notes}")

        context = "\n".join(lines)
        log.debug("drafter.prior_art_context.built", length=len(context))
        return context


def require_sections(parsed: dict, *names: str) -> None:
    """Reject a model reply that lacks sections a draft cannot do without.

    A refusal or a free-form answer must not become a draft.
    """
    missing = [name for name in names if not parsed[name] or parsed[name] == "Untitled Invention"]
    if missing:
        raise LLMCallError(
            f"The model's reply is missing required sections: {', '.join(missing)}. "
            "Try again, or use a larger model."
        )


_HEADING = (
    r"(TITLE|ABSTRACT|BACKGROUND|SUMMARY|DETAILED[ _]DESCRIPTION|EMBODIMENT[ \t]+\d+"
    r"|CLAIM[ \t]+\d+(?:(?:[ \t]*\*\*)?[ \t]*\([^)\n]*\))?)"
)
# A heading starts with "#" or "**" and is followed by nothing or a colon (the
# title may share its line). Sentences that merely start with these words stay.
_MARKDOWN_HEADING = re.compile(
    rf"^[ \t]*(?:#+[ \t]*(?:\*\*[ \t]*)?|\*\*[ \t]*){_HEADING}"
    r"(?:[ \t]+of[ \t]+(?:the[ \t]+)?(?:invention|disclosure|preferred embodiments?))?"
    r"(?:(?<=TITLE)\b|(?=[ \t]*(?:\*\*[ \t]*)?(?::|$)))"
    r"[ \t]*:?[ \t]*(?:\*\*)?[ \t]*:?",
    re.MULTILINE | re.IGNORECASE,
)

# An empty "TITLE:" must not take the next heading as its text.
TITLE_PATTERN = re.compile(
    r"^TITLE[ \t]*:\s*(?!(?:ABSTRACT|BACKGROUND|SUMMARY|DETAILED_DESCRIPTION)[ \t]*(?::|$))(.+)$",
    re.MULTILINE | re.IGNORECASE,
)

# "(" or ":" must follow the number, so a wrapped line such as "claim 1, wherein"
# does not end the claim it belongs to.
# A claim may be written as a list item.
_BULLET = r"(?:(?:[-*>]|\d+[.)])[ \t]+)?"
_NEXT_CLAIM = rf"^[ \t]*{_BULLET}CLAIM\s+\d+[ \t]*[(:]"
CLAIM_PATTERN = re.compile(
    rf"^[ \t]*{_BULLET}CLAIM\s+(\d+)[ \t]*\(([^)\n]+)\)[ \t]*:\s*(.*?)(?={_NEXT_CLAIM}|\Z)",
    re.MULTILINE | re.DOTALL | re.IGNORECASE,
)


# Blank lines, leaving the indentation of the next line alone.
_BLANK_LINES = r"(?:[ \t]*\n)*"


def _label(name: str) -> str:
    """An optional "Name:" label, plain or bold, whose text may start a line later."""
    return (
        rf"(?:(?:\*\*)?{name}(?:[ \t]*\*\*)?[ \t]*:(?:[ \t]*\*\*)?[ \t]*"
        rf"(?:\n{_BLANK_LINES})?)?"
    )


# The title shares the header's line, or sits below it behind a "Title:" label.
EMBODIMENT_PATTERN = re.compile(
    r"^[ \t]*EMBODIMENT\s+\d+[ \t]*:[ \t]*(?![ \t])"
    rf"(?:\n{_BLANK_LINES}[ \t]*(?=(?:\*\*)?Title\b))?"
    rf"{_label('Title')}([^\n]*)(?:\n|\Z){_BLANK_LINES}(?:[ \t]*(?=(?:\*\*)?Description\b))?{_label('Description')}"
    rf"(.*?)(?=^[ \t]*EMBODIMENT\s+\d+[ \t]*:|{_NEXT_CLAIM}|\Z)",
    re.MULTILINE | re.DOTALL | re.IGNORECASE,
)


def require_all_read(reply: str, claims: list, embodiments: list) -> None:
    """Reject a reply holding a numbered claim or embodiment that was not read.

    Dropping one silently would put an incomplete application in front of the user.
    """
    text = plain_headings(reply)
    for name, lead, found in (("claim", _BULLET, claims), ("embodiment", "", embodiments)):
        header = rf"^[ \t]*(?:[#*]+[ \t]*)?{lead}{name}\s+\d+[ \t]*(?:[(:\[\-\u2013\u2014]|$)"
        if len(re.findall(header, text, re.MULTILINE | re.IGNORECASE)) > len(found):
            raise LLMCallError(
                f"Could not read every {name} in the model's reply. Try again, or use a larger model."
            )


def plain_headings(text: str) -> str:
    """Turn headings such as ``**DETAILED_DESCRIPTION:**`` into the plain form.

    Small local models often decorate the headings they were asked to copy.
    """
    return _MARKDOWN_HEADING.sub(
        lambda m: re.sub(r"(?i)detailed description", "DETAILED_DESCRIPTION", m[1].replace("**", "")) + ":",
        text.replace("\r\n", "\n"),
    )
