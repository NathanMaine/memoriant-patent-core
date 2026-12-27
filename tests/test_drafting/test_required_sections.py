"""A reply without the parts a draft needs is a failed call, not an empty draft."""
from unittest.mock import AsyncMock, MagicMock

import pytest

from memoriant_patent_core.drafting.nonprovisional import NonProvisionalDrafter
from memoriant_patent_core.drafting.pct import PCTDrafter
from memoriant_patent_core.drafting.provisional import ProvisionalDrafter
from memoriant_patent_core.llm.base import LLMCallError, LLMProvider, LLMResponse

DRAFTERS = [ProvisionalDrafter, NonProvisionalDrafter, PCTDrafter]


def _replying(text):
    provider = MagicMock(spec=LLMProvider)
    provider.generate = AsyncMock(return_value=LLMResponse(content=text, model="m", tokens_used=1))
    return provider


@pytest.mark.parametrize("reply", [
    "I'm sorry, I can't help with drafting patent applications.",
    "Sure! Your widget sounds useful. Here are some thoughts.",
], ids=["refusal", "free-form"])
@pytest.mark.parametrize("drafter", DRAFTERS, ids=lambda cls: cls.__name__)
async def test_reply_without_required_sections_raises(drafter, reply):
    with pytest.raises(LLMCallError, match="missing required sections"):
        await drafter(_replying(reply)).draft("A widget.", [])


SECTIONS = ["ABSTRACT", "BACKGROUND", "SUMMARY", "DETAILED_DESCRIPTION"]


@pytest.mark.parametrize("separator", [" ", "\n"], ids=["same-line", "next-line"])
@pytest.mark.parametrize("drafter", DRAFTERS, ids=lambda cls: cls.__name__)
async def test_section_text_is_kept_wherever_it_starts(drafter, separator):
    body = "".join(f"{name}:{separator}Text of {name.lower()}.\n" for name in SECTIONS)
    reply = "TITLE: Widget\n" + body + "CLAIM 1 (independent):\nA widget comprising a gear.\n"
    draft = await drafter(_replying(reply)).draft("A widget.", [])
    assert draft.title == "Widget"
    assert draft.specification.detailed_description == "Text of detailed_description."
    assert draft.specification.background == "Text of background."


DECORATED = {
    "bold": "**{}:**",
    "bold-colon-outside": "**{}**:",
    "markdown-heading": "## {}",
    "space-instead-of-underscore": "**{}:**",
}


@pytest.mark.parametrize("style", DECORATED)
@pytest.mark.parametrize("drafter", DRAFTERS, ids=lambda cls: cls.__name__)
async def test_markdown_headings_are_read(drafter, style):
    def head(name):
        if style == "space-instead-of-underscore":
            name = name.replace("_", " ")
        return DECORATED[style].format(name)

    reply = "\n\n".join(
        [f"{head('TITLE')} Widget"]
        + [f"{head(name)}\nText of {name.lower()}." for name in SECTIONS]
        + [f"{head('CLAIM 1 (independent)')}\nA widget comprising a gear."]
    )
    draft = await drafter(_replying(reply)).draft("A widget.", [])
    assert draft.title == "Widget"
    assert draft.specification.detailed_description == "Text of detailed_description."
    assert draft.specification.summary == "Text of summary."
    assert [claim.text for claim in draft.claims] == ["A widget comprising a gear."]


async def test_body_lines_that_start_like_a_heading_are_left_alone():
    body = "Summary of the parts follows.\nThe parts cover **Background art**."
    reply = f"TITLE: Widget\nDETAILED_DESCRIPTION:\n{body}\nCLAIM 1 (independent):\nA widget."
    draft = await ProvisionalDrafter(_replying(reply)).draft("A widget.", [])
    assert draft.specification.detailed_description == body
