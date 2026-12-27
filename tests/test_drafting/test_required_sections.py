"""A reply without the parts a draft needs is a failed call, not an empty draft."""
import time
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


def _reply(description, claim="CLAIM 1 (independent):\nA widget.", title="TITLE: Widget", extra=""):
    return f"{title}\nDETAILED_DESCRIPTION:\n{description}\n{extra}{claim}\n"


@pytest.mark.parametrize("line", [
    "**Claim 1** is supported by this gear.",
    "**Embodiment 1** uses steel.",
    "## Abstraction Layer",
    "**Titled** ports are used.",
    "## Summary tables follow",
])
async def test_decorated_body_lines_do_not_cut_the_description(line):
    body = f"The gear turns.\n{line}\nThe spring returns it."
    draft = await ProvisionalDrafter(_replying(_reply(body))).draft("A widget.", [])
    assert draft.title == "Widget"
    assert draft.specification.detailed_description == body
    assert draft.abstract is None


@pytest.mark.parametrize("heading", [
    "## Detailed Description of the Invention",
    "**Detailed Description of the Preferred Embodiments:**",
])
async def test_long_form_headings_are_read(heading):
    reply = f"TITLE: Widget\n{heading}\nThe gear turns.\nCLAIM 1 (independent):\nA widget.\n"
    draft = await ProvisionalDrafter(_replying(reply)).draft("A widget.", [])
    assert draft.specification.detailed_description == "The gear turns."


@pytest.mark.parametrize("claim", [
    "CLAIM 1 (independent): A widget comprising a gear.",
    "**CLAIM 1 (independent):** A widget comprising a gear.",
    "**CLAIM 1** (independent):\nA widget comprising a gear.",
])
@pytest.mark.parametrize("drafter", DRAFTERS, ids=lambda cls: cls.__name__)
async def test_claims_are_read_wherever_their_text_starts(drafter, claim):
    draft = await drafter(_replying(_reply("The gear turns.", claim=claim))).draft("A widget.", [])
    assert [c.text for c in draft.claims] == ["A widget comprising a gear."]


@pytest.mark.parametrize("drafter", DRAFTERS, ids=lambda cls: cls.__name__)
async def test_windows_line_endings(drafter):
    reply = "TITLE: Widget\r\nDETAILED_DESCRIPTION\r\nThe gear turns.\r\nCLAIM 1 (independent):\r\nA widget.\r\n"
    draft = await drafter(_replying(reply)).draft("A widget.", [])
    assert draft.specification.detailed_description == "The gear turns."


@pytest.mark.parametrize("drafter", DRAFTERS, ids=lambda cls: cls.__name__)
async def test_bold_around_the_whole_title_line(drafter):
    draft = await drafter(_replying(_reply("The gear turns.", title="**TITLE: Widget**"))).draft("A widget.", [])
    assert draft.title == "Widget"


@pytest.mark.parametrize("drafter", DRAFTERS, ids=lambda cls: cls.__name__)
async def test_an_empty_title_is_not_filled_with_the_next_heading(drafter):
    reply = "TITLE:\nABSTRACT:\nShort.\nDETAILED_DESCRIPTION:\nThe gear turns.\nCLAIM 1 (independent):\nA widget.\n"
    with pytest.raises(LLMCallError, match="title"):
        await drafter(_replying(reply)).draft("A widget.", [])


@pytest.mark.parametrize("block", [
    "EMBODIMENT 1:\nTitle: Spring cleat\nDescription: A spring.",
    "EMBODIMENT 1: Spring cleat\nDescription:\nA spring.",
    "**EMBODIMENT 1:** Title: Spring cleat\nDescription: A spring.",
    "**EMBODIMENT 1: Spring cleat**\n\n**Description:** A spring.",
])
@pytest.mark.parametrize("drafter", DRAFTERS, ids=lambda cls: cls.__name__)
async def test_embodiments_are_not_silently_dropped(drafter, block):
    draft = await drafter(_replying(_reply("The gear turns.", extra=block + "\n"))).draft("A widget.", [])
    assert [(e.title, e.description) for e in draft.specification.embodiments] == [("Spring cleat", "A spring.")]


@pytest.mark.parametrize("line", ["#" + " " * 100_000 + "x", "**" + " " * 100_000 + "x", "#" * 100_000 + "x",
    "EMBODIMENT 1:" + " " * 100_000 + "x"])
async def test_long_junk_lines_parse_quickly(line):
    reply = _reply(f"The gear turns.\n{line}")
    started = time.perf_counter()
    await ProvisionalDrafter(_replying(reply)).draft("A widget.", [])
    assert time.perf_counter() - started < 2


@pytest.mark.parametrize("drafter", DRAFTERS, ids=lambda cls: cls.__name__)
async def test_a_wrapped_line_naming_a_claim_does_not_cut_the_claim(drafter):
    claim = (
        "CLAIM 1 (independent):\nA widget.\n"
        "CLAIM 2 (dependent on 1):\nThe widget of\nclaim 1, wherein the gear is steel."
    )
    draft = await drafter(_replying(_reply("The gear turns.", claim=claim))).draft("A widget.", [])
    assert [c.text for c in draft.claims] == [
        "A widget.",
        "The widget of\nclaim 1, wherein the gear is steel.",
    ]


@pytest.mark.parametrize("drafter", DRAFTERS, ids=lambda cls: cls.__name__)
async def test_a_title_only_embodiment_does_not_swallow_the_next_block(drafter):
    blocks = "EMBODIMENT 1: Spring cleat\nEMBODIMENT 2: Rope cleat\nDescription: A rope.\n"
    draft = await drafter(_replying(_reply("The gear turns.", extra=blocks))).draft("A widget.", [])
    assert [(e.title, e.description) for e in draft.specification.embodiments] == [
        ("Spring cleat", ""),
        ("Rope cleat", "A rope."),
    ]


@pytest.mark.parametrize("block", [
    "CLAIM 2:\nThe widget of claim 1, further comprising a spring.",
    "CLAIM 2 (dependent on 1)\nThe widget of claim 1, further comprising a spring.",
    "CLAIM 2 - (dependent on 1):\nThe widget of claim 1, further comprising a spring.",
    "EMBODIMENT 1 - Steel\nA steel version.",
    "EMBODIMENT 1 (Steel):\nA steel version.",
    "EMBODIMENT 1\nTitle: Steel\nDescription: A steel version.",
    "**EMBODIMENT 1 - Steel**\nA steel version.",
])
@pytest.mark.parametrize("drafter", DRAFTERS, ids=lambda cls: cls.__name__)
async def test_a_header_that_cannot_be_read_fails_the_draft(drafter, block):
    claim = "CLAIM 1 (independent):\nA widget."
    if block.startswith("CLAIM"):
        claim, extra = f"{claim}\n{block}", ""
    else:
        extra = block + "\n"
    reply = _reply("The gear turns.", claim=claim, extra=extra)
    with pytest.raises(LLMCallError, match="Could not read every"):
        await drafter(_replying(reply)).draft("A widget.", [])


@pytest.mark.parametrize("marker", ["- ", "1. ", "* "])
@pytest.mark.parametrize("drafter", DRAFTERS, ids=lambda cls: cls.__name__)
async def test_claims_written_as_a_list_are_read(drafter, marker):
    claim = f"{marker}CLAIM 1 (independent):\nA widget.\n{marker}CLAIM 2 (dependent on 1):\nThe widget of claim 1."
    draft = await drafter(_replying(_reply("The gear turns.", claim=claim))).draft("A widget.", [])
    assert [c.text for c in draft.claims] == ["A widget.", "The widget of claim 1."]


@pytest.mark.parametrize("tail", [
    "EMBODIMENT 1: A steel version with two springs.",
    "EMBODIMENT 1: Title:" + " " * 100_000,
], ids=["last-line", "trailing-spaces"])
async def test_an_embodiment_on_the_last_line_is_kept_and_read_quickly(tail):
    reply = f"TITLE: Widget\nDETAILED_DESCRIPTION:\nThe gear turns.\n{tail}"
    started = time.perf_counter()
    if "steel" in tail:
        draft = await ProvisionalDrafter(_replying(reply)).draft("A widget.", [])
        assert [e.title for e in draft.specification.embodiments] == ["A steel version with two springs."]
    else:  # a header with nothing after it fails the draft
        with pytest.raises(LLMCallError, match="Could not read every embodiment"):
            await ProvisionalDrafter(_replying(reply)).draft("A widget.", [])
    assert time.perf_counter() - started < 2
