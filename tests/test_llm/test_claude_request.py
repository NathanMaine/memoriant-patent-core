"""Requests must fit the installed SDK and current Claude models.

The other tests mock ``messages.create`` loosely, so an argument the SDK no
longer accepts goes unnoticed. These bind each call to the real signature.
"""
import inspect

import pytest
from anthropic.types import Message, TextBlock, ThinkingBlock, Usage

from memoriant_patent_core.llm.base import LLMCallError
from memoriant_patent_core.llm.claude import ClaudeProvider


def _provider(*blocks):
    provider = ClaudeProvider(api_key="test-key")
    signature = inspect.signature(provider._client.messages.create)
    sent = {}

    async def create(**kwargs):
        signature.bind(**kwargs)
        sent.update(kwargs)
        return Message.model_construct(
            model=provider.model, content=list(blocks), usage=Usage(input_tokens=1, output_tokens=2)
        )

    provider._client.messages.create = create
    return provider, sent


def _text(text):
    return TextBlock.model_construct(type="text", text=text)


def _thinking():
    return ThinkingBlock.model_construct(type="thinking", thinking="reasoning", signature="s")


@pytest.mark.asyncio
async def test_generate_sends_only_supported_arguments():
    provider, sent = _provider(_text("Draft"))
    assert (await provider.generate("p", system="s", temperature=0.0)).content == "Draft"
    assert "temperature" not in sent


@pytest.mark.asyncio
async def test_generate_skips_leading_thinking_block():
    provider, _ = _provider(_thinking(), _text("Draft"))
    assert (await provider.generate("p")).content == "Draft"


@pytest.mark.asyncio
async def test_generate_fails_when_the_reply_has_no_text():
    provider, _ = _provider()
    with pytest.raises(LLMCallError, match="no text"):
        await provider.generate("p")


@pytest.mark.asyncio
async def test_generate_with_thinking_uses_adaptive_thinking():
    provider, sent = _provider(_thinking(), _text("Draft"))
    result = await provider.generate_with_thinking("p")
    assert (result.content, result.thinking) == ("Draft", "reasoning")
    assert sent["thinking"] == {"type": "adaptive"}
    assert "temperature" not in sent
