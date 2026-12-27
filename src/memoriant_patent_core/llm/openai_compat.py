from __future__ import annotations
import os
import re
from urllib.parse import urlsplit, urlunsplit
from openai import AsyncOpenAI
import structlog
from memoriant_patent_core.llm.base import LLMCallError, LLMProvider, LLMResponse

logger = structlog.get_logger(__name__)

# Reasoning models put their working first; it is not the answer.
_LEADING_THOUGHT = re.compile(r"\A\s*<think>.*?(?:</think>|\Z)", re.DOTALL)


def without_password(url: str | None) -> str | None:
    """*url* without any user name or password, for messages and API responses."""
    if not url:
        return url
    parts = urlsplit(url)
    return urlunsplit(parts._replace(netloc=parts.netloc.rsplit("@", 1)[-1]))


class OpenAICompatProvider(LLMProvider):
    provider_name = "openai_compat"

    def __init__(self, api_key: str | None = None, base_url: str | None = None, model: str | None = None, **kwargs):
        # Arguments win, then LLM_* variables. The default is Ollama on this machine.
        self.base_url = base_url or os.environ.get("LLM_BASE_URL") or "http://localhost:11434/v1"
        self.model = model or os.environ.get("LLM_MODEL") or "llama3.1:8b"
        key = api_key or os.environ.get("LLM_API_KEY") or "not-needed"
        self._client = AsyncOpenAI(api_key=key, base_url=self.base_url)

    async def generate(self, prompt: str, system: str | None = None, max_tokens: int = 4096, temperature: float = 0.0) -> LLMResponse:
        logger.info("llm.generate", provider="openai_compat", model=self.model, prompt_length=len(prompt))
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        try:
            response = await self._client.chat.completions.create(model=self.model, messages=messages, max_tokens=max_tokens, temperature=temperature)
            if not getattr(response, "choices", None):
                raise ValueError("the reply had no choices.")
            choice = response.choices[0]
            answer = _LEADING_THOUGHT.sub("", choice.message.content or "")
            if not answer.strip():
                raise ValueError(f"the reply was empty (finish_reason: {choice.finish_reason}).")
            tokens = response.usage.total_tokens if response.usage else 0
            result = LLMResponse(content=answer, model=response.model or self.model, tokens_used=tokens)
            logger.info("llm.generate.complete", provider="openai_compat", tokens_used=result.tokens_used)
            return result
        except Exception as e:
            # Whatever went wrong, there is no answer, so no caller may treat this as one.
            logger.error("llm.generate.failed", provider="openai_compat", error=str(e))
            raise LLMCallError(
                f"No usable answer from the LLM server at {without_password(self.base_url)} "
                f"(model '{self.model}'): {e} Start the server, or check LLM_BASE_URL and LLM_MODEL."
            ) from e

    async def generate_with_thinking(self, prompt: str, system: str | None = None, max_tokens: int = 16000, thinking_budget: int = 10000) -> LLMResponse:
        return await self.generate(prompt, system, max_tokens, temperature=0.0)
