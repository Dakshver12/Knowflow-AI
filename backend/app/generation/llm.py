"""Provider-agnostic LLM wrapper.

Add a new provider by subclassing BaseLLM and registering it in get_llm().
The active provider is selected by settings.llm_provider.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from app.core.settings import settings

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# Response types
# ------------------------------------------------------------------ #

@dataclass(slots=True)
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    truncated: bool = False  # True if the model hit the output-token limit mid-answer


@dataclass(slots=True)
class LLMStreamEvent:
    """Single event emitted by BaseLLM.stream()."""

    type: Literal["token", "done"]
    text: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    truncated: bool = False


# ------------------------------------------------------------------ #
# Base class
# ------------------------------------------------------------------ #

class BaseLLM(ABC):
    """Minimal interface every provider must implement."""

    @abstractmethod
    def complete(self, system: str, user: str) -> LLMResponse:
        """Send a system + user message and return the assistant reply."""
        ...

    @abstractmethod
    def stream(self, system: str, user: str) -> Iterator[LLMStreamEvent]:
        """Stream token events followed by a final done event with token counts."""
        ...


# ------------------------------------------------------------------ #
# Anthropic provider
# ------------------------------------------------------------------ #

class AnthropicLLM(BaseLLM):
    def __init__(self) -> None:
        if not settings.anthropic_api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Add it to your .env file."
            )
        try:
            import anthropic  # type: ignore[import]
        except ImportError as e:
            raise RuntimeError(
                "anthropic package is not installed. Run: pip install anthropic"
            ) from e

        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self._model = settings.anthropic_model

    def complete(self, system: str, user: str) -> LLMResponse:
        import anthropic  # type: ignore[import]

        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=settings.llm_max_tokens,
                temperature=settings.llm_temperature,
                system=system,
                messages=[{"role": "user", "content": user}],
                timeout=settings.llm_timeout_seconds,
            )
        except anthropic.APITimeoutError as e:
            raise TimeoutError(
                f"Anthropic API timed out after {settings.llm_timeout_seconds}s"
            ) from e
        except anthropic.APIError as e:
            raise RuntimeError(f"Anthropic API error: {e}") from e

        text = response.content[0].text if response.content else ""
        return LLMResponse(
            text=text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            model=response.model,
            truncated=getattr(response, "stop_reason", None) == "max_tokens",
        )

    def stream(self, system: str, user: str) -> Iterator[LLMStreamEvent]:
        import anthropic  # type: ignore[import]

        try:
            with self._client.messages.stream(
                model=self._model,
                max_tokens=settings.llm_max_tokens,
                temperature=settings.llm_temperature,
                system=system,
                messages=[{"role": "user", "content": user}],
                timeout=settings.llm_timeout_seconds,
            ) as stream:
                for text in stream.text_stream:
                    if text:
                        yield LLMStreamEvent(type="token", text=text)
                final = stream.get_final_message()
                yield LLMStreamEvent(
                    type="done",
                    input_tokens=final.usage.input_tokens if final.usage else 0,
                    output_tokens=final.usage.output_tokens if final.usage else 0,
                    model=final.model or self._model,
                    truncated=getattr(final, "stop_reason", None) == "max_tokens",
                )
        except anthropic.APITimeoutError as e:
            raise TimeoutError(
                f"Anthropic API timed out after {settings.llm_timeout_seconds}s"
            ) from e
        except anthropic.APIError as e:
            raise RuntimeError(f"Anthropic API error: {e}") from e


# ------------------------------------------------------------------ #
# OpenAI provider
# ------------------------------------------------------------------ #

class OpenAILLM(BaseLLM):
    def __init__(self) -> None:
        if not settings.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Add it to your .env file."
            )
        try:
            from openai import OpenAI  # type: ignore[import]
        except ImportError as e:
            raise RuntimeError(
                "openai package is not installed. Run: pip install openai"
            ) from e

        from openai import OpenAI
        import httpx

        client_kwargs: dict[str, object] = {
            "api_key": settings.openai_api_key,
            "http_client": httpx.Client(timeout=settings.llm_timeout_seconds),
        }
        if settings.openai_base_url:
            client_kwargs["base_url"] = settings.openai_base_url
        self._client = OpenAI(**client_kwargs)  # type: ignore[arg-type]
        self._model = settings.openai_model

    def complete(self, system: str, user: str) -> LLMResponse:
        from openai import APITimeoutError, APIError  # type: ignore[import]

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                max_tokens=settings.llm_max_tokens,
                temperature=settings.llm_temperature,
                timeout=settings.llm_timeout_seconds,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
        except APITimeoutError as e:
            raise TimeoutError(
                f"OpenAI API timed out after {settings.llm_timeout_seconds}s"
            ) from e
        except APIError as e:
            raise RuntimeError(f"OpenAI API error: {e}") from e

        choice = response.choices[0]
        text = choice.message.content or ""
        usage = response.usage
        return LLMResponse(
            text=text,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            model=response.model,
            truncated=getattr(choice, "finish_reason", None) == "length",
        )

    def stream(self, system: str, user: str) -> Iterator[LLMStreamEvent]:
        from openai import APIError, APITimeoutError  # type: ignore[import]

        input_tokens = 0
        output_tokens = 0
        model = self._model
        truncated = False
        try:
            stream = self._client.chat.completions.create(
                model=self._model,
                max_tokens=settings.llm_max_tokens,
                temperature=settings.llm_temperature,
                timeout=settings.llm_timeout_seconds,
                stream=True,
                stream_options={"include_usage": True},
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            for chunk in stream:
                if getattr(chunk, "model", None):
                    model = chunk.model
                choices = getattr(chunk, "choices", None) or []
                if choices:
                    if getattr(choices[0], "finish_reason", None) == "length":
                        truncated = True
                    delta = getattr(choices[0], "delta", None)
                    content = getattr(delta, "content", None)
                    if content:
                        yield LLMStreamEvent(type="token", text=content)
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    input_tokens = usage.prompt_tokens or 0
                    output_tokens = usage.completion_tokens or 0
            yield LLMStreamEvent(
                type="done",
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                model=model,
                truncated=truncated,
            )
        except APITimeoutError as e:
            raise TimeoutError(
                f"OpenAI API timed out after {settings.llm_timeout_seconds}s"
            ) from e
        except APIError as e:
            raise RuntimeError(f"OpenAI API error: {e}") from e


# ------------------------------------------------------------------ #
# Factory
# ------------------------------------------------------------------ #

_llm_instance: BaseLLM | None = None


def get_llm() -> BaseLLM:
    """Return the shared LLM instance (lazy initialisation)."""
    global _llm_instance
    if _llm_instance is None:
        provider = settings.llm_provider
        if provider == "anthropic":
            _llm_instance = AnthropicLLM()
        elif provider in ("openai", "groq"):
            _llm_instance = OpenAILLM()
        else:
            raise ValueError(f"Unknown LLM provider: {provider!r}")
        logger.info("Initialised LLM provider: %s", provider)
    return _llm_instance
