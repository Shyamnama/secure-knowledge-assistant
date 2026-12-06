"""Thin wrapper around the official Anthropic SDK for structured (Pydantic) outputs.

Why not langchain-anthropic: its `with_structured_output` forces `tool_choice`, which Claude
Opus 5.5 rejects with HTTP 400. `messages.parse(output_format=...)` uses structured outputs instead.
"""

from __future__ import annotations

import logging
import threading
from typing import Protocol, TypeVar

import anthropic
from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMUnavailable(RuntimeError):
    """The model could not be reached or failed. Not related to document content."""


class StructuredLLM(Protocol):
    def structured(self, *, system: str, user: str, schema: type[T], effort: str) -> T | None: ...


class ClaudeLLM:
    def __init__(self, model: str, max_tokens: int = 4000, client: anthropic.Anthropic | None = None):
        self.model = model
        self.max_tokens = max_tokens
        self.client = client or anthropic.Anthropic()
        self._lock = threading.Lock()
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}

    def structured(self, *, system: str, user: str, schema: type[T], effort: str) -> T | None:
        """Return the parsed object, or None if the model declined or ran out of tokens."""
        try:
            resp = self.client.beta.messages.parse(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_format=schema,
                output_config={"effort": effort},
                # Server-side fallback: if a safety classifier declines, the API retries on a fallback model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except ValidationError:
            # parse() validates eagerly: a refusal or a max_tokens cut-off leaves partial JSON. Treat as declined.
            log.warning("LLM output did not match %s (refusal or truncation)", schema.__name__)
            return None
        except anthropic.APIStatusError as exc:  # HTTP errors: the API's message says why (billing, limits, ...)
            log.error("LLM call failed: %s %s: %s", exc.status_code, type(exc).__name__, str(exc.message)[:300])
            raise LLMUnavailable(type(exc).__name__) from exc
        except anthropic.AnthropicError as exc:  # timeouts, connection failures
            log.error("LLM call failed: %s", type(exc).__name__)
            raise LLMUnavailable(type(exc).__name__) from exc
        except TypeError as exc:
            # The SDK raises TypeError when no credentials can be resolved (e.g. ANTHROPIC_API_KEY unset).
            if "authentication" not in str(exc).lower():
                raise
            log.error("LLM credentials missing: set ANTHROPIC_API_KEY")
            raise LLMUnavailable("missing_credentials") from exc

        with self._lock:
            self.usage["calls"] += 1
            self.usage["input_tokens"] += getattr(resp.usage, "input_tokens", 0) or 0
            self.usage["output_tokens"] += getattr(resp.usage, "output_tokens", 0) or 0

        if resp.stop_reason in ("refusal", "max_tokens"):
            log.warning("LLM stop_reason=%s for %s", resp.stop_reason, schema.__name__)
            return None
        return resp.parsed_output
