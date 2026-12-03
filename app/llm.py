"""Single entry point for every LLM call (analysis, director, graders, coach).

Uses the Anthropic SDK with structured outputs so every agent returns a validated Pydantic object.
If no credentials are configured (or AVE_LLM=mock) callers fall back to deterministic heuristics,
which keeps the whole pipeline runnable and testable offline.
"""
from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from . import config

log = logging.getLogger("ave.llm")
T = TypeVar("T", bound=BaseModel)

_client = None


class LLMUnavailable(RuntimeError):
    pass


def _get_client():
    global _client
    if not config.llm_enabled():
        raise LLMUnavailable("No Anthropic credentials configured (set ANTHROPIC_API_KEY) or AVE_LLM=mock")
    if _client is None:
        import anthropic

        _client = anthropic.Anthropic()
    return _client


def image_block(path: str | Path) -> dict:
    data = base64.standard_b64encode(Path(path).read_bytes()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}


def structured(system: str, content: list[dict] | str, schema: type[T], *, effort: str | None = None,
               max_tokens: int = 16000) -> T:
    """Call Claude and return a validated `schema` instance."""
    import anthropic

    client = _get_client()
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    try:
        resp = client.beta.messages.parse(
            model=config.LLM_MODEL,
            max_tokens=max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": content}],
            output_config={"effort": effort or config.LLM_EFFORT},
            output_format=schema,
            # If a safety classifier declines, the API retries on a fallback model inside the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.RateLimitError as e:
        raise LLMUnavailable(f"rate limited after retries: {e}") from e
    except anthropic.AuthenticationError as e:
        raise LLMUnavailable(f"bad credentials: {e}") from e
    except anthropic.APIStatusError as e:
        raise RuntimeError(f"Claude API error {e.status_code}: {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise LLMUnavailable(f"cannot reach Claude API: {e}") from e

    if resp.stop_reason == "refusal":
        raise RuntimeError(f"model declined the request: {getattr(resp.stop_details, 'explanation', '')}")
    if resp.stop_reason == "max_tokens":
        raise RuntimeError("model output was truncated (max_tokens)")
    if resp.parsed_output is None:
        raise RuntimeError("model returned no structured output")
    return resp.parsed_output
