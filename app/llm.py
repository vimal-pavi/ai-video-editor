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


_DROP = {"default", "title", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minLength",
         "maxLength", "minItems", "maxItems", "pattern", "format", "multipleOf"}


def strict_schema(schema: type[BaseModel]) -> dict:
    """Pydantic schema -> strict JSON schema the structured-output grammar accepts.

    Every property becomes required (defaults count as "optional" params and the API caps how many a
    schema may have), objects are closed, and numeric/length constraints move into the description
    (they are re-checked by Pydantic when the answer is validated)."""
    raw = schema.model_json_schema()

    def fix(node):
        if isinstance(node, dict):
            notes = [f"{k}={node[k]}" for k in ("minimum", "maximum", "maxLength", "minItems", "maxItems") if k in node]
            if "default" in node and "description" not in node and node["default"] not in (None, "", [], {}):
                notes.append(f"typical: {node['default']}")
            out = {k: fix(v) for k, v in node.items() if k not in _DROP}
            if notes:
                out["description"] = (out.get("description", "") + " (" + ", ".join(notes) + ")").strip()
            if out.get("type") == "object" and "properties" in out:
                out["required"] = list(out["properties"].keys())
                out["additionalProperties"] = False
            return out
        if isinstance(node, list):
            return [fix(x) for x in node]
        return node

    return fix(raw)


def structured(system: str, content: list[dict] | str, schema: type[T], *, effort: str | None = None,
               max_tokens: int = 16000) -> T:
    """Call Claude and return a validated `schema` instance."""
    import anthropic

    client = _get_client()
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    try:
        with client.beta.messages.stream(
            model=config.LLM_MODEL,
            max_tokens=max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": content}],
            output_config={"effort": effort or config.LLM_EFFORT,
                           "format": {"type": "json_schema", "schema": strict_schema(schema)}},
            # If a safety classifier declines, the API retries on a fallback model inside the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        ) as stream:
            resp = stream.get_final_message()
    except anthropic.RateLimitError as e:
        raise LLMUnavailable(f"rate limited after retries: {e}") from e
    except anthropic.AuthenticationError as e:
        raise LLMUnavailable(f"bad credentials: {e}") from e
    except anthropic.BadRequestError as e:
        if "schema" in str(e).lower():  # never let a schema limit kill a project: fall back to heuristics
            raise LLMUnavailable(f"structured-output schema rejected: {e}") from e
        raise RuntimeError(f"Claude API error {e.status_code}: {e.message}") from e
    except anthropic.APIStatusError as e:
        raise RuntimeError(f"Claude API error {e.status_code}: {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise LLMUnavailable(f"cannot reach Claude API: {e}") from e

    if resp.stop_reason == "refusal":
        raise RuntimeError(f"model declined the request: {getattr(resp.stop_details, 'explanation', '')}")
    if resp.stop_reason == "max_tokens":
        raise RuntimeError("model output was truncated (max_tokens)")
    text = "".join(b.text for b in resp.content if b.type == "text")
    if not text:
        raise RuntimeError("model returned no structured output")
    usage = resp.usage
    log.info("claude %s: in=%s out=%s cache_read=%s", schema.__name__, usage.input_tokens, usage.output_tokens,
             getattr(usage, "cache_read_input_tokens", 0))
    return schema.model_validate_json(text)
