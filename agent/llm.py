"""
LLM client for the Sales Research Agent.

Wraps LangChain's ChatOllama (Qwen3 32B served locally via Ollama) and
exposes a single async helper, ``call_llm``, that supports both free-text
and structured JSON output modes.
"""

from __future__ import annotations

import os
from typing import Any

from langchain_ollama import ChatOllama

# ---------------------------------------------------------------------------
# Module-level client
# ---------------------------------------------------------------------------

_OLLAMA_BASE_URL: str = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
_MODEL_NAME: str = "qwen3:8b"

_llm = ChatOllama(
    model=_MODEL_NAME,
    base_url=_OLLAMA_BASE_URL,
    keep_alive="30m",
)


# ---------------------------------------------------------------------------
# Public helper
# ---------------------------------------------------------------------------


async def call_llm(
    prompt: str,
    schema: type | None = None,
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> str | Any:
    """Call the Qwen3 32B model with the given prompt.

    Parameters
    ----------
    prompt:
        The user/system prompt to send to the model.
    schema:
        An optional Pydantic model class (or any type accepted by
        ``ChatOllama.with_structured_output``).  When provided the LLM is
        invoked in structured JSON-output mode and the parsed object is
        returned.  When ``None`` the raw text content is returned as a
        ``str``.

    Returns
    -------
    str | Any
        A plain string when ``schema`` is ``None``; otherwise the structured
        object produced by ``with_structured_output``.

    Raises
    ------
    RuntimeError
        Re-raised from any underlying LangChain / Ollama exception with a
        descriptive message so callers can surface it to the user.
    """
    try:
        llm = _llm
        kwargs: dict[str, Any] = {}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["num_predict"] = max_tokens
        if kwargs:
            llm = llm.bind(**kwargs)
        if schema is None:
            response = await llm.ainvoke(prompt)
            return response.content
        else:
            structured_llm = llm.with_structured_output(schema)
            return await structured_llm.ainvoke(prompt)
    except Exception as exc:
        raise RuntimeError(
            f"LLM call failed (model={_MODEL_NAME}, schema={schema}): {exc}"
        ) from exc
