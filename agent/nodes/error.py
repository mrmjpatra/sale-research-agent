"""
Error node for the Sales Research Agent LangGraph pipeline.

Formats the error message stored in ``state.error`` into a user-friendly
response and suggests a retry.  This node is the terminal node for the
LLM-failure branch of the state graph.

Requirements: 9.3
"""

from __future__ import annotations

import logging

from agent.models import AgentState

logger = logging.getLogger(__name__)

# Generic fallback message when no specific error is recorded in state
_GENERIC_ERROR = (
    "An unexpected error occurred during research. "
    "Please retry your query."
)

# Mapping of known error substrings to friendlier explanations
_ERROR_HINTS: list[tuple[str, str]] = [
    (
        "LLM call failed",
        "The language model could not generate a response. "
        "This may be a temporary issue with the local Ollama service.",
    ),
    (
        "Connection refused",
        "Could not connect to the Ollama service. "
        "Please ensure Ollama is running and accessible.",
    ),
    (
        "timeout",
        "The request timed out. "
        "The research pipeline took longer than expected.",
    ),
    (
        "rate limit",
        "A search API rate limit was reached. "
        "Please wait a moment before retrying.",
    ),
    (
        "API key",
        "An API key appears to be missing or invalid. "
        "Please check your environment configuration.",
    ),
]


def _build_user_message(error: str | None, company: str | None) -> str:
    """Compose a user-facing error message with a retry suggestion.

    Parameters
    ----------
    error:
        The raw error string from ``state.error``, or ``None``.
    company:
        The company name from the active session, or ``None``.

    Returns
    -------
    str
        A formatted, plain-English error message.
    """
    base_error = error or _GENERIC_ERROR

    # Look for a known error pattern to provide a more helpful hint
    hint = ""
    for pattern, explanation in _ERROR_HINTS:
        if pattern.lower() in base_error.lower():
            hint = explanation
            break

    company_clause = f" while researching **{company}**" if company else ""

    lines: list[str] = [
        f"⚠️ An error occurred{company_clause}.",
        "",
    ]

    if hint:
        lines.append(f"**What happened:** {hint}")
        lines.append("")
        lines.append(f"**Technical detail:** {base_error}")
    else:
        lines.append(f"**Error:** {base_error}")

    lines += [
        "",
        "**What to do:** Please retry your query. "
        "If the problem persists, check that all required services "
        "(Ollama, search APIs) are running and properly configured.",
    ]

    return "\n".join(lines)


async def error_node(state: AgentState) -> dict:
    """Format the error state into a user-friendly message and suggest a retry.

    Reads ``state.error`` (set by nodes such as ``generate_node`` on LLM
    failure), composes a plain-English message with a retry suggestion, and
    returns it as ``sales_brief`` so the chat interface can render it.

    Parameters
    ----------
    state:
        The current ``AgentState``.

    Returns
    -------
    dict
        Partial state update with keys:
        - ``sales_brief``      — the formatted error message for the user.
        - ``status_messages``  — full updated list (existing + new messages).
    """
    messages: list[str] = list(state.status_messages)

    company = state.active_company or (
        state.company_profile.name if state.company_profile else None
    )

    logger.error(
        "error_node: handling pipeline error for company=%r: %s",
        company,
        state.error,
    )

    error_status_msg = (
        f"Research failed: {state.error}"
        if state.error
        else "Research failed due to an unexpected error."
    )
    messages.append(error_status_msg)

    user_message = _build_user_message(state.error, company)

    return {
        "sales_brief": user_message,
        "status_messages": messages,
    }
