"""
Chainlit chat application for the Sales Research Agent.

Accepts user text input, calls ``run_research(query, session_id)`` from the
agent graph, streams status messages to the chat as they arrive, and renders
the final Sales Brief as formatted Markdown.

Acknowledges receipt and indicates research is in progress within 3 seconds
of receiving the query (Requirement 1.3).

Requirements: 1.3, 5.1, 8.1
"""

from __future__ import annotations

import asyncio
import logging

import chainlit as cl

from agent.graph import run_research
from chat.session_manager import session_manager

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Chainlit lifecycle hooks
# ---------------------------------------------------------------------------


@cl.on_chat_start
async def on_chat_start() -> None:
    """Greet the user when a new chat session opens."""
    await cl.Message(
        content=(
            "👋 Welcome to the **Sales Research Agent**!\n\n"
            "Enter a company name or URL and I'll research it for you — "
            "gathering key facts, identifying decision-makers, assessing "
            "sales fit, and producing a concise Sales Brief.\n\n"
            "**Example queries:**\n"
            "- `Stripe`\n"
            "- `https://www.notion.so`\n"
            "- `Tell me about Smallday`"
        )
    ).send()


@cl.on_chat_end
async def on_chat_end() -> None:
    """Clean up the session when the user disconnects."""
    session_id = cl.user_session.get("id")
    if session_id:
        session_manager.remove_session(session_id)
        logger.info("on_chat_end: removed session %r", session_id)


# ---------------------------------------------------------------------------
# Main message handler
# ---------------------------------------------------------------------------


@cl.on_message
async def on_message(message: cl.Message) -> None:
    """Handle an incoming user message.

    Flow
    ----
    1. Immediately acknowledge receipt (≤ 3 s — Requirement 1.3).
    2. Stream status messages from the research pipeline as they arrive.
    3. Render the final Sales Brief as formatted Markdown.
    """
    query: str = message.content.strip()
    if not query:
        await cl.Message(content="Please enter a company name or URL.").send()
        return

    # Retrieve the Chainlit session ID (unique per browser tab / connection)
    session_id: str = cl.user_session.get("id") or "default"

    # ------------------------------------------------------------------
    # Step 1 — Acknowledge receipt immediately (Requirement 1.3)
    # ------------------------------------------------------------------
    ack_msg = cl.Message(content="🔍 Got it! Starting research…")
    await ack_msg.send()

    # ------------------------------------------------------------------
    # Step 2 — Prepare a live status message that we'll update in-place
    # ------------------------------------------------------------------
    status_msg = cl.Message(content="")
    await status_msg.send()

    status_lines: list[str] = []

    async def _update_status(new_line: str) -> None:
        """Append *new_line* to the running status display."""
        status_lines.append(new_line)
        status_msg.content = "\n".join(f"• {line}" for line in status_lines)
        await status_msg.update()

    # ------------------------------------------------------------------
    # Step 3 — Run the research pipeline and stream updates
    # ------------------------------------------------------------------
    final_brief: str | None = None
    last_item: str | None = None

    try:
        async for item in run_research(query, session_id):
            last_item = item
            # The last item yielded by run_research is the Sales Brief;
            # everything before it is a status message.
            # We detect the brief by checking whether it starts with a
            # Markdown heading or the timeout/error prefix.
            if _looks_like_brief(item):
                final_brief = item
            else:
                await _update_status(item)

    except asyncio.CancelledError:
        logger.warning("on_message: research task cancelled for session %r", session_id)
        await cl.Message(
            content="⚠️ Research was cancelled. Please try again."
        ).send()
        return
    except Exception as exc:  # noqa: BLE001
        logger.error(
            "on_message: unexpected error during research for session %r: %s",
            session_id,
            exc,
        )
        await cl.Message(
            content=(
                f"❌ An unexpected error occurred: {exc}\n\n"
                "Please try again or rephrase your query."
            )
        ).send()
        return

    # ------------------------------------------------------------------
    # Step 4 — Render the final Sales Brief (or a fallback message)
    # ------------------------------------------------------------------
    if final_brief is None and last_item and _looks_like_brief(last_item):
        final_brief = last_item

    if final_brief:
        await cl.Message(content=final_brief).send()
    else:
        await cl.Message(
            content=(
                "⚠️ Research completed but no Sales Brief was generated. "
                "Please try again or rephrase your query."
            )
        ).send()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _looks_like_brief(text: str) -> bool:
    """Heuristic: return True when *text* is the final Sales Intelligence Card.

    Handles Qwen3's ``<think>...</think>`` reasoning prefix by stripping it
    before checking.
    """
    stripped = text.strip()

    # Strip Qwen3 chain-of-thought reasoning block if present
    if "<think>" in stripped:
        think_end = stripped.find("</think>")
        if think_end != -1:
            stripped = stripped[think_end + len("</think>"):].strip()

    return (
        stripped.startswith("#")
        or stripped.startswith("| # |")
        or (stripped.startswith("|") and "| Company |" in stripped and "| SmallDay Fit |" in stripped)
        or stripped.startswith("**Company:**")
        or stripped.startswith("**Company**:")
        or stripped.startswith("⚠️")
        or stripped.startswith("Research completed")
        or stripped.startswith("Research pipeline encountered")
        or "**SmallDay Fit:**" in stripped
        or "**Pain Points:**" in stripped
    )
