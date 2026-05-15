"""
LangGraph state graph for the Sales Research Agent.

Wires all pipeline nodes into a directed state graph, defines conditional
routing edges, and exposes ``run_research`` — an async generator that drives
the graph, streams status messages, enforces a 115-second timeout, and emits
a heartbeat every 15 seconds when no other status has been sent.

Requirements: 1.3, 5.6, 6.4, 8.2, 9.3, 9.4
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

from langgraph.graph import END, StateGraph

from agent.models import AgentState
from agent.nodes.classify import classify_query_node
from agent.nodes.crawl import crawl_node
from agent.nodes.error import error_node
from agent.nodes.followup import followup_node
from agent.nodes.search import search_node
from agent.nodes.synthesize import synthesize_node

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Timeout / heartbeat constants
# ---------------------------------------------------------------------------

_PIPELINE_TIMEOUT_SECONDS = 115  # Requirement 5.6 — deliver partial brief on timeout
_HEARTBEAT_INTERVAL_SECONDS = 15  # Requirement 8.2 — emit status if silent for 15 s
_HEARTBEAT_MESSAGE = "Still working…"

# ---------------------------------------------------------------------------
# Conditional edge routing functions
# ---------------------------------------------------------------------------


def _route_after_classify(state: AgentState) -> str:
    """Route to ``search_node`` for new sessions, ``followup_node`` otherwise."""
    if state.session_type == "new":
        return "search_node"
    return "followup_node"


def _route_after_synthesize(state: AgentState) -> str:
    """Route to ``error_node`` when an LLM error occurred, otherwise END."""
    if state.error:
        return "error_node"
    return END


def _route_after_search(state: AgentState) -> str:
    if state.fast_path:
        return "synthesize_node"
    return "crawl_node"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


def _build_graph() -> Any:
    """Construct and compile the LangGraph ``StateGraph``.

    Returns
    -------
    CompiledStateGraph
        The compiled, ready-to-invoke graph.
    """
    graph = StateGraph(AgentState)

    # Register all nodes
    graph.add_node("classify_query", classify_query_node)
    graph.add_node("search_node", search_node)
    graph.add_node("crawl_node", crawl_node)
    graph.add_node("synthesize_node", synthesize_node)
    graph.add_node("followup_node", followup_node)
    graph.add_node("error_node", error_node)

    # Entry point
    graph.set_entry_point("classify_query")

    # Conditional edge: classify_query → search_node | followup_node
    graph.add_conditional_edges(
        "classify_query",
        _route_after_classify,
        {
            "search_node": "search_node",
            "followup_node": "followup_node",
        },
    )

    # Linear edges for the new-session research pipeline
    graph.add_conditional_edges(
        "search_node",
        _route_after_search,
        {
            "synthesize_node": "synthesize_node",
            "crawl_node": "crawl_node",
        },
    )
    graph.add_edge("crawl_node", "synthesize_node")

    # Conditional edge: generate_node → error_node | END
    graph.add_conditional_edges(
        "synthesize_node",
        _route_after_synthesize,
        {
            "error_node": "error_node",
            END: END,
        },
    )

    # Terminal edges
    graph.add_edge("error_node", END)
    graph.add_edge("followup_node", END)

    return graph.compile()


# Module-level compiled graph (built once at import time)
_compiled_graph = _build_graph()


# ---------------------------------------------------------------------------
# Public async generator
# ---------------------------------------------------------------------------


async def run_research(query: str, session_id: str) -> AsyncIterator[str]:
    """Drive the research pipeline and stream status messages + the final brief.

    This is an async generator.  It yields:
    - Each status message as it is appended to ``state.status_messages`` during
      the pipeline run.
    - A heartbeat message (``"Still working…"``) if no status has been emitted
      for 15 seconds (Requirement 8.2).
    - The final ``sales_brief`` (or a partial/error message) as the last item.

    The full pipeline is wrapped in a 115-second ``asyncio`` timeout
    (Requirement 5.6).  If the timeout fires before the graph completes, the
    generator yields whatever partial state has been assembled and then the
    partial/error brief.

    Parameters
    ----------
    query:
        The user's research query (company name or URL).
    session_id:
        A unique identifier for this research session.

    Yields
    ------
    str
        Status messages followed by the final (or partial) Sales Brief.
    """
    started_at = time.perf_counter()
    initial_state = AgentState(query=query, session_id=session_id)

    # Shared mutable state between the pipeline task and the generator loop.
    # We use a list so the heartbeat loop can read the latest emitted count.
    emitted_count: list[int] = [0]  # [number of status messages already yielded]
    last_emit_time: list[float] = [time.monotonic()]
    pipeline_done: asyncio.Event = asyncio.Event()
    result_holder: list[Any] = [None]  # holds the final state dict or exception
    _all_chunks: list[Any] = []  # accumulates every chunk for final brief extraction

    # Queue used to pass status messages and the final brief back to the caller
    message_queue: asyncio.Queue[str | None] = asyncio.Queue()

    # ------------------------------------------------------------------
    # Pipeline task — runs the graph and pushes messages to the queue
    # ------------------------------------------------------------------

    async def _run_pipeline() -> None:
        """Execute the compiled graph and push status/brief to the queue."""
        try:
            # Use astream so we can observe per-node state updates as they
            # arrive, enabling incremental status delivery.
            async for chunk in _compiled_graph.astream(initial_state):
                _all_chunks.append(chunk)
                # Each chunk is a dict: {node_name: {field: value, ...}}
                for _node_name, node_update in chunk.items():
                    if not isinstance(node_update, dict):
                        continue
                    new_messages: list[str] = node_update.get("status_messages", [])
                    # Only yield messages that haven't been yielded yet
                    already_emitted = emitted_count[0]
                    for msg in new_messages[already_emitted:]:
                        await message_queue.put(msg)
                        emitted_count[0] += 1
                        last_emit_time[0] = time.monotonic()

                    # Capture the latest state snapshot for partial delivery
                    result_holder[0] = chunk

        except asyncio.CancelledError:
            logger.info("run_research: pipeline task cancelled (timeout or shutdown).")
            raise
        except Exception as exc:  # noqa: BLE001
            logger.error("run_research: pipeline raised an unexpected error: %s", exc)
            await message_queue.put(
                f"Research pipeline encountered an unexpected error: {exc}"
            )
        finally:
            pipeline_done.set()
            # Sentinel: signal the consumer that no more messages are coming
            await message_queue.put(None)

    # ------------------------------------------------------------------
    # Heartbeat task — emits "Still working…" when silent for 15 s
    # ------------------------------------------------------------------

    async def _heartbeat() -> None:
        """Emit a heartbeat message if no status has been sent for 15 seconds."""
        while not pipeline_done.is_set():
            await asyncio.sleep(1)
            if pipeline_done.is_set():
                break
            elapsed = time.monotonic() - last_emit_time[0]
            if elapsed >= _HEARTBEAT_INTERVAL_SECONDS:
                await message_queue.put(_HEARTBEAT_MESSAGE)
                last_emit_time[0] = time.monotonic()

    # ------------------------------------------------------------------
    # Drive the pipeline with a top-level timeout
    # ------------------------------------------------------------------

    pipeline_task = asyncio.create_task(_run_pipeline())
    heartbeat_task = asyncio.create_task(_heartbeat())

    timed_out = False
    try:
        # Wait for the pipeline to finish, but no longer than the timeout
        await asyncio.wait_for(
            asyncio.shield(pipeline_task),
            timeout=_PIPELINE_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        timed_out = True
        logger.warning(
            "run_research: pipeline timed out after %d seconds — delivering partial state.",
            _PIPELINE_TIMEOUT_SECONDS,
        )
        pipeline_task.cancel()
        # Give the task a moment to handle cancellation
        try:
            await asyncio.wait_for(pipeline_task, timeout=2)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            pass
    finally:
        heartbeat_task.cancel()
        try:
            await heartbeat_task
        except asyncio.CancelledError:
            pass

    # ------------------------------------------------------------------
    # Drain the message queue and yield all status messages
    # ------------------------------------------------------------------

    # Ensure the sentinel is in the queue so we don't block forever
    if not pipeline_done.is_set():
        pipeline_done.set()
        await message_queue.put(None)

    while True:
        try:
            msg = message_queue.get_nowait()
        except asyncio.QueueEmpty:
            break
        if msg is None:
            break
        yield msg

    # ------------------------------------------------------------------
    # Yield the final Sales Brief (or a partial/timeout/error message)
    # ------------------------------------------------------------------

    # Scan ALL accumulated chunks for a sales_brief — not just the last one.
    # LangGraph yields one chunk per node; generate_node may not be the last.
    final_brief: str | None = None

    for chunk in _all_chunks:
        for _node_name, node_update in chunk.items():
            if isinstance(node_update, dict):
                brief = node_update.get("sales_brief")
                if brief:
                    final_brief = brief

    if timed_out:
        if final_brief:
            yield (
                f"⚠️ Research timed out after {_PIPELINE_TIMEOUT_SECONDS} seconds. "
                f"Here is the partial result:\n\n{final_brief}"
            )
        else:
            yield (
                f"⚠️ Research timed out after {_PIPELINE_TIMEOUT_SECONDS} seconds "
                f"before a Sales Brief could be generated. "
                f"Please retry your query."
            )
    elif final_brief:
        logger.info(
            "run_research complete in %.1f ms",
            (time.perf_counter() - started_at) * 1000,
        )
        yield final_brief
    else:
        yield (
            "Research completed but no Sales Brief was generated. "
            "Please retry your query."
        )
