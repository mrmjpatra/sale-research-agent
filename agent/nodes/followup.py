"""
Follow-up node for the Sales Research Agent LangGraph pipeline.

Handles follow-up questions about the already-researched company within an
active Research Session.  Queries the existing vector store for relevant
context, calls the LLM for a direct answer, and performs a targeted
supplemental search when the answer requires new data not already in the
store.

Requirements: 6.1, 6.2, 6.3
"""

from __future__ import annotations

import logging

from agent.llm import call_llm
from agent.models import AgentState, CrawledPage
from agent.tools.search import search_company

logger = logging.getLogger(__name__)

# Number of vector store results to retrieve per query
_VS_TOP_K = 8

# Maximum characters of raw crawled text to include as fallback context
_RAW_TEXT_LIMIT = 4000

# Threshold: if the LLM signals it needs more data, we do a supplemental search
_NEEDS_MORE_DATA_SIGNAL = "NEEDS_MORE_DATA"


async def followup_node(state: AgentState) -> dict:
    """Handle a follow-up question about the already-researched company.

    Strategy
    --------
    1. Query the existing vector store (or fall back to raw crawled text) for
       passages relevant to the user's question.
    2. Ask the LLM to answer the question using the retrieved context.
    3. If the LLM indicates it needs additional data (returns the sentinel
       ``NEEDS_MORE_DATA``), perform a targeted supplemental search, index the
       new content into the vector store, and call the LLM again with the
       enriched context.
    4. Return the answer as ``sales_brief`` so the chat interface can render it.

    Parameters
    ----------
    state:
        The current ``AgentState``.  ``state.query`` holds the follow-up
        question; ``state.active_company`` holds the company name from the
        original research session.

    Returns
    -------
    dict
        Partial state update with keys:
        - ``sales_brief``      — the LLM's answer to the follow-up question.
        - ``status_messages``  — full updated list (existing + new messages).
        - ``error``            — set on LLM failure (otherwise absent from dict).
    """
    messages: list[str] = list(state.status_messages)
    company = state.active_company or "the researched company"

    start_msg = f"Answering follow-up question about {company}..."
    messages.append(start_msg)
    logger.info(start_msg)

    # ------------------------------------------------------------------
    # Step 1: Gather context from the existing vector store
    # ------------------------------------------------------------------
    context_passages: list[str] = await _gather_context(state)

    # ------------------------------------------------------------------
    # Step 2: Ask the LLM to answer using available context
    # ------------------------------------------------------------------
    answer, needs_more_data = await _ask_llm(
        question=state.query,
        company=company,
        context_passages=context_passages,
        state=state,
    )

    # ------------------------------------------------------------------
    # Step 3: Supplemental search if the LLM signals insufficient data
    # ------------------------------------------------------------------
    if needs_more_data:
        supplemental_msg = (
            f"Performing supplemental search to answer your question about {company}..."
        )
        messages.append(supplemental_msg)
        logger.info(supplemental_msg)

        new_passages = await _supplemental_search(
            question=state.query,
            company=company,
            state=state,
        )

        if new_passages:
            # Merge new passages with existing context and retry
            all_passages = context_passages + new_passages
            answer, _ = await _ask_llm(
                question=state.query,
                company=company,
                context_passages=all_passages,
                state=state,
                allow_needs_more_data=False,  # Don't loop again
            )
        else:
            logger.info(
                "followup_node: supplemental search returned no new data — "
                "proceeding with original context."
            )

    if not answer:
        answer = (
            f"I was unable to find specific information about that in the research "
            f"data collected for {company}. You may want to trigger a new research "
            f"session with a more targeted query."
        )

    done_msg = "Follow-up answer ready."
    messages.append(done_msg)
    logger.info(done_msg)

    return {
        "sales_brief": answer,
        "status_messages": messages,
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


async def _gather_context(state: AgentState) -> list[str]:
    """Retrieve relevant passages from the vector store or raw crawled text."""
    passages: list[str] = []

    if state.vector_store is not None:
        try:
            results = await state.vector_store.similarity_search(state.query, k=_VS_TOP_K)
            passages.extend(results)
            logger.debug(
                "followup_node: retrieved %d passage(s) from vector store.", len(results)
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("followup_node: vector store search failed: %s", exc)
    else:
        # Fallback: use raw crawled text
        logger.info("followup_node: vector store unavailable — using raw crawled text.")
        for page in state.crawled_pages:
            if page.content_markdown:
                passages.append(page.content_markdown[:_RAW_TEXT_LIMIT])

    return passages


async def _ask_llm(
    question: str,
    company: str,
    context_passages: list[str],
    state: AgentState,
    allow_needs_more_data: bool = True,
) -> tuple[str, bool]:
    """Call the LLM to answer the follow-up question.

    Returns
    -------
    tuple[str, bool]
        ``(answer, needs_more_data)`` where ``needs_more_data`` is ``True``
        when the LLM signals it cannot answer from the available context.
    """
    # Build a summary of what we already know about the company
    company_summary = _build_company_summary(state)

    if context_passages:
        context_block = "\n\n---\n\n".join(context_passages[:15])
    else:
        context_block = "No specific context passages available."

    needs_more_data_instruction = (
        f"\nIf you cannot answer the question from the provided context, "
        f"respond with exactly: {_NEEDS_MORE_DATA_SIGNAL}\n"
        if allow_needs_more_data
        else ""
    )

    prompt = f"""You are a sales intelligence assistant answering a follow-up question about {company}.

The user has already received a Sales Brief about this company. They are now asking a follow-up question.
Answer concisely and directly based on the research data provided below.
{needs_more_data_instruction}
Company Summary:
{company_summary}

Relevant Context from Research:
{context_block}

Follow-up Question: {question}

Answer:"""

    try:
        raw_answer = await call_llm(prompt)

        if not isinstance(raw_answer, str):
            raw_answer = str(raw_answer)

        raw_answer = raw_answer.strip()

        # Check if the LLM signalled it needs more data
        if allow_needs_more_data and _NEEDS_MORE_DATA_SIGNAL in raw_answer:
            logger.info(
                "followup_node: LLM signalled insufficient context — "
                "will attempt supplemental search."
            )
            return "", True

        return raw_answer, False

    except Exception as exc:  # noqa: BLE001
        logger.error("followup_node: LLM call failed: %s", exc)
        raise


async def _supplemental_search(
    question: str,
    company: str,
    state: AgentState,
) -> list[str]:
    """Perform a targeted supplemental search for data missing from the store.

    Constructs a focused query combining the company name and the follow-up
    question, fetches new search results, and indexes any new content into the
    existing vector store.

    Returns
    -------
    list[str]
        New text passages retrieved from the supplemental search.
    """
    from agent.tools.crawl import crawl_url

    # Build a targeted query
    supplemental_query = f"{company} {question}"
    logger.info("followup_node: supplemental search query: %r", supplemental_query)

    try:
        results = await search_company(supplemental_query)
    except Exception as exc:  # noqa: BLE001
        logger.warning("followup_node: supplemental search failed: %s", exc)
        return []

    new_urls = results.get("search_urls", [])[:3]  # Limit to 3 URLs for speed
    new_snippets = results.get("search_snippets", [])
    new_passages: list[str] = list(new_snippets[:5])

    # Crawl the top new URLs and index them
    for url in new_urls:
        try:
            page = await crawl_url(url)
            if page.source != "error" and page.content_markdown:
                new_passages.append(page.content_markdown[:_RAW_TEXT_LIMIT])

                # Index into the existing vector store if available
                if state.vector_store is not None:
                    chunks = _split_into_chunks(page.content_markdown)
                    await state.vector_store.add_documents(chunks)
                    logger.debug(
                        "followup_node: indexed %d new chunk(s) from %s",
                        len(chunks),
                        url,
                    )
        except Exception as exc:  # noqa: BLE001
            logger.warning("followup_node: failed to crawl supplemental URL %s: %s", url, exc)

    return new_passages


def _split_into_chunks(text: str, chunk_size: int = 512, overlap: int = 50) -> list[str]:
    """Split text into overlapping word-based chunks for indexing."""
    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end == len(words):
            break
        start += chunk_size - overlap

    return chunks


def _build_company_summary(state: AgentState) -> str:
    """Build a brief company summary from the current state for LLM context."""
    lines: list[str] = []

    if state.company_profile is not None:
        cp = state.company_profile
        lines.append(f"Company: {cp.name}")
        if cp.industry:
            lines.append(f"Industry: {cp.industry}")
        if cp.employee_count:
            lines.append(f"Size: {cp.employee_count} employees")
        if cp.funding_stage:
            lines.append(f"Funding: {cp.funding_stage}")
        if cp.description:
            lines.append(f"Description: {cp.description}")
    elif state.active_company:
        lines.append(f"Company: {state.active_company}")
    else:
        lines.append("Company: Unknown")

    if state.fit_assessment is not None:
        lines.append(f"Sales Fit: {state.fit_assessment.level}")

    if state.person_profiles:
        names = ", ".join(p.full_name for p in state.person_profiles[:3])
        lines.append(f"Key People: {names}")

    return "\n".join(lines) if lines else "No company summary available."
