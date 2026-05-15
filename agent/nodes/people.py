"""
People node for the Sales Research Agent LangGraph pipeline.

Queries the vector store (or raw text fallback) for passages mentioning
names and titles, then uses the LLM in JSON-mode to extract up to 5
PersonProfile objects.

Requirements: 3.1, 3.2, 3.3, 8.1
"""

from __future__ import annotations

import json
import logging

from agent.llm import call_llm
from agent.models import AgentState, CrawledPage, PersonProfile

logger = logging.getLogger(__name__)

# JSON schema passed to call_llm for structured output
_PERSON_SCHEMA = {
    "title": "PeopleExtraction",
    "type": "object",
    "properties": {
        "people": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "full_name": {"type": "string"},
                    "title": {"type": ["string", "null"]},
                    "linkedin_url": {"type": ["string", "null"]},
                    "professional_summary": {"type": ["string", "null"]},
                },
                "required": ["full_name"],
            },
        }
    },
    "required": ["people"],
}

_PEOPLE_QUERIES = [
    "founders executives CEO CTO VP leadership team",
    "co-founder president chief officer director head of",
    "management team board members key people",
]

_MAX_PEOPLE = 5


async def people_node(state: AgentState) -> dict:
    """Execute the people-identification step of the research pipeline.

    Queries the vector store (or falls back to raw crawled text) for passages
    mentioning names and titles, then calls the LLM with JSON-mode output to
    extract up to 5 PersonProfile objects.

    Parameters
    ----------
    state:
        The current ``AgentState``.

    Returns
    -------
    dict
        Partial state update with keys:
        - ``person_profiles``  — list of up to 5 PersonProfile objects.
        - ``status_messages``  — full updated list (existing + new messages).
    """
    messages: list[str] = list(state.status_messages)

    start_msg = "Identifying key people..."
    messages.append(start_msg)
    logger.info(start_msg)

    # ------------------------------------------------------------------
    # Gather context passages
    # ------------------------------------------------------------------
    context_passages: list[str] = []

    if state.vector_store is not None:
        for query in _PEOPLE_QUERIES:
            try:
                results = await state.vector_store.similarity_search(query, k=5)
                context_passages.extend(results)
            except Exception as exc:  # noqa: BLE001
                logger.warning("people_node: vector store search failed: %s", exc)
    else:
        # Fallback: use raw text from crawled pages
        logger.info("people_node: vector store unavailable — using raw crawled text.")
        for page in state.crawled_pages:
            if page.content_markdown:
                context_passages.append(page.content_markdown[:3000])

    if not context_passages:
        logger.info("people_node: no context passages available.")
        messages.append("No content available to identify key people.")
        return {
            "person_profiles": [],
            "status_messages": messages,
        }

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique_passages: list[str] = []
    for p in context_passages:
        if p not in seen:
            seen.add(p)
            unique_passages.append(p)

    combined_context = "\n\n---\n\n".join(unique_passages[:15])

    # ------------------------------------------------------------------
    # Call LLM to extract people
    # ------------------------------------------------------------------
    prompt = f"""You are a research assistant extracting key people from company web pages.

From the following content, identify up to {_MAX_PEOPLE} key individuals at the company.
Focus on founders, C-suite executives (CEO, CTO, CFO, COO), VPs, and other senior leaders.

For each person, extract:
- full_name (required): their full name
- title: their job title or role (null if not found)
- linkedin_url: their LinkedIn profile URL (null if not found)
- professional_summary: a brief summary of their background or role (null if not found)

Return ONLY the people you are confident about. Do not invent or guess names.

Content:
{combined_context}

Return a JSON object with a "people" array containing up to {_MAX_PEOPLE} person objects."""

    person_profiles: list[PersonProfile] = []

    try:
        result = await call_llm(prompt, schema=_PERSON_SCHEMA)

        # result may be a dict (from structured output) or a string
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except json.JSONDecodeError:
                logger.warning("people_node: LLM returned non-JSON string.")
                result = {}

        raw_people = []
        if isinstance(result, dict):
            raw_people = result.get("people", [])
        elif hasattr(result, "people"):
            raw_people = result.people or []

        for person_data in raw_people[:_MAX_PEOPLE]:
            if isinstance(person_data, dict):
                full_name = person_data.get("full_name", "").strip()
                if not full_name:
                    continue
                person_profiles.append(
                    PersonProfile(
                        full_name=full_name,
                        title=person_data.get("title") or None,
                        linkedin_url=person_data.get("linkedin_url") or None,
                        professional_summary=person_data.get("professional_summary") or None,
                    )
                )
            elif hasattr(person_data, "full_name"):
                full_name = (person_data.full_name or "").strip()
                if not full_name:
                    continue
                person_profiles.append(
                    PersonProfile(
                        full_name=full_name,
                        title=getattr(person_data, "title", None),
                        linkedin_url=getattr(person_data, "linkedin_url", None),
                        professional_summary=getattr(person_data, "professional_summary", None),
                    )
                )

        logger.info("people_node: extracted %d person profile(s).", len(person_profiles))

    except Exception as exc:  # noqa: BLE001
        error_msg = f"people_node: LLM call failed: {exc}"
        logger.warning(error_msg)
        messages.append(f"Warning: could not identify key people — {exc}")

    # ------------------------------------------------------------------
    # Emit limited-info note if fewer than 2 people found
    # ------------------------------------------------------------------
    if len(person_profiles) < 2:
        limited_msg = (
            "Decision-maker information was limited — fewer than 2 key individuals could be identified."
        )
        messages.append(limited_msg)
        logger.info(limited_msg)

    return {
        "person_profiles": person_profiles,
        "status_messages": messages,
    }
