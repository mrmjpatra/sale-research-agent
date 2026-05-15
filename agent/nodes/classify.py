"""
Classify query node for the Sales Research Agent LangGraph pipeline.

Determines whether the incoming query is a new company research request or a
follow-up question about the already-researched company, then sets
``session_type`` and ``active_company`` in the state accordingly.

Requirements: 1.1, 1.2, 1.4, 6.4
"""

from __future__ import annotations

import logging
import re

from agent.llm import call_llm
from agent.models import AgentState

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Heuristic patterns
# ---------------------------------------------------------------------------

# URL pattern — if the query looks like a URL, it's always a new research request
_URL_PATTERN = re.compile(
    r"^https?://|^www\.",
    re.IGNORECASE,
)

# Follow-up signal words — phrases that strongly suggest a follow-up question
_FOLLOWUP_SIGNALS = [
    "what about",
    "tell me more",
    "can you explain",
    "how about",
    "what is their",
    "what are their",
    "who is",
    "who are",
    "do they",
    "does it",
    "does the company",
    "more about",
    "more detail",
    "elaborate",
    "expand on",
    "what do you know",
    "any more",
    "anything else",
    "what else",
    "follow up",
    "follow-up",
    "additionally",
    "also",
    "furthermore",
    "and what",
    "and how",
    "and who",
]

# New-research signal words — phrases that strongly suggest a new company query
_NEW_RESEARCH_SIGNALS = [
    "research",
    "look up",
    "find out about",
    "tell me about",
    "what do you know about",
    "investigate",
    "analyse",
    "analyze",
    "profile",
    "brief on",
    "brief about",
    "information on",
    "information about",
    "details on",
    "details about",
]

# JSON schema for LLM-based classification
_CLASSIFY_SCHEMA = {
    "title": "QueryClassification",
    "type": "object",
    "properties": {
        "session_type": {
            "type": "string",
            "enum": ["new", "followup"],
        },
        "company_name": {
            "type": ["string", "null"],
            "description": (
                "The company name or URL extracted from the query when "
                "session_type is 'new'. Null for follow-up questions."
            ),
        },
        "reasoning": {
            "type": "string",
            "description": "Brief explanation of the classification decision.",
        },
    },
    "required": ["session_type", "company_name", "reasoning"],
}


# ---------------------------------------------------------------------------
# Public node
# ---------------------------------------------------------------------------


async def classify_query_node(state: AgentState) -> dict:
    """Classify the incoming query as a new research request or a follow-up.

    Classification strategy (in order of precedence):
    1. If there is no active company in the session, it must be a new request.
    2. If the query matches a URL pattern, it is a new research request.
    3. Apply lightweight heuristics (signal words) for a fast decision.
    4. If heuristics are inconclusive, delegate to the LLM for classification.

    Sets ``session_type`` to ``"new"`` or ``"followup"`` and updates
    ``active_company`` when a new company is identified.

    Parameters
    ----------
    state:
        The current ``AgentState``.

    Returns
    -------
    dict
        Partial state update with keys:
        - ``session_type``    — ``"new"`` or ``"followup"``.
        - ``active_company``  — company name/URL for new sessions; unchanged
                                for follow-ups.
        - ``status_messages`` — full updated list (existing + new messages).
    """
    messages: list[str] = list(state.status_messages)
    query = state.query.strip()

    classify_msg = "Classifying query..."
    messages.append(classify_msg)
    logger.info(classify_msg)

    # ------------------------------------------------------------------
    # Rule 1: No active company → must be a new research request
    # ------------------------------------------------------------------
    if not state.active_company:
        company = _extract_company_from_query(query)
        logger.info(
            "classify_query_node: no active company — treating as new research. "
            "Extracted company: %r",
            company,
        )
        messages.append(f"Starting new research session for: {company or query}")
        return {
            "session_type": "new",
            "active_company": company or query,
            "status_messages": messages,
        }

    # ------------------------------------------------------------------
    # Rule 2: URL pattern → always a new research request
    # ------------------------------------------------------------------
    if _URL_PATTERN.match(query):
        logger.info(
            "classify_query_node: query looks like a URL — treating as new research."
        )
        messages.append(f"Starting new research session for: {query}")
        return {
            "session_type": "new",
            "active_company": query,
            "status_messages": messages,
        }

    # ------------------------------------------------------------------
    # Rule 3: Heuristic signal-word check
    # ------------------------------------------------------------------
    heuristic_result = _heuristic_classify(query, state.active_company)

    if heuristic_result == "new":
        company = _extract_company_from_query(query)
        new_company = company or query
        logger.info(
            "classify_query_node: heuristics → new research for %r", new_company
        )
        messages.append(f"Starting new research session for: {new_company}")
        return {
            "session_type": "new",
            "active_company": new_company,
            "status_messages": messages,
        }

    if heuristic_result == "followup":
        logger.info(
            "classify_query_node: heuristics → follow-up about %r",
            state.active_company,
        )
        messages.append(
            f"Answering follow-up question about {state.active_company}..."
        )
        return {
            "session_type": "followup",
            "active_company": state.active_company,
            "status_messages": messages,
        }

    # ------------------------------------------------------------------
    # Rule 4: LLM-based classification (heuristics inconclusive)
    # ------------------------------------------------------------------
    logger.info(
        "classify_query_node: heuristics inconclusive — delegating to LLM."
    )
    session_type, company_name = await _llm_classify(query, state.active_company)

    if session_type == "new":
        new_company = company_name or _extract_company_from_query(query) or query
        logger.info(
            "classify_query_node: LLM → new research for %r", new_company
        )
        messages.append(f"Starting new research session for: {new_company}")
        return {
            "session_type": "new",
            "active_company": new_company,
            "status_messages": messages,
        }
    else:
        logger.info(
            "classify_query_node: LLM → follow-up about %r", state.active_company
        )
        messages.append(
            f"Answering follow-up question about {state.active_company}..."
        )
        return {
            "session_type": "followup",
            "active_company": state.active_company,
            "status_messages": messages,
        }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _heuristic_classify(
    query: str, active_company: str
) -> str | None:
    """Apply lightweight signal-word heuristics to classify the query.

    Returns
    -------
    str | None
        ``"new"``, ``"followup"``, or ``None`` when inconclusive.
    """
    query_lower = query.lower()

    # Check if the query explicitly names a *different* company
    # (simple heuristic: active company name not present in query but another
    # capitalised proper noun is)
    active_lower = active_company.lower()

    # If the active company name appears in the query, lean toward follow-up
    active_in_query = active_lower in query_lower

    # Count signal hits
    followup_hits = sum(1 for sig in _FOLLOWUP_SIGNALS if sig in query_lower)
    new_hits = sum(1 for sig in _NEW_RESEARCH_SIGNALS if sig in query_lower)

    # Strong follow-up signals
    if followup_hits >= 1 and new_hits == 0:
        return "followup"

    # Strong new-research signals
    if new_hits >= 1 and followup_hits == 0:
        return "new"

    # If the active company is mentioned and no new-research signals, follow-up
    if active_in_query and new_hits == 0:
        return "followup"

    # Short queries without company names are likely follow-ups
    words = query.split()
    if len(words) <= 6 and not new_hits:
        return "followup"

    return None  # Inconclusive — delegate to LLM


def _extract_company_from_query(query: str) -> str | None:
    """Attempt to extract a company name or URL from the query string.

    Uses simple heuristics:
    - If the query is a URL, return it as-is.
    - Strip common research prefixes (e.g. "research", "tell me about") and
      return the remainder as the company name.

    Returns ``None`` when extraction is not confident.
    """
    query = query.strip()

    # URL → return as-is
    if _URL_PATTERN.match(query):
        return query

    # Strip common prefixes
    prefixes_to_strip = [
        r"^research\s+",
        r"^look up\s+",
        r"^find out about\s+",
        r"^tell me about\s+",
        r"^what do you know about\s+",
        r"^investigate\s+",
        r"^analyse\s+",
        r"^analyze\s+",
        r"^profile\s+",
        r"^brief on\s+",
        r"^brief about\s+",
        r"^information on\s+",
        r"^information about\s+",
        r"^details on\s+",
        r"^details about\s+",
        r"^give me a brief on\s+",
        r"^give me information about\s+",
        r"^can you research\s+",
        r"^please research\s+",
    ]

    cleaned = query
    for pattern in prefixes_to_strip:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE).strip()
        if cleaned != query:
            # Successfully stripped a prefix
            return cleaned.rstrip("?.,!").strip() or None

    # If the query is short (≤ 5 words) and looks like a proper noun, use it
    words = query.split()
    if len(words) <= 5:
        return query.rstrip("?.,!").strip()

    return None


async def _llm_classify(
    query: str, active_company: str
) -> tuple[str, str | None]:
    """Use the LLM to classify the query when heuristics are inconclusive.

    Returns
    -------
    tuple[str, str | None]
        ``(session_type, company_name)`` where ``session_type`` is ``"new"``
        or ``"followup"`` and ``company_name`` is the extracted company name
        for new sessions (or ``None`` for follow-ups).
    """
    prompt = f"""You are a query classifier for a sales research assistant.

The user is currently in a research session about: "{active_company}"

Classify the following user query:
"{query}"

Determine:
1. Is this a follow-up question about "{active_company}"? → session_type: "followup"
2. Is this a request to research a NEW, DIFFERENT company? → session_type: "new"

Rules:
- If the query asks about a different company than "{active_company}", classify as "new"
- If the query asks for more details, clarification, or follow-up about "{active_company}", classify as "followup"
- If the query is a URL or company name different from "{active_company}", classify as "new"
- When session_type is "new", extract the company name or URL from the query

Return a JSON object with:
- session_type: "new" or "followup"
- company_name: the new company name/URL if session_type is "new", otherwise null
- reasoning: brief explanation"""

    try:
        result = await call_llm(prompt, schema=_CLASSIFY_SCHEMA)

        if isinstance(result, dict):
            session_type = result.get("session_type", "followup")
            company_name = result.get("company_name")
        elif hasattr(result, "session_type"):
            session_type = getattr(result, "session_type", "followup")
            company_name = getattr(result, "company_name", None)
        else:
            # Fallback: treat as follow-up
            logger.warning(
                "classify_query_node: unexpected LLM response type %s — "
                "defaulting to follow-up.",
                type(result),
            )
            return "followup", None

        # Validate
        if session_type not in ("new", "followup"):
            logger.warning(
                "classify_query_node: invalid session_type %r from LLM — "
                "defaulting to follow-up.",
                session_type,
            )
            session_type = "followup"

        logger.debug(
            "classify_query_node: LLM classified as %r (company=%r)",
            session_type,
            company_name,
        )
        return session_type, company_name

    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "classify_query_node: LLM classification failed: %s — "
            "defaulting to follow-up.",
            exc,
        )
        # Safe default: treat as follow-up to avoid unnecessary new sessions
        return "followup", None
