"""
Extract node for the Sales Research Agent LangGraph pipeline.

Calls ``extract_company_profile`` on the crawled pages and stores the result
in ``AgentState.company_profile``.

Requirements: 2.3
"""

from __future__ import annotations

import logging

from agent.models import AgentState
from agent.tools.extract import extract_company_profile

logger = logging.getLogger(__name__)


async def extract_node(state: AgentState) -> dict:
    """Extract a CompanyProfile from the crawled pages.

    Parameters
    ----------
    state:
        The current ``AgentState``.

    Returns
    -------
    dict
        Partial state update with keys:
        - ``company_profile``  — populated CompanyProfile dataclass.
        - ``status_messages``  — full updated list (existing + new messages).
    """
    messages: list[str] = list(state.status_messages)

    start_msg = "Extracting company profile..."
    messages.append(start_msg)
    logger.info(start_msg)

    if not state.crawled_pages:
        logger.warning("extract_node: no crawled pages available.")
        messages.append("Warning: no crawled pages available for extraction.")
        return {"company_profile": None, "status_messages": messages}

    try:
        profile = await extract_company_profile(state.crawled_pages)
        logger.info(
            "extract_node: extracted profile for %r (employees=%s, country=%s, is_logistics=%s)",
            profile.name,
            profile.employee_count,
            profile.country,
            profile.is_logistics,
        )
        messages.append(f"Company profile extracted: {profile.name}")
    except Exception as exc:  # noqa: BLE001
        logger.error("extract_node: extraction failed: %s", exc)
        messages.append(f"Warning: company profile extraction failed — {exc}")
        return {"company_profile": None, "status_messages": messages}

    return {"company_profile": profile, "status_messages": messages}
