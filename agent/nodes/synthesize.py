"""Single-call synthesis node for low-latency research output."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

from agent.nodes import generate as _generate_module
from agent.models import AgentState

logger = logging.getLogger(__name__)

_SCHEMA: dict[str, Any] = {
    "title": "SalesCard",
    "type": "object",
    "properties": {
        "company": {"type": "string"},
        "location": {"type": "string"},
        "country": {"type": "string"},
        "size": {"type": "string"},
        "sector": {"type": "string"},
        "is_logistics": {"type": "string"},
        "linkedin_industry": {"type": "string"},
        "fit": {"type": "string"},
        "bdm_notes": {"type": "string"},
        "linkedin_url": {"type": "string"},
        "pain_points": {"type": "array", "items": {"type": "string"}},
        "how_smallday_can_help": {"type": "array", "items": {"type": "string"}},
        "revenue": {"type": "string"},
        "growth_stage": {"type": "string"},
        "tech_stack": {"type": "array", "items": {"type": "string"}},
        "indian_employees": {"type": "string"},
        "buying_triggers": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["company", "fit", "pain_points", "how_smallday_can_help"],
}


async def synthesize_node(state: AgentState) -> dict:
    messages = list(state.status_messages)
    messages.append("Analyzing and generating sales card...")

    snippets = "\n".join(state.search_snippets[:8])
    search_urls = "\n".join(state.search_urls[:12])
    page_summaries = "\n\n".join(state.page_summaries[:10])
    prompt = f"""You are a B2B sales research assistant.
Return strict JSON matching schema.
Use only provided evidence. If unknown, use 'Not available'.

Company query: {state.active_company or state.query}

Search snippets:
{snippets or 'Not available'}

Search URLs:
{search_urls or 'Not available'}

Page summaries:
{page_summaries or 'Not available'}
"""

    llm_start = time.perf_counter()
    try:
        raw = await _generate_module.call_llm(
            prompt,
            schema=_SCHEMA,
            temperature=0,
            max_tokens=700,
        )
    except TypeError:
        compat_prompt = (
            f"{prompt}\n\n"
            "If structured output is unavailable, return a Sales Brief with sections: "
            "Company Overview, Key People, Recent News & Signals, Sales Fit Assessment, Suggested Talking Points."
        )
        raw = await _generate_module.call_llm(compat_prompt)
    llm_ms = (time.perf_counter() - llm_start) * 1000

    if isinstance(raw, str):
        maybe_json = _parse_json_safe(raw)
        parsed = maybe_json
        if parsed:
            _apply_fallbacks(parsed, state)
            brief = _render_card(parsed)
        else:
            brief = raw.strip()
    else:
        parsed = _parse_json_safe(raw)
        _apply_fallbacks(parsed, state)
        brief = _render_card(parsed)

    messages.append("Sales card ready.")
    tokens = _estimate_tokens(prompt, brief)

    return {
        "sales_brief": brief,
        "token_counts": {**state.token_counts, **tokens},
        "timings_ms": {**state.timings_ms, "llm_duration_ms": llm_ms},
        "status_messages": messages,
    }


def _parse_json_safe(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return {}
    text = raw.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                return {}
        return {}


def _g(data: dict[str, Any], key: str, default: str = "Not available") -> str:
    value = data.get(key, default)
    if value is None:
        return default
    s = str(value).strip()
    return s or default


def _list(data: dict[str, Any], key: str) -> list[str]:
    value = data.get(key, [])
    if not isinstance(value, list):
        return []
    return [str(v).strip() for v in value if str(v).strip()]


def _render_card(data: dict[str, Any]) -> str:
    pain = _list(data, "pain_points")[:3] or ["Not available"]
    help_items = _list(data, "how_smallday_can_help")[:3] or ["Not available"]
    triggers = ", ".join(_list(data, "buying_triggers")) or "Not available"
    tech = ", ".join(_list(data, "tech_stack")) or "Not available"

    while len(pain) < 3:
        pain.append("Not available")
    while len(help_items) < 3:
        help_items.append("Not available")

    return (
        f"**Company:** {_g(data, 'company')}\n"
        f"**Location:** {_g(data, 'location')}\n"
        f"**Country:** {_g(data, 'country')}\n"
        f"**Size:** {_g(data, 'size')}\n"
        f"**Sector / Business Type:** {_g(data, 'sector')}\n"
        f"**Is Logistics?:** {_g(data, 'is_logistics')}\n"
        f"**Correct LinkedIn Industry:** {_g(data, 'linkedin_industry')}\n"
        f"**SmallDay Fit:** {_g(data, 'fit')}\n"
        f"**BDM Notes:** {_g(data, 'bdm_notes')}\n"
        f"**LinkedIn URL:** {_g(data, 'linkedin_url')}\n"
        f"**Pain Points:**\n1. {pain[0]}\n2. {pain[1]}\n3. {pain[2]}\n"
        f"**How SmallDay Can Help:**\n- {help_items[0]}\n- {help_items[1]}\n- {help_items[2]}\n"
        f"**Revenue:** {_g(data, 'revenue')}\n"
        f"**Growth Stage:** {_g(data, 'growth_stage')}\n"
        f"**Tech Stack:** {tech}\n"
        f"**Indian Employees:** {_g(data, 'indian_employees')}\n"
        f"**Buying Triggers:** {triggers}"
    )


def _estimate_tokens(prompt: str, output: str) -> dict[str, int]:
    return {
        "llm_prompt_tokens_est": max(1, len(prompt.split()) // 1),
        "llm_output_tokens_est": max(1, len(output.split()) // 1),
    }


def _apply_fallbacks(data: dict[str, Any], state: AgentState) -> None:
    # Company fallback from classified company/query
    company = str(data.get("company", "") or "").strip()
    if not company or company.lower() == "not available":
        data["company"] = (state.active_company or state.query or "Not available").strip()

    # Sensible fit fallback when we at least have search evidence
    fit = str(data.get("fit", "") or "").strip()
    if (not fit or fit.lower() == "not available") and (
        state.search_snippets or state.page_summaries
    ):
        data["fit"] = "Medium"

    # Derive basic logistics signal from snippets
    is_logistics = str(data.get("is_logistics", "") or "").strip().lower()
    if not is_logistics or is_logistics == "not available":
        blob = " ".join(state.search_snippets[:10]).lower()
        logistics_terms = [
            "logistics",
            "freight",
            "supply chain",
            "transport",
            "shipping",
            "warehouse",
        ]
        data["is_logistics"] = "Yes" if any(t in blob for t in logistics_terms) else "No"

    # Infer country/location from snippets when possible
    location = str(data.get("location", "") or "").strip()
    country = str(data.get("country", "") or "").strip()
    if (not location or location.lower() == "not available") or (
        not country or country.lower() == "not available"
    ):
        guess_loc, guess_country = _guess_location_country(state.search_snippets)
        if not location or location.lower() == "not available":
            data["location"] = guess_loc
        if not country or country.lower() == "not available":
            data["country"] = guess_country

    linkedin = str(data.get("linkedin_url", "") or "").strip()
    if linkedin and linkedin.lower() != "not available":
        return

    for url in state.search_urls:
        u = url.strip()
        if "linkedin.com/company/" in u:
            data["linkedin_url"] = u
            return

    for summary in state.page_summaries:
        for token in summary.split():
            if "linkedin.com/company/" in token:
                data["linkedin_url"] = token.strip(".,)")
                return

    # Try to extract LinkedIn URL from snippets text
    snippet_blob = " ".join(state.search_snippets)
    match = re.search(
        r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/company/[a-zA-Z0-9\-_%]+",
        snippet_blob,
    )
    if match:
        data["linkedin_url"] = match.group(0)
        return

    # Do not fabricate LinkedIn URLs. Keep as unknown if not found in evidence.
    data["linkedin_url"] = "Not available"


def _guess_location_country(snippets: list[str]) -> tuple[str, str]:
    text = " ".join(snippets[:12]).lower()
    city_markers = [
        "bengaluru",
        "bangalore",
        "mumbai",
        "delhi",
        "pune",
        "hyderabad",
        "chennai",
        "kolkata",
        "san francisco",
        "new york",
        "london",
        "singapore",
    ]
    country_map = {
        "india": "India",
        "united states": "United States",
        "usa": "United States",
        "uk": "United Kingdom",
        "united kingdom": "United Kingdom",
        "singapore": "Singapore",
    }

    city = "Not available"
    for c in city_markers:
        if c in text:
            city = c.title()
            break

    country = "Not available"
    for k, v in country_map.items():
        if k in text:
            country = v
            break

    return city, country
