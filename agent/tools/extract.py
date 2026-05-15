"""
Extract tool for the Sales Research Agent.

Provides ``extract_company_profile(crawled_pages)`` which uses the LLM (with
a JSON schema) to populate a ``CompanyProfile`` from crawled Markdown content.
Falls back to regex heuristics for common patterns when the LLM call fails or
returns null for a field (Requirement 2.3).

The function skips pages with ``source == "error"`` or empty content, and
truncates the combined text to a reasonable token budget to avoid overwhelming
the LLM context window.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from agent.llm import call_llm
from agent.models import CompanyProfile, CrawledPage

logger = logging.getLogger(__name__)

# Maximum number of characters fed to the LLM (roughly ~2000 tokens at 4 chars/token).
_MAX_CONTEXT_CHARS = 8000
_MAX_PAGES_FOR_EXTRACTION = 8
_MAX_CHARS_PER_PAGE = 1200

# JSON schema describing the fields we want the LLM to extract.
_EXTRACTION_SCHEMA = {
    "title": "CompanyProfileExtraction",
    "description": "Extract structured company profile fields from crawled web content.",
    "type": "object",
    "properties": {
        "name": {"type": ["string", "null"], "description": "The company's official name."},
        "website": {"type": ["string", "null"], "description": "The company's primary website URL."},
        "founding_year": {"type": ["integer", "null"], "description": "The year the company was founded (integer, e.g. 2012)."},
        "headquarters": {"type": ["string", "null"], "description": "City where the company is headquartered."},
        "country": {"type": ["string", "null"], "description": "Country where the company is headquartered."},
        "industry": {"type": ["string", "null"], "description": "The industry or sector the company operates in."},
        "linkedin_industry": {"type": ["string", "null"], "description": "The exact LinkedIn industry label, e.g. 'Transportation, Logistics, Supply Chain and Storage' or 'Software Development'."},
        "is_logistics": {"type": ["boolean", "null"], "description": "True if the company is in logistics/freight/supply chain, False otherwise."},
        "sector_business_type": {"type": ["string", "null"], "description": "Specific business type, e.g. 'FCL/LCL Freight Forwarding', 'Cold Chain Logistics', 'Freight Tech SaaS'."},
        "employee_count": {"type": ["string", "null"], "description": "Estimated total employees, often a range such as '50-200'."},
        "indian_employees": {"type": ["string", "null"], "description": "Number of India-based employees if available."},
        "funding_stage": {"type": ["string", "null"], "description": "Current funding stage, e.g. 'Series A', 'Seed', 'Public', 'Bootstrapped'."},
        "total_funding": {"type": ["string", "null"], "description": "Total funding raised, e.g. '$10M', '$2.5B'."},
        "revenue": {"type": ["string", "null"], "description": "Estimated annual revenue if available, e.g. '$5M ARR'."},
        "growth_stage": {"type": ["string", "null"], "description": "Growth stage: 'Early Stage', 'Growth', 'Scale-up', 'Mature', 'Public'."},
        "tech_stack": {"type": "array", "items": {"type": "string"}, "description": "Technologies, platforms, or tools the company uses."},
        "products_services": {"type": "array", "items": {"type": "string"}, "description": "List of key products or services offered."},
        "description": {"type": ["string", "null"], "description": "A brief (1-3 sentence) description of what the company does."},
        "linkedin_url": {"type": ["string", "null"], "description": "The company's LinkedIn page URL."},
    },
    "required": [
        "name", "website", "founding_year", "headquarters", "country",
        "industry", "linkedin_industry", "is_logistics", "sector_business_type",
        "employee_count", "indian_employees", "funding_stage", "total_funding",
        "revenue", "growth_stage", "tech_stack", "products_services",
        "description", "linkedin_url",
    ],
}


# ---------------------------------------------------------------------------
# Regex heuristics
# ---------------------------------------------------------------------------


def _regex_founding_year(text: str) -> int | None:
    """Extract a founding year from common patterns like 'Founded in 2012'."""
    patterns = [
        r"[Ff]ounded\s+in\s+(\d{4})",
        r"[Ee]stablished\s+in\s+(\d{4})",
        r"[Ss]ince\s+(\d{4})",
        r"[Ii]ncorporated\s+in\s+(\d{4})",
        r"\((\d{4})\s*[-–]\s*present\)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            year = int(match.group(1))
            # Sanity-check: companies founded between 1800 and 2100.
            if 1800 <= year <= 2100:
                return year
    return None


def _regex_employee_count(text: str) -> str | None:
    """Extract employee count from patterns like '50-200 employees'."""
    patterns = [
        r"(\d[\d,]*\s*[-–]\s*\d[\d,]*)\s+employees",
        r"(\d[\d,]+\+?)\s+employees",
        r"[Ee]mployees?:\s*(\d[\d,]*\s*[-–]?\s*\d*[\d,]*)",
        r"[Tt]eam\s+of\s+(\d[\d,]+)",
        r"[Ss]taff\s+of\s+(\d[\d,]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip()
    return None


def _regex_total_funding(text: str) -> str | None:
    """Extract total funding from patterns like 'raised $10M Series A'."""
    # Amount pattern: dollar sign, digits/commas/dots, optional scale suffix.
    _AMT = r"\$[\d,.]+\s*(?:billion|million|[BMKbmk])"
    patterns = [
        rf"[Rr]aised\s+({_AMT})",
        rf"[Tt]otal\s+[Ff]unding[:\s]+({_AMT})",
        rf"[Ff]unding[:\s]+({_AMT})",
        rf"({_AMT})\s+(?:[Rr]aised|in\s+funding)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip()
    return None


def _regex_funding_stage(text: str) -> str | None:
    """Extract funding stage from patterns like 'Series A', 'Seed round'.

    Each pattern is a tuple of (regex, canonical_label).  When a regex matches
    we return the canonical label rather than the raw match group so that
    variations like "Seed round" and "Seed funding" all normalise to "Seed".
    Pre-Seed must be checked before Seed to avoid a partial match.
    """
    patterns: list[tuple[str, str | None]] = [
        # Pre-Seed must come before Seed.
        (r"\bPre-[Ss]eed\b", "Pre-Seed"),
        # Series A–H (with or without "round" suffix) → just "Series X".
        (r"\bSeries\s+([A-H])\b", None),  # None → build label from group
        # Seed (with optional "round" / "funding" suffix) → "Seed".
        (r"\bSeed\b", "Seed"),
        (r"\b(IPO|Initial\s+Public\s+Offering)\b", "IPO"),
        (r"\b(Publicly\s+[Tt]raded|[Pp]ublic\s+[Cc]ompany)\b", "Public"),
        (r"\bGrowth\s+[Ee]quity\b", "Growth Equity"),
        (r"\bLate\s+[Ss]tage\b", "Late Stage"),
    ]
    for pattern, label in patterns:
        match = re.search(pattern, text)
        if match:
            if label is None:
                # Series A–H: reconstruct from the captured letter.
                return f"Series {match.group(1)}"
            return label
    return None


# ---------------------------------------------------------------------------
# LLM extraction
# ---------------------------------------------------------------------------


def _build_prompt(combined_text: str) -> str:
    """Build the extraction prompt for the LLM."""
    return (
        "You are a data extraction assistant. Your task is to extract structured "
        "company information from the web page content provided below.\n\n"
        "IMPORTANT RULES:\n"
        "- Only extract information that is EXPLICITLY stated in the text.\n"
        "- Do NOT infer, guess, or hallucinate any values.\n"
        "- If a field is not clearly present in the text, return null for that field.\n"
        "- For founding_year, return an integer (e.g. 2012), not a string.\n"
        "- For is_logistics, return true if the company is in logistics/freight/supply chain/shipping/customs, false otherwise.\n"
        "- For linkedin_industry, use the exact LinkedIn industry label if visible (e.g. 'Transportation, Logistics, Supply Chain and Storage').\n"
        "- For sector_business_type, be specific: e.g. 'FCL/LCL Freight Forwarding', 'Cold Chain Logistics', 'Customs Clearance & Freight', 'Freight Tech SaaS'.\n"
        "- For growth_stage, choose from: 'Early Stage', 'Growth', 'Scale-up', 'Mature', 'Public'.\n"
        "- For tech_stack, list specific technologies, platforms, or tools mentioned.\n"
        "- For indian_employees, extract India-specific headcount if mentioned separately.\n"
        "- For linkedin_url, extract the company LinkedIn page URL if present.\n"
        "- For products_services, return a list of strings (can be empty if not found).\n"
        "- For employee_count, return a string like '50-200' or '500+' if found.\n"
        "- For total_funding, return a string like '$10M' or '$2.5B' if found.\n\n"
        "WEB PAGE CONTENT:\n"
        "---\n"
        f"{combined_text}\n"
        "---\n\n"
        "Extract the company profile fields from the content above."
    )


def _parse_llm_json(raw: Any) -> dict[str, Any] | None:
    """Attempt to parse a JSON object from varied LLM response shapes."""
    # Structured output mode may already return a dict.
    if isinstance(raw, dict):
        return raw

    # Some structured integrations may return Pydantic-like objects.
    if hasattr(raw, "model_dump"):
        try:
            dumped = raw.model_dump()
            if isinstance(dumped, dict):
                return dumped
        except Exception:  # noqa: BLE001
            pass
    if hasattr(raw, "dict"):
        try:
            dumped = raw.dict()
            if isinstance(dumped, dict):
                return dumped
        except Exception:  # noqa: BLE001
            pass

    # If not text-like at this point, we cannot parse it as JSON text.
    if not isinstance(raw, str):
        return None

    # Try direct parse first.
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        pass

    # Try to extract a JSON block from markdown fences.
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if fence_match:
        try:
            return json.loads(fence_match.group(1))
        except json.JSONDecodeError:
            pass

    # Try to find a bare JSON object in the text.
    obj_match = re.search(r"\{.*\}", raw, re.DOTALL)
    if obj_match:
        try:
            return json.loads(obj_match.group(0))
        except json.JSONDecodeError:
            pass

    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def extract_company_profile(crawled_pages: list[CrawledPage]) -> CompanyProfile:
    """Extract a ``CompanyProfile`` from a list of crawled pages.

    Strategy
    --------
    1. Filter out pages with ``source == "error"`` or empty ``content_markdown``.
    2. Concatenate the remaining Markdown, truncating to ``_MAX_CONTEXT_CHARS``
       characters to stay within the LLM's context budget.
    3. Call the LLM with a JSON schema to extract all ``CompanyProfile`` fields.
    4. For any field that the LLM returns as null (or if the LLM call fails),
       apply regex heuristics to the combined text as a fallback.
    5. Return a ``CompanyProfile`` with null for any fields not found anywhere.

    Parameters
    ----------
    crawled_pages:
        List of ``CrawledPage`` objects from the crawl step.

    Returns
    -------
    CompanyProfile
        Populated with whatever data could be extracted; null for missing fields.
    """
    # --- Step 1: Filter and concatenate page content ---
    valid_pages = [
        p for p in crawled_pages
        if p.source != "error" and p.content_markdown and p.content_markdown.strip()
    ]

    if not valid_pages:
        logger.warning("extract_company_profile: no valid pages to extract from")
        return CompanyProfile(
            name="Unknown",
            website=None,
            founding_year=None,
            headquarters=None,
            country=None,
            industry=None,
            linkedin_industry=None,
            is_logistics=None,
            sector_business_type=None,
            employee_count=None,
            indian_employees=None,
            funding_stage=None,
            total_funding=None,
            revenue=None,
            growth_stage=None,
            tech_stack=[],
            products_services=[],
            description=None,
            linkedin_url=None,
        )

    # Concatenate content, separating pages with a divider.
    # Keep a cap per page so we don't spend the full budget on page #1.
    parts: list[str] = []
    total_chars = 0
    for page in valid_pages[:_MAX_PAGES_FOR_EXTRACTION]:
        remaining = _MAX_CONTEXT_CHARS - total_chars
        if remaining <= 0:
            break
        prefix = f"[Source: {page.url}]\n"
        # Reserve space for the prefix so the total stays within budget.
        # Also cap per-page contribution to diversify sources.
        content_budget = min(remaining - len(prefix), _MAX_CHARS_PER_PAGE)
        if content_budget <= 0:
            break
        chunk = page.content_markdown[:content_budget]
        parts.append(f"{prefix}{chunk}")
        total_chars += len(prefix) + len(chunk)

    combined_text = "\n\n---\n\n".join(parts)
    logger.info(
        "extract_company_profile: combined %d chars from %d page(s)",
        len(combined_text),
        len(parts),
    )

    # --- Step 2: Attempt LLM extraction ---
    llm_data: dict[str, Any] = {}
    try:
        prompt = _build_prompt(combined_text)
        raw_response = await call_llm(prompt, schema=_EXTRACTION_SCHEMA)
        parsed = _parse_llm_json(raw_response)
        if parsed and isinstance(parsed, dict):
            llm_data = parsed
            logger.info("extract_company_profile: LLM extraction succeeded")
        else:
            logger.warning(
                "extract_company_profile: LLM returned non-JSON response, "
                "falling back to regex heuristics"
            )
    except Exception as exc:
        logger.warning(
            "extract_company_profile: LLM call failed (%s), "
            "falling back to regex heuristics",
            exc,
        )

    # --- Step 3: Apply regex heuristics for null fields ---
    def _get(field: str) -> Any:
        """Return the LLM value if non-null, else None."""
        val = llm_data.get(field)
        # Treat empty strings as null.
        if val == "" or val == []:
            return None
        return val

    founding_year: int | None = _get("founding_year")
    if founding_year is None:
        founding_year = _regex_founding_year(combined_text)

    employee_count: str | None = _get("employee_count")
    if employee_count is None:
        employee_count = _regex_employee_count(combined_text)

    total_funding: str | None = _get("total_funding")
    if total_funding is None:
        total_funding = _regex_total_funding(combined_text)

    funding_stage: str | None = _get("funding_stage")
    if funding_stage is None:
        funding_stage = _regex_funding_stage(combined_text)

    # Scalar fields that don't have dedicated regex heuristics.
    name: str = _get("name") or "Unknown"
    website: str | None = _get("website")
    headquarters: str | None = _get("headquarters")
    country: str | None = _get("country")
    industry: str | None = _get("industry")
    linkedin_industry: str | None = _get("linkedin_industry")
    is_logistics: bool | None = _get("is_logistics")
    sector_business_type: str | None = _get("sector_business_type")
    indian_employees: str | None = _get("indian_employees")
    revenue: str | None = _get("revenue")
    growth_stage: str | None = _get("growth_stage")
    description: str | None = _get("description")
    linkedin_url: str | None = _get("linkedin_url")

    # List fields
    products_services_raw = llm_data.get("products_services")
    if isinstance(products_services_raw, list) and products_services_raw:
        products_services: list[str] = [str(item) for item in products_services_raw if item]
    else:
        products_services = []

    tech_stack_raw = llm_data.get("tech_stack")
    if isinstance(tech_stack_raw, list) and tech_stack_raw:
        tech_stack: list[str] = [str(item) for item in tech_stack_raw if item]
    else:
        tech_stack = []

    profile = CompanyProfile(
        name=name,
        website=website,
        founding_year=founding_year,
        headquarters=headquarters,
        country=country,
        industry=industry,
        linkedin_industry=linkedin_industry,
        is_logistics=is_logistics,
        sector_business_type=sector_business_type,
        employee_count=employee_count,
        indian_employees=indian_employees,
        funding_stage=funding_stage,
        total_funding=total_funding,
        revenue=revenue,
        growth_stage=growth_stage,
        tech_stack=tech_stack,
        products_services=products_services,
        description=description,
        linkedin_url=linkedin_url,
    )

    logger.info(
        "extract_company_profile: extracted profile for %r (founding_year=%s, "
        "employee_count=%s, funding_stage=%s)",
        profile.name,
        profile.founding_year,
        profile.employee_count,
        profile.funding_stage,
    )
    return profile
