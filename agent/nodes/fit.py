"""
Fit node for the Sales Research Agent LangGraph pipeline.

Queries the vector store (or raw text fallback) for passages about company
size, funding, hiring, and technology stack, then uses the LLM to produce
a structured FitAssessment.

Requirements: 4.1, 4.2, 4.3, 4.4, 8.1
"""

from __future__ import annotations

import json
import logging

from agent.llm import call_llm
from agent.models import AgentState, FitAssessment

logger = logging.getLogger(__name__)

# JSON schema passed to call_llm for structured output
_FIT_SCHEMA = {
    "title": "FitAssessment",
    "type": "object",
    "properties": {
        "level": {
            "type": "string",
            "enum": ["Strong Fit", "Potential Fit", "Weak Fit"],
        },
        "rationale": {"type": "string"},
        "pain_points": {"type": "array", "items": {"type": "string"}},
        "how_smallday_can_help": {"type": "array", "items": {"type": "string"}},
        "buying_triggers": {"type": "array", "items": {"type": "string"}},
        "bdm_notes": {"type": ["string", "null"]},
        "missing_data": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["level", "rationale", "pain_points", "how_smallday_can_help", "buying_triggers", "bdm_notes", "missing_data"],
}

_FIT_QUERIES = [
    "company size employees headcount team",
    "funding raised investment series round valuation",
    "hiring jobs open positions recruiting",
    "technology stack tools software infrastructure",
    "growth signals recent news product launch expansion",
]

_VALID_LEVELS = {"Strong Fit", "Potential Fit", "Weak Fit"}


def _fallback_fit_content(state: AgentState) -> tuple[list[str], list[str], list[str], str]:
    """Build practical fallback fit content when LLM output is sparse."""
    cp = state.company_profile
    company = cp.name if (cp and cp.name and cp.name != "Unknown") else "the company"
    sector = (cp.sector_business_type if cp and cp.sector_business_type else cp.industry if cp else None) or "software services"

    pain_points = [
        "Scaling delivery capacity while maintaining consistent engineering quality.",
        "Fragmented internal workflows that slow project execution and reporting.",
        "Pressure to modernize legacy systems and improve time-to-market.",
    ]
    how_help = [
        "Build scalable product and platform architecture with cloud-native engineering.",
        "Automate operational workflows and integrations to reduce manual effort.",
        "Accelerate modernization using agile delivery across web, mobile, and data platforms.",
    ]
    triggers = [
        "Expansion into new markets or enterprise client segments.",
        "Hiring growth in product/engineering roles.",
        "Launch of new digital products or platform upgrades.",
    ]
    bdm_notes = (
        f"{company} appears active in {sector}. Lead with an efficiency + modernization angle, "
        "focused on faster releases, workflow automation, and scalable engineering support."
    )
    return pain_points, how_help, triggers, bdm_notes


async def fit_node(state: AgentState) -> dict:
    """Execute the sales fit assessment step of the research pipeline.

    Queries the vector store (or falls back to raw crawled text) for passages
    about company size, funding, hiring, and technology stack, then calls the
    LLM to produce a FitAssessment.

    Parameters
    ----------
    state:
        The current ``AgentState``.

    Returns
    -------
    dict
        Partial state update with keys:
        - ``fit_assessment``   — a FitAssessment dataclass instance.
        - ``status_messages``  — full updated list (existing + new messages).
    """
    messages: list[str] = list(state.status_messages)

    start_msg = "Assessing sales fit..."
    messages.append(start_msg)
    logger.info(start_msg)

    # ------------------------------------------------------------------
    # Gather context passages
    # ------------------------------------------------------------------
    context_passages: list[str] = []

    if state.vector_store is not None:
        for query in _FIT_QUERIES:
            try:
                results = await state.vector_store.similarity_search(query, k=4)
                context_passages.extend(results)
            except Exception as exc:  # noqa: BLE001
                logger.warning("fit_node: vector store search failed: %s", exc)
    else:
        # Fallback: use raw text from crawled pages
        logger.info("fit_node: vector store unavailable — using raw crawled text.")
        for page in state.crawled_pages:
            if page.content_markdown:
                context_passages.append(page.content_markdown[:3000])

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique_passages: list[str] = []
    for p in context_passages:
        if p not in seen:
            seen.add(p)
            unique_passages.append(p)

    has_sufficient_data = bool(unique_passages)
    combined_context = "\n\n---\n\n".join(unique_passages[:20]) if unique_passages else ""

    # ------------------------------------------------------------------
    # Build company profile context string
    # ------------------------------------------------------------------
    profile_context = ""
    if state.company_profile is not None:
        cp = state.company_profile
        profile_context = f"""Company Profile:
- Name: {cp.name}
- Industry: {cp.industry or 'Not available'}
- Employee Count: {cp.employee_count or 'Not available'}
- Funding Stage: {cp.funding_stage or 'Not available'}
- Total Funding: {cp.total_funding or 'Not available'}
- Headquarters: {cp.headquarters or 'Not available'}
- Products/Services: {', '.join(cp.products_services) if cp.products_services else 'Not available'}
- Description: {cp.description or 'Not available'}
"""

    # ------------------------------------------------------------------
    # Handle insufficient data case
    # ------------------------------------------------------------------
    if not has_sufficient_data and not profile_context:
        logger.info("fit_node: insufficient data for fit assessment.")
        fit_assessment = FitAssessment(
            level="Weak Fit",
            rationale=(
                "Insufficient data was available to make a meaningful sales fit assessment. "
                "No web content could be retrieved or indexed for this company."
            ),
            pain_points=[],
            how_smallday_can_help=[],
            buying_triggers=[],
            bdm_notes=None,
            missing_data=[
                "Company size and employee count",
                "Funding stage and investment history",
                "Technology stack and tools",
                "Recent hiring activity",
                "Product or service details",
            ],
        )
        messages.append(
            "Warning: insufficient data available for fit assessment — defaulting to Weak Fit."
        )
        return {
            "fit_assessment": fit_assessment,
            "status_messages": messages,
        }

    # ------------------------------------------------------------------
    # Call LLM to produce FitAssessment
    # ------------------------------------------------------------------
    prompt = f"""You are a sales intelligence analyst for SmallDay, a software development company specialising in logistics and supply chain technology.

Evaluate whether the target company is a good fit for SmallDay's services.

{profile_context}

Additional context from web research:
{combined_context if combined_context else "No additional context available."}

Produce a detailed sales fit assessment with ALL of the following fields:

1. level: Exactly one of "Strong Fit", "Potential Fit", or "Weak Fit"
   - Strong Fit: logistics/supply chain company with clear tech gaps, growth signals, or digital transformation needs
   - Potential Fit: some positive signals but missing key information
   - Weak Fit: insufficient data or signals suggest poor fit

2. rationale: A single paragraph explaining the fit level with specific evidence from the data

3. pain_points: A list of 3-5 specific operational or technology pain points the company likely faces
   Examples: "Real-Time Visibility & Tracking", "Manual Booking & Brokerage", "Route Optimization & Costs"

4. how_smallday_can_help: A list of 3-5 specific ways SmallDay can address those pain points
   Examples: "Event-driven microservices for shipment milestones and lifecycle automation",
             "AI-powered BI dashboards for proactive insights",
             "Automated booking platforms and dynamic routing tools"

5. buying_triggers: A list of 2-4 specific signals that indicate this company is ready to buy
   Examples: "Recent Series B funding", "NSE listing driving digital transformation",
             "Expanding to new geographies", "Legacy system migration underway"

6. bdm_notes: A short 1-2 sentence note for the BDM (Business Development Manager) with the key angle for outreach

7. missing_data: A list of data points that would improve the assessment (can be empty if data is sufficient)

Return a JSON object with fields: level, rationale, pain_points, how_smallday_can_help, buying_triggers, bdm_notes, missing_data."""

    fit_assessment: FitAssessment | None = None

    try:
        result = await call_llm(prompt, schema=_FIT_SCHEMA)

        # result may be a dict (from structured output) or a string
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except json.JSONDecodeError:
                logger.warning("fit_node: LLM returned non-JSON string.")
                result = {}

        if isinstance(result, dict):
            level = result.get("level", "Weak Fit")
            rationale = result.get("rationale", "")
            pain_points = result.get("pain_points", [])
            how_smallday_can_help = result.get("how_smallday_can_help", [])
            buying_triggers = result.get("buying_triggers", [])
            bdm_notes = result.get("bdm_notes")
            missing_data = result.get("missing_data", [])
        elif hasattr(result, "level"):
            level = getattr(result, "level", "Weak Fit")
            rationale = getattr(result, "rationale", "")
            pain_points = getattr(result, "pain_points", [])
            how_smallday_can_help = getattr(result, "how_smallday_can_help", [])
            buying_triggers = getattr(result, "buying_triggers", [])
            bdm_notes = getattr(result, "bdm_notes", None)
            missing_data = getattr(result, "missing_data", [])
        else:
            level = "Weak Fit"
            rationale = "Could not parse fit assessment from LLM response."
            pain_points = []
            how_smallday_can_help = []
            buying_triggers = []
            bdm_notes = None
            missing_data = ["LLM response could not be parsed"]

        # Validate level
        if level not in _VALID_LEVELS:
            logger.warning("fit_node: invalid level '%s' from LLM — defaulting to 'Weak Fit'.", level)
            level = "Weak Fit"

        # Ensure rationale is non-empty
        if not rationale:
            rationale = "Insufficient information to provide a detailed rationale."

        # Ensure lists are actually lists
        if not isinstance(pain_points, list):
            pain_points = []
        if not isinstance(how_smallday_can_help, list):
            how_smallday_can_help = []
        if not isinstance(buying_triggers, list):
            buying_triggers = []
        if not isinstance(missing_data, list):
            missing_data = []

        # Backfill sparse model outputs so downstream card fields are useful.
        fallback_pain, fallback_help, fallback_triggers, fallback_bdm = _fallback_fit_content(state)
        if not pain_points:
            pain_points = fallback_pain
        if not how_smallday_can_help:
            how_smallday_can_help = fallback_help
        if not buying_triggers:
            buying_triggers = fallback_triggers
        if not bdm_notes:
            bdm_notes = fallback_bdm

        # When data is insufficient, ensure missing_data is populated
        if level == "Weak Fit" and not pain_points and not missing_data:
            missing_data = [
                "Company size and employee count",
                "Funding stage and investment history",
                "Technology stack and tools",
            ]

        fit_assessment = FitAssessment(
            level=level,
            rationale=rationale,
            pain_points=pain_points,
            how_smallday_can_help=how_smallday_can_help,
            buying_triggers=buying_triggers,
            bdm_notes=bdm_notes,
            missing_data=missing_data,
        )

        logger.info("fit_node: fit assessment complete — level: %s", level)

    except Exception as exc:  # noqa: BLE001
        error_msg = f"fit_node: LLM call failed: {exc}"
        logger.warning(error_msg)
        messages.append(f"Warning: fit assessment failed — {exc}")

        # Return a default Weak Fit with missing data populated
        fit_assessment = FitAssessment(
            level="Weak Fit",
            rationale=f"Fit assessment could not be completed due to an error: {exc}",
            pain_points=[],
            how_smallday_can_help=[],
            buying_triggers=[],
            bdm_notes=None,
            missing_data=[
                "Company size and employee count",
                "Funding stage and investment history",
                "Technology stack and tools",
                "Recent hiring activity",
            ],
        )

    return {
        "fit_assessment": fit_assessment,
        "status_messages": messages,
    }
