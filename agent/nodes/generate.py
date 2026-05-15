"""
Generate node for the Sales Research Agent LangGraph pipeline.

Assembles the final prompt from company_profile, person_profiles,
fit_assessment, and retrieved context passages, then calls the LLM to
produce a structured Sales Intelligence Card matching the SmallDay format.

Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 9.3
"""

from __future__ import annotations

import logging

from agent.llm import call_llm
from agent.models import AgentState, CompanyProfile, FitAssessment, PersonProfile

logger = logging.getLogger(__name__)

_MAX_WORDS = 1200

# The exact fields required in the output card
_REQUIRED_FIELDS = [
    "Company",
    "Location",
    "Country",
    "Size",
    "Sector / Business Type",
    "Is Logistics?",
    "Correct LinkedIn Industry",
    "SmallDay Fit",
    "BDM Notes",
    "LinkedIn URL",
    "Pain Points",
    "How SmallDay Can Help",
    "Revenue",
    "Growth Stage",
    "Tech Stack",
    "Indian Employees",
    "Buying Triggers",
]

_GENERATE_QUERIES = [
    "recent news funding product launch hiring",
    "company overview description products services",
    "technology stack tools infrastructure",
]


def _yn_adj(value: object) -> str:
    """Normalize logistics classification to YES/NO/ADJACENT/Not available."""
    if value is None:
        return "Not available"
    s = str(value).strip().lower()
    if not s:
        return "Not available"
    if s in {"yes", "true", "1"}:
        return "YES"
    if s in {"no", "false", "0"}:
        return "NO"
    if "adjacent" in s:
        return "ADJACENT"
    return str(value).strip()


def _na(value: object) -> str:
    """Return the value as a string, or 'Not available' if it is None/empty."""
    if value is None:
        return "Not available"
    s = str(value).strip()
    if s.lower() in {"unknown", "n/a", "na", "null", "none", "not known"}:
        return "Not available"
    return s if s else "Not available"


def _fit_to_card_level(value: object) -> str:
    """Map internal fit labels to card labels (High/Medium/Low)."""
    s = _na(value).lower()
    if s == "strong fit":
        return "High"
    if s == "potential fit":
        return "Medium"
    if s == "weak fit":
        return "Low"
    if s in {"high", "medium", "low"}:
        return s.capitalize()
    return "Not available"


def _format_company_profile(cp: CompanyProfile | None) -> str:
    if cp is None:
        return "Company profile: Not available"
    products = ", ".join(cp.products_services) if cp.products_services else "Not available"
    tech = ", ".join(cp.tech_stack) if cp.tech_stack else "Not available"
    return f"""Company Profile:
- Name: {_na(cp.name)}
- Website: {_na(cp.website)}
- LinkedIn URL: {_na(cp.linkedin_url)}
- Founding Year: {_na(cp.founding_year)}
- Headquarters: {_na(cp.headquarters)}
- Country: {_na(cp.country)}
- Industry: {_na(cp.industry)}
- LinkedIn Industry: {_na(cp.linkedin_industry)}
- Is Logistics: {_na(cp.is_logistics)}
- Sector / Business Type: {_na(cp.sector_business_type)}
- Employee Count: {_na(cp.employee_count)}
- Indian Employees: {_na(cp.indian_employees)}
- Funding Stage: {_na(cp.funding_stage)}
- Total Funding: {_na(cp.total_funding)}
- Revenue: {_na(cp.revenue)}
- Growth Stage: {_na(cp.growth_stage)}
- Tech Stack: {tech}
- Products/Services: {products}
- Description: {_na(cp.description)}"""


def _format_person_profiles(profiles: list[PersonProfile]) -> str:
    if not profiles:
        return "Key People: Not available"
    lines = ["Key People:"]
    for i, p in enumerate(profiles, 1):
        lines.append(f"  {i}. {_na(p.full_name)} — {_na(p.title)}")
        lines.append(f"     LinkedIn: {_na(p.linkedin_url)}")
    return "\n".join(lines)


def _format_fit_assessment(fa: FitAssessment | None) -> str:
    if fa is None:
        return "Sales Fit Assessment: Not available"
    pain_points_str = "\n".join(f"  {i+1}. {pp}" for i, pp in enumerate(fa.pain_points)) if fa.pain_points else "  Not available"
    help_str = "\n".join(f"  - {h}" for h in fa.how_smallday_can_help) if fa.how_smallday_can_help else "  Not available"
    triggers_str = "\n".join(f"  - {t}" for t in fa.buying_triggers) if fa.buying_triggers else "  Not available"
    return f"""Fit Assessment:
- SmallDay Fit: {_na(fa.level)}
- BDM Notes: {_na(fa.bdm_notes)}
- Pain Points:
{pain_points_str}
- How SmallDay Can Help:
{help_str}
- Buying Triggers:
{triggers_str}"""


def _render_fixed_card(state: AgentState) -> str:
    """Render the exact required card from structured state values."""
    cp = state.company_profile
    fa = state.fit_assessment

    company = _na(cp.name) if cp else "Not available"
    if company == "Not available":
        company = _na(state.active_company)
    location = _na(cp.headquarters) if cp else "Not available"
    country = _na(cp.country) if cp else "Not available"
    size = _na(cp.employee_count) if cp else "Not available"
    sector = _na(cp.sector_business_type) if cp else "Not available"
    is_logistics = _yn_adj(cp.is_logistics) if cp else "Not available"
    linkedin_industry = _na(cp.linkedin_industry) if cp else "Not available"
    linkedin_url = _na(cp.linkedin_url) if cp else "Not available"
    revenue = _na(cp.revenue) if cp else "Not available"
    growth_stage = _na(cp.growth_stage) if cp else "Not available"
    tech_stack = ", ".join(cp.tech_stack) if (cp and cp.tech_stack) else "Not available"
    indian_employees = _na(cp.indian_employees) if cp else "Not available"

    fit_level = _fit_to_card_level(fa.level) if fa else "Not available"
    bdm_notes = _na(fa.bdm_notes) if fa else "Not available"
    pain_points = fa.pain_points if (fa and fa.pain_points) else []
    smallday_help = fa.how_smallday_can_help if (fa and fa.how_smallday_can_help) else []
    triggers = fa.buying_triggers if (fa and fa.buying_triggers) else []

    pain_lines = [f"{i+1}. {pp}" for i, pp in enumerate(pain_points[:3])]
    while len(pain_lines) < 3:
        pain_lines.append(f"{len(pain_lines)+1}. Not available")

    help_lines = [f"- {item}" for item in smallday_help[:3]]
    while len(help_lines) < 3:
        help_lines.append("- Not available")

    buying_triggers = ", ".join(triggers) if triggers else "Not available"

    return (
        f"**Company:** {company}\n"
        f"**Location:** {location}\n"
        f"**Country:** {country}\n"
        f"**Size:** {size}\n"
        f"**Sector / Business Type:** {sector}\n"
        f"**Is Logistics?:** {is_logistics}\n"
        f"**Correct LinkedIn Industry:** {linkedin_industry}\n"
        f"**SmallDay Fit:** {fit_level}\n"
        f"**BDM Notes:** {bdm_notes}\n"
        f"**LinkedIn URL:** {linkedin_url}\n"
        f"**Pain Points:**\n"
        f"{pain_lines[0]}\n"
        f"{pain_lines[1]}\n"
        f"{pain_lines[2]}\n"
        f"**How SmallDay Can Help:**\n"
        f"{help_lines[0]}\n"
        f"{help_lines[1]}\n"
        f"{help_lines[2]}\n"
        f"**Revenue:** {revenue}\n"
        f"**Growth Stage:** {growth_stage}\n"
        f"**Tech Stack:** {tech_stack}\n"
        f"**Indian Employees:** {indian_employees}\n"
        f"**Buying Triggers:** {buying_triggers}"
    )


async def generate_node(state: AgentState) -> dict:
    """Generate the Sales Intelligence Card for the researched company."""
    messages: list[str] = list(state.status_messages)

    start_msg = "Generating sales intelligence card..."
    messages.append(start_msg)
    logger.info(start_msg)

    # ------------------------------------------------------------------
    # Retrieve context from vector store
    # ------------------------------------------------------------------
    context_passages: list[str] = []

    if state.vector_store is not None:
        for query in _GENERATE_QUERIES:
            try:
                results = await state.vector_store.similarity_search(query, k=4)
                context_passages.extend(results)
            except Exception as exc:  # noqa: BLE001
                logger.warning("generate_node: vector store search failed: %s", exc)
    else:
        logger.info("generate_node: vector store unavailable — using raw crawled text.")
        for page in state.crawled_pages:
            if page.content_markdown:
                context_passages.append(page.content_markdown[:2000])

    seen: set[str] = set()
    unique_passages: list[str] = []
    for p in context_passages:
        if p not in seen:
            seen.add(p)
            unique_passages.append(p)

    combined_context = "\n\n---\n\n".join(unique_passages[:12]) if unique_passages else "No additional context available."

    # ------------------------------------------------------------------
    # Assemble prompt
    # ------------------------------------------------------------------
    company_section = _format_company_profile(state.company_profile)
    people_section = _format_person_profiles(state.person_profiles)
    fit_section = _format_fit_assessment(state.fit_assessment)

    prompt = f"""You are a sales intelligence analyst. Output ONLY a Sales Intelligence Card with the exact fields below. Nothing else — no introduction, no headings, no extra sections, no notes.

Fill every field using the research data provided. If a value is genuinely unknown, write "Not available".

**Company:** [company name]
**Location:** [city, state/region]
**Country:** [country]
**Size:** [number of employees]
**Sector / Business Type:** [e.g. FCL/LCL Freight Forwarding, Cold Chain Logistics, IT Services, Freight Tech SaaS]
**Is Logistics?:** [YES / NO / ADJACENT]
**Correct LinkedIn Industry:** [exact LinkedIn industry label]
**SmallDay Fit:** [High / Medium / Low]
**BDM Notes:** [1-2 sentence outreach angle]
**LinkedIn URL:** [LinkedIn company URL]
**Pain Points:**
1. [pain point]
2. [pain point]
3. [pain point]
**How SmallDay Can Help:**
- [solution]
- [solution]
- [solution]
**Revenue:** [estimated revenue or Not available]
**Growth Stage:** [Early Stage / Growth / Scale-up / Mature / Public]
**Tech Stack:** [comma-separated technologies]
**Indian Employees:** [India-based headcount]
**Buying Triggers:** [comma-separated buying signals]

STOP after Buying Triggers. Do not add any text after the card.

---
RESEARCH DATA:

{company_section}

{people_section}

{fit_section}

Additional Context:
{combined_context}
---"""

    # ------------------------------------------------------------------
    # Call LLM
    # ------------------------------------------------------------------
    try:
        sales_brief = await call_llm(prompt)

        if not isinstance(sales_brief, str):
            sales_brief = str(sales_brief)

        # Strip Qwen3 <think>...</think> reasoning block if present
        if "<think>" in sales_brief:
            think_end = sales_brief.find("</think>")
            if think_end != -1:
                sales_brief = sales_brief[think_end + len("</think>"):].strip()

        # Strip any preamble before the card — find the first **Company:** line.
        # If missing entirely, the model did not follow format; use deterministic fallback.
        company_idx = -1
        for marker in ("**Company:**", "**Company**:"):
            idx = sales_brief.find(marker)
            if idx != -1:
                company_idx = idx
                break
        if company_idx > 0:
            sales_brief = sales_brief[company_idx:].strip()
        elif company_idx == -1:
            logger.warning("generate_node: model output missing Company marker; using fixed fallback card.")
            sales_brief = _render_fixed_card(state)

        # Ensure all required fields are present; append placeholder if missing
        for field in _REQUIRED_FIELDS:
            if f"**{field}:**" not in sales_brief and f"**{field}**:" not in sales_brief:
                logger.warning("generate_node: field '%s' missing — appending placeholder.", field)
                sales_brief += f"\n**{field}:** Not available"

        logger.info("generate_node: Sales Intelligence Card generated (%d words).", len(sales_brief.split()))

        return {
            "sales_brief": sales_brief,
            "status_messages": messages,
        }

    except Exception as exc:  # noqa: BLE001
        error_msg = f"Failed to generate Sales Intelligence Card: {exc}. Please retry your query."
        logger.error("generate_node: LLM call failed: %s", exc)
        messages.append(f"Error: {error_msg}")
        return {
            "error": error_msg,
            "status_messages": messages,
        }
