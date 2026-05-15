"""
Core data models for the Sales Research Agent.

These dataclasses represent the shared state and domain objects
used throughout the LangGraph pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class CrawledPage:
    """Represents a single web page that has been fetched and extracted."""

    url: str
    content_markdown: str  # clean Markdown from Firecrawl / Crawlee
    source: Literal["firecrawl", "crawlee", "error"]
    http_status: int | None


@dataclass
class CompanyProfile:
    """Structured facts gathered about a target company during a ResearchSession."""

    name: str
    website: str | None
    founding_year: int | None
    headquarters: str | None
    country: str | None
    industry: str | None
    linkedin_industry: str | None        # e.g. "Transportation, Logistics, Supply Chain and Storage"
    is_logistics: bool | None            # True/False/None
    sector_business_type: str | None     # e.g. "FCL/LCL Freight Forwarding"
    employee_count: str | None           # e.g. "50-200"
    indian_employees: str | None         # India-based headcount if available
    funding_stage: str | None
    total_funding: str | None
    revenue: str | None                  # e.g. "$10M ARR", "Not available"
    growth_stage: str | None             # e.g. "Seed", "Scale-up", "Mature"
    tech_stack: list[str] = field(default_factory=list)
    products_services: list[str] = field(default_factory=list)
    description: str | None = None
    linkedin_url: str | None = None


@dataclass
class PersonProfile:
    """Structured facts gathered about a key individual at a target company."""

    full_name: str
    title: str | None
    linkedin_url: str | None
    professional_summary: str | None


@dataclass
class FitAssessment:
    """Sales fit evaluation for a target company."""

    level: Literal["Strong Fit", "Potential Fit", "Weak Fit"]
    rationale: str                       # one paragraph
    pain_points: list[str]               # at least one when data is sufficient
    how_smallday_can_help: list[str]     # specific ways SmallDay can address pain points
    buying_triggers: list[str]           # signals that indicate readiness to buy
    bdm_notes: str | None                # brief BDM-facing notes / talking points
    missing_data: list[str]              # populated when assessment is uncertain


@dataclass
class AgentState:
    """
    The full mutable state passed between nodes in the LangGraph pipeline.

    Each node receives this state, performs its work, and returns a partial
    dict of updated fields.
    """

    # Input
    query: str
    session_id: str

    # Session classification
    session_type: Literal["new", "followup"] = field(default="new")
    active_company: str | None = field(default=None)

    # Search results
    search_urls: list[str] = field(default_factory=list)
    search_snippets: list[str] = field(default_factory=list)

    # Crawled content
    crawled_pages: list[CrawledPage] = field(default_factory=list)
    crawl_errors: list[str] = field(default_factory=list)
    page_summaries: list[str] = field(default_factory=list)

    # Vector store handle (in-memory, per session)
    # Type is QdrantVectorStore at runtime, but typed as Any to avoid a hard
    # import dependency on qdrant-client in this module.
    vector_store: Any | None = field(default=None)

    # Extracted data
    company_profile: CompanyProfile | None = field(default=None)
    person_profiles: list[PersonProfile] = field(default_factory=list)

    # Analysis
    fit_assessment: FitAssessment | None = field(default=None)

    # Output
    sales_brief: str | None = field(default=None)
    status_messages: list[str] = field(default_factory=list)
    error: str | None = field(default=None)
    fast_path: bool = field(default=False)
    confidence_score: float = field(default=0.0)
    timings_ms: dict[str, float] = field(default_factory=dict)
    token_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class ResearchSession:
    """
    Represents a single end-to-end research run triggered by one user query.

    Holds the AgentState for the session and metadata about when it was
    created and completed.
    """

    session_id: str
    company_name: str | None
    company_url: str | None
    state: AgentState
    created_at: float  # Unix timestamp
    completed_at: float | None = field(default=None)
