"""
Integration tests for the Sales Research Agent.

These tests run the full LangGraph pipeline with all external HTTP calls
stubbed (Tavily, Serper, Firecrawl, Crawlee, Ollama/LLM).

Requirements validated: 5.2, 5.6
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent.graph import run_research
from agent.vector_store import VectorStoreManager


# ---------------------------------------------------------------------------
# Fake data fixtures
# ---------------------------------------------------------------------------

_STRIPE_MARKDOWN = """\
# Stripe — Online Payment Processing

Stripe is a financial infrastructure platform for businesses.
Founded in 2010 by Patrick Collison and John Collison, Stripe is headquartered
in San Francisco, CA.

## About
Stripe provides APIs that allow businesses to accept payments, send payouts,
and manage their businesses online. The company serves millions of businesses
in over 120 countries.

## Leadership
- **Patrick Collison** — Co-Founder & CEO
  LinkedIn: https://www.linkedin.com/in/patrickcollison
  Patrick co-founded Stripe in 2010 and has led the company since inception.

- **John Collison** — Co-Founder & President
  LinkedIn: https://www.linkedin.com/in/johncollison
  John co-founded Stripe and oversees product and engineering.

## Funding
Stripe has raised over $8.7 billion in total funding.
The company was last valued at $50 billion (Series I, 2023).

## Products & Services
- Payment processing APIs
- Stripe Connect (marketplace payments)
- Stripe Billing (subscription management)
- Stripe Radar (fraud detection)
- Stripe Atlas (business incorporation)

## Recent News
- Stripe launched new AI-powered fraud detection features in Q1 2024.
- The company expanded its operations to 15 new markets in 2023.
- Stripe is actively hiring across engineering, sales, and operations.

## Technology Stack
Stripe uses Ruby, Go, and JavaScript extensively.
Infrastructure runs on AWS with heavy use of Kubernetes.
"""

_FAKE_SEARCH_RESULTS = {
    "search_urls": [
        "https://stripe.com",
        "https://stripe.com/about",
        "https://linkedin.com/company/stripe",
    ],
    "search_snippets": [
        "Stripe is a financial infrastructure platform for businesses.",
        "Stripe was founded in 2010 by Patrick and John Collison.",
        "Stripe LinkedIn page — 8,000+ employees.",
    ],
}

# Realistic LLM response for people extraction (JSON mode)
_FAKE_PEOPLE_JSON = {
    "people": [
        {
            "full_name": "Patrick Collison",
            "title": "Co-Founder & CEO",
            "linkedin_url": "https://www.linkedin.com/in/patrickcollison",
            "professional_summary": "Co-founded Stripe in 2010 and has led the company since inception.",
        },
        {
            "full_name": "John Collison",
            "title": "Co-Founder & President",
            "linkedin_url": "https://www.linkedin.com/in/johncollison",
            "professional_summary": "Co-founded Stripe and oversees product and engineering.",
        },
    ]
}

# Realistic LLM response for fit assessment (JSON mode)
_FAKE_FIT_JSON = {
    "level": "Strong Fit",
    "rationale": (
        "Stripe is a high-growth fintech company with over 8,000 employees and $8.7B in "
        "funding. Their active hiring across engineering and operations, combined with a "
        "complex multi-product infrastructure, signals strong demand for productivity and "
        "developer tooling solutions."
    ),
    "pain_points": [
        "Managing rapid engineering team growth across distributed offices",
        "Coordinating complex multi-product releases across 120+ countries",
        "Onboarding new hires efficiently at scale",
    ],
    "missing_data": [],
}

# Realistic LLM response for the final Sales Brief (plain text mode)
_FAKE_SALES_BRIEF = """\
## Company Overview
Stripe is a leading financial infrastructure platform founded in 2010 by Patrick and John
Collison. Headquartered in San Francisco, CA, Stripe serves millions of businesses in over
120 countries with payment processing APIs, subscription billing, fraud detection, and
business incorporation services. The company has raised over $8.7 billion in funding and
was last valued at $50 billion.

## Key People
- **Patrick Collison** — Co-Founder & CEO. Patrick co-founded Stripe in 2010 and has led
  the company since inception. LinkedIn: https://www.linkedin.com/in/patrickcollison
- **John Collison** — Co-Founder & President. John co-founded Stripe and oversees product
  and engineering. LinkedIn: https://www.linkedin.com/in/johncollison

## Recent News & Signals
Stripe launched new AI-powered fraud detection features in Q1 2024 and expanded to 15 new
markets in 2023. The company is actively hiring across engineering, sales, and operations,
signalling continued growth investment.

## Sales Fit Assessment
**Strong Fit.** Stripe is a high-growth fintech company with 8,000+ employees and $8.7B in
funding. Their active hiring and complex multi-product infrastructure signal strong demand
for productivity and developer tooling. Key pain points include managing rapid engineering
team growth, coordinating multi-product releases across 120+ countries, and onboarding new
hires at scale.

## Suggested Talking Points
- Highlight how your solution addresses the challenge of onboarding engineers at scale in a
  fast-growing, distributed team.
- Emphasise integrations with Stripe's existing Ruby/Go/JavaScript stack and AWS/Kubernetes
  infrastructure.
- Reference Stripe's recent expansion to 15 new markets as an opportunity to streamline
  cross-regional operations.
- Discuss how your product can reduce coordination overhead across Stripe's multi-product
  portfolio (Payments, Connect, Billing, Radar, Atlas).
- Mention ROI metrics relevant to fintech companies managing complex compliance requirements.
"""


# ---------------------------------------------------------------------------
# Helper: build a mock call_llm that returns appropriate responses
# ---------------------------------------------------------------------------


def _make_call_llm_mock():
    """Return an AsyncMock for call_llm that returns realistic responses.

    - When schema is not None (structured JSON mode): returns the appropriate
      dict for people or fit nodes.
    - When schema is None (plain text mode): returns the Sales Brief string.
    """

    async def _call_llm(prompt: str, schema=None):
        if schema is None:
            # Plain text mode — used by generate_node and extract_company_profile
            # Detect which node is calling based on prompt content
            if "Sales Brief" in prompt or "five sections" in prompt or "Company Overview" in prompt:
                return _FAKE_SALES_BRIEF
            # extract_company_profile also calls with schema=None — return JSON string
            return json.dumps({
                "name": "Stripe",
                "website": "https://stripe.com",
                "founding_year": 2010,
                "headquarters": "San Francisco, CA",
                "industry": "Financial Technology",
                "employee_count": "8000+",
                "funding_stage": "Series I",
                "total_funding": "$8.7B",
                "products_services": ["Payment APIs", "Stripe Connect", "Stripe Billing"],
                "description": "Financial infrastructure platform for businesses.",
            })
        else:
            # Structured JSON mode — used by people_node, fit_node, classify_query_node
            schema_title = getattr(schema, "get", lambda k, d=None: d)("title", "") if isinstance(schema, dict) else ""
            if isinstance(schema, dict) and schema.get("title") == "PeopleExtraction":
                return _FAKE_PEOPLE_JSON
            if isinstance(schema, dict) and schema.get("title") == "FitAssessment":
                return _FAKE_FIT_JSON
            if isinstance(schema, dict) and schema.get("title") == "QueryClassification":
                return {
                    "session_type": "new",
                    "company_name": "Stripe",
                    "reasoning": "The query is a new company research request.",
                }
            # Fallback for any other structured call
            return {}

    return AsyncMock(side_effect=_call_llm)


# ---------------------------------------------------------------------------
# Test 14.1: End-to-end research run
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_end_to_end_research_run():
    """Run the full LangGraph pipeline for 'Stripe' with all external calls stubbed.

    Validates:
    - Requirements 5.2: Sales Brief contains all five required sections in order.
    - Requirements 5.6: Pipeline completes and delivers the Sales Brief.

    All external HTTP calls (Tavily, Serper, Firecrawl, Crawlee, Ollama/LLM)
    are stubbed so the test runs without any network access.
    """
    call_llm_mock = _make_call_llm_mock()

    # Fake crawl_url: always returns a successful CrawledPage with Stripe content
    async def _fake_crawl_url(url: str):
        from agent.models import CrawledPage
        return CrawledPage(
            url=url,
            content_markdown=_STRIPE_MARKDOWN,
            source="firecrawl",
            http_status=200,
        )

    with (
        # Stub call_llm in every node module that imports it directly
        patch("agent.nodes.classify.call_llm", new=call_llm_mock),
        patch("agent.nodes.people.call_llm", new=call_llm_mock),
        patch("agent.nodes.fit.call_llm", new=call_llm_mock),
        patch("agent.nodes.generate.call_llm", new=call_llm_mock),
        # Also stub in tools (extract_company_profile is called from index_node indirectly)
        patch("agent.tools.extract.call_llm", new=call_llm_mock),
        # Stub the search tool where it is used (search_node imports search_company)
        patch(
            "agent.nodes.search.search_company",
            new=AsyncMock(return_value=_FAKE_SEARCH_RESULTS),
        ),
        # Stub the crawl tool at the node level (crawl_node calls crawl_url directly)
        patch("agent.nodes.crawl.crawl_url", new=AsyncMock(side_effect=_fake_crawl_url)),
    ):
        # Collect all output from the async generator
        output_messages: list[str] = []
        async for message in run_research(query="Stripe", session_id="test-integration-001"):
            output_messages.append(message)

    # The generator must have produced at least one message
    assert output_messages, "run_research yielded no messages"

    # The last message should be the Sales Brief (or a partial brief)
    final_output = output_messages[-1]

    # Must not be a timeout or error message
    assert not final_output.startswith("⚠️ Research timed out"), (
        f"Pipeline timed out unexpectedly. Output: {final_output[:200]}"
    )
    assert "Research completed but no Sales Brief was generated" not in final_output, (
        f"No Sales Brief was generated. All output:\n" + "\n---\n".join(output_messages)
    )

    # Verify all five required sections are present in the final output
    required_sections = [
        "Company Overview",
        "Key People",
        "Recent News & Signals",
        "Sales Fit Assessment",
        "Suggested Talking Points",
    ]

    for section in required_sections:
        assert section in final_output, (
            f"Required section '{section}' not found in Sales Brief.\n"
            f"Final output:\n{final_output}"
        )

    # Verify the sections appear in the correct order
    positions = [final_output.index(section) for section in required_sections]
    assert positions == sorted(positions), (
        f"Sales Brief sections are not in the required order.\n"
        f"Section positions: {dict(zip(required_sections, positions))}"
    )


# ---------------------------------------------------------------------------
# Test 14.2: Tavily → Serper fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tavily_to_serper_fallback(monkeypatch):
    """Verify that Serper is called as a fallback when Tavily raises an HTTP 500 error.

    Validates:
    - Requirement 2.1: The search tool falls back to Serper when Tavily is unavailable.
    - Requirement 9.1: A failed API call is retried once before the fallback is triggered.
    """
    import asyncio
    from unittest.mock import AsyncMock

    from agent.tools.search import search_company

    # Patch asyncio.sleep to avoid the real 5-second retry delay.
    sleep_calls: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    # Stub Tavily to always raise an HTTP 500-like error.
    tavily_call_count = 0

    async def fake_call_tavily(query: str):
        nonlocal tavily_call_count
        tavily_call_count += 1
        raise Exception("HTTP 500: Internal Server Error from Tavily")

    # Stub Serper to return a valid response.
    serper_call_count = 0
    _fake_serper_response = {
        "organic": [
            {"link": "https://stripe.com", "snippet": "Stripe payment platform"},
            {"link": "https://stripe.com/about", "snippet": "About Stripe"},
            {"link": "https://linkedin.com/company/stripe", "snippet": "Stripe on LinkedIn"},
        ]
    }

    async def fake_call_serper(query: str):
        nonlocal serper_call_count
        serper_call_count += 1
        return _fake_serper_response

    monkeypatch.setattr("agent.tools.search._call_tavily", fake_call_tavily)
    monkeypatch.setattr("agent.tools.search._call_serper", fake_call_serper)

    result = await search_company("Stripe")

    # Tavily should have been attempted twice (original attempt + 1 retry per Req 9.1).
    assert tavily_call_count == 2, (
        f"Expected Tavily to be called twice (with retry), got {tavily_call_count}"
    )

    # Serper must have been called as the fallback (Req 2.1).
    assert serper_call_count >= 1, (
        f"Expected Serper to be called as fallback, but it was called {serper_call_count} time(s)"
    )

    # The retry delay sleep should have been triggered once for the Tavily retry.
    assert len(sleep_calls) >= 1, "Expected at least one sleep call for the Tavily retry"

    # The result should contain the Serper data.
    assert result["search_urls"], "Expected non-empty search_urls from Serper fallback"
    assert "https://stripe.com" in result["search_urls"], (
        "Expected Serper result URL 'https://stripe.com' in search_urls"
    )
    assert result["search_snippets"], "Expected non-empty search_snippets from Serper fallback"


# ---------------------------------------------------------------------------
# Test 14.3: Firecrawl → Crawlee fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_firecrawl_to_crawlee_fallback():
    """Verify that Crawlee is invoked as a fallback when Firecrawl returns empty content.

    Validates:
    - Requirement 2.2: The crawl tool falls back to Crawlee when Firecrawl returns
      empty content (not an exception — empty content triggers the fallback path).
    - Requirement 9.2: After a Firecrawl failure/empty result, the system retries
      with Crawlee before giving up.
    """
    from unittest.mock import AsyncMock, patch

    from agent.models import CrawledPage
    from agent.tools.crawl import crawl_url

    crawlee_content = "# Stripe\n\nStripe is a financial infrastructure platform."

    # Track whether Crawlee was actually invoked
    crawlee_mock = AsyncMock(return_value=crawlee_content)

    with (
        # Firecrawl returns empty string — triggers fallback (not an exception)
        patch("agent.tools.crawl._crawl_with_firecrawl", new=AsyncMock(return_value="")),
        # Crawlee returns non-empty content
        patch("agent.tools.crawl._crawl_with_playwright", new=crawlee_mock),
    ):
        result = await crawl_url("https://stripe.com")

    # Crawlee must have been called as the fallback
    crawlee_mock.assert_called_once_with("https://stripe.com")

    # The returned page must reflect the Crawlee source
    assert isinstance(result, CrawledPage)
    assert result.source == "crawlee", (
        f"Expected source='crawlee' but got source='{result.source}'"
    )
    assert result.content_markdown, "Expected non-empty content_markdown from Crawlee fallback"
    assert result.content_markdown == crawlee_content
    assert result.url == "https://stripe.com"
    assert result.http_status == 200


# ---------------------------------------------------------------------------
# Test 14.4: Qdrant fallback — vector_store is None when Qdrant init fails
# ---------------------------------------------------------------------------


def test_qdrant_fallback(caplog):
    """Verify that VectorStoreManager degrades gracefully when Qdrant init fails.

    When the Qdrant client constructor raises an exception:
    - vector_store (_available) must be False (raw-text fallback path is used)
    - A warning must be logged

    Validates: Requirements 7.4
    """
    import logging

    with patch(
        "qdrant_client.QdrantClient",
        side_effect=RuntimeError("Qdrant unavailable — simulated failure"),
    ):
        with caplog.at_level(logging.WARNING, logger="agent.vector_store"):
            vsm = VectorStoreManager(session_id="test-qdrant-fallback-001")

    # The vector store must be marked unavailable (raw-text fallback is used)
    assert vsm._available is False, (
        "Expected _available=False after Qdrant init failure, "
        f"but got _available={vsm._available}"
    )
    assert vsm._client is None, (
        "Expected _client=None after Qdrant init failure"
    )

    # A warning must have been logged
    warning_messages = [
        record.message
        for record in caplog.records
        if record.levelno >= logging.WARNING
    ]
    assert warning_messages, (
        "Expected at least one WARNING log entry when Qdrant init fails, "
        "but no warnings were captured"
    )

    # The warning should mention the failure / fallback
    combined_warnings = " ".join(warning_messages).lower()
    assert any(
        keyword in combined_warnings
        for keyword in ("failed", "unavailable", "fallback", "error")
    ), (
        f"Expected warning to mention failure/fallback, got: {warning_messages}"
    )


# ---------------------------------------------------------------------------
# Test 14.5: Follow-up question within session
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_followup_question_within_session():
    """Verify that a follow-up question queries the vector store, not a new search.

    Simulates a follow-up scenario by calling followup_node directly with a
    pre-populated AgentState that has session_type="followup" and a non-None
    vector_store.

    Validates:
    - Requirement 6.1: Follow-up questions reuse the existing vector store
      (similarity_search is called).
    - Requirement 6.2: No new company search is triggered for follow-up questions
      (search_company is NOT called).
    """
    from agent.nodes.followup import followup_node
    from agent.models import AgentState

    # Build a fake vector store whose similarity_search returns canned passages
    fake_passages = [
        "Stripe was founded in 2010 by Patrick and John Collison.",
        "Stripe has raised over $8.7 billion in total funding.",
        "Stripe serves millions of businesses in over 120 countries.",
    ]
    mock_vector_store = MagicMock()
    mock_vector_store.similarity_search = AsyncMock(return_value=fake_passages)

    # Pre-populate state as if a full research run already completed
    state = AgentState(
        query="What is Stripe's total funding?",
        session_id="test-followup-001",
        session_type="followup",
        active_company="Stripe",
        vector_store=mock_vector_store,
        status_messages=["Research complete for Stripe."],
    )

    fake_answer = "Stripe has raised over $8.7 billion in total funding."

    with (
        patch("agent.nodes.followup.call_llm", new=AsyncMock(return_value=fake_answer)),
        patch("agent.nodes.followup.search_company") as mock_search_company,
    ):
        result = await followup_node(state)

    # The vector store must have been queried
    mock_vector_store.similarity_search.assert_called_once_with(
        "What is Stripe's total funding?", k=8
    )

    # No new company search should have been triggered
    mock_search_company.assert_not_called()

    # The result should contain the LLM's answer as the sales_brief
    assert result.get("sales_brief") == fake_answer, (
        f"Expected sales_brief={fake_answer!r}, got {result.get('sales_brief')!r}"
    )

    # Status messages should be updated
    assert "status_messages" in result
    assert len(result["status_messages"]) > 0


# ---------------------------------------------------------------------------
# Test 14.6: New company query mid-session creates a fresh session
# ---------------------------------------------------------------------------


def test_new_company_query_creates_fresh_session():
    """Verify that querying a new company mid-session creates a fresh ResearchSession.

    Simulates a user who first researches "Stripe", then submits a query about
    a different company ("Notion") within the same chat session.  The
    SessionManager must discard the old session and return a brand-new
    ResearchSession with empty AgentState — no Stripe data should carry over.

    Validates: Requirement 6.4
    """
    from chat.session_manager import SessionManager
    from agent.models import AgentState, CrawledPage

    manager = SessionManager()
    session_id = "test-session-mid-switch-001"

    # ------------------------------------------------------------------
    # Step 1: Create and populate a session for "Stripe"
    # ------------------------------------------------------------------
    stripe_session = manager.create_session(
        session_id=session_id,
        query="Stripe",
        company_name="Stripe",
    )

    # Simulate a completed research run by populating the AgentState
    stripe_state = AgentState(
        query="Stripe",
        session_id=session_id,
        active_company="Stripe",
        session_type="new",
        search_urls=[
            "https://stripe.com",
            "https://stripe.com/about",
        ],
        search_snippets=["Stripe is a financial infrastructure platform."],
        crawled_pages=[
            CrawledPage(
                url="https://stripe.com",
                content_markdown="# Stripe\n\nStripe is a payments company.",
                source="firecrawl",
                http_status=200,
            )
        ],
        sales_brief="## Company Overview\nStripe is a leading fintech company.",
        status_messages=["Research complete for Stripe."],
    )
    manager.update_session_state(session_id, stripe_state)

    # Confirm the Stripe session is stored and has data
    stored = manager.get_session(session_id)
    assert stored is not None
    assert stored.company_name == "Stripe"
    assert stored.state.search_urls, "Stripe session should have search_urls"
    assert stored.state.crawled_pages, "Stripe session should have crawled_pages"
    assert stored.state.sales_brief, "Stripe session should have a sales_brief"

    stripe_session_id_before = id(stored)

    # ------------------------------------------------------------------
    # Step 2: Submit a new query for "Notion" (different company)
    # ------------------------------------------------------------------
    notion_session = manager.create_session(
        session_id=session_id,
        query="Notion",
        company_name="Notion",
    )

    # ------------------------------------------------------------------
    # Step 3: Verify a fresh session was created
    # ------------------------------------------------------------------

    # The returned session must be a different object
    assert notion_session is not stripe_session, (
        "create_session should return a new ResearchSession object, not the old one"
    )

    # The stored session must now be the Notion session
    current_session = manager.get_session(session_id)
    assert current_session is notion_session, (
        "SessionManager should store the new Notion session, not the old Stripe one"
    )

    # Company name must reflect Notion
    assert current_session.company_name == "Notion", (
        f"Expected company_name='Notion', got {current_session.company_name!r}"
    )

    # ------------------------------------------------------------------
    # Step 4: Verify the new session has empty/fresh AgentState
    # ------------------------------------------------------------------
    new_state = notion_session.state

    assert new_state.search_urls == [], (
        f"New session should have empty search_urls, got {new_state.search_urls}"
    )
    assert new_state.crawled_pages == [], (
        f"New session should have empty crawled_pages, got {new_state.crawled_pages}"
    )
    assert new_state.sales_brief is None, (
        f"New session should have no sales_brief, got {new_state.sales_brief!r}"
    )
    assert new_state.search_snippets == [], (
        f"New session should have empty search_snippets, got {new_state.search_snippets}"
    )
    assert new_state.person_profiles == [], (
        f"New session should have empty person_profiles, got {new_state.person_profiles}"
    )
    assert new_state.company_profile is None, (
        f"New session should have no company_profile, got {new_state.company_profile}"
    )
    assert new_state.fit_assessment is None, (
        f"New session should have no fit_assessment, got {new_state.fit_assessment}"
    )
    assert new_state.error is None, (
        f"New session should have no error, got {new_state.error!r}"
    )

    # The new state's query should be for Notion, not Stripe
    assert new_state.query == "Notion", (
        f"New session query should be 'Notion', got {new_state.query!r}"
    )

    # completed_at should be None (session not yet finished)
    assert notion_session.completed_at is None, (
        f"New session should not be marked completed, got completed_at={notion_session.completed_at}"
    )
