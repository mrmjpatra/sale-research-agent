"""
Unit tests for agent/tools/extract.py — extract_company_profile().

Tests cover:
- LLM extraction success path → all fields populated from LLM response
- LLM returns null fields → regex heuristics fill in founding_year, employee_count,
  total_funding, funding_stage
- LLM call raises exception → regex heuristics used as fallback
- Pages with source="error" or empty content are skipped
- No valid pages → returns CompanyProfile with name="Unknown" and all nulls
- Combined text is truncated to _MAX_CONTEXT_CHARS
- products_services defaults to empty list when absent

Requirements: 2.3
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import pytest

from agent.models import CompanyProfile, CrawledPage
from agent.tools.extract import (
    _regex_employee_count,
    _regex_founding_year,
    _regex_funding_stage,
    _regex_total_funding,
    extract_company_profile,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_page(
    content: str,
    url: str = "https://example.com",
    source: str = "firecrawl",
    http_status: int | None = 200,
) -> CrawledPage:
    return CrawledPage(
        url=url,
        content_markdown=content,
        source=source,  # type: ignore[arg-type]
        http_status=http_status,
    )


def _llm_json(**kwargs) -> str:
    """Return a JSON string suitable for the LLM mock to return."""
    defaults = {
        "name": None,
        "website": None,
        "founding_year": None,
        "headquarters": None,
        "industry": None,
        "employee_count": None,
        "funding_stage": None,
        "total_funding": None,
        "products_services": [],
        "description": None,
    }
    defaults.update(kwargs)
    return json.dumps(defaults)


# ---------------------------------------------------------------------------
# Regex heuristic unit tests
# ---------------------------------------------------------------------------


class TestRegexFoundingYear:
    def test_founded_in(self):
        assert _regex_founding_year("Founded in 2012 in San Francisco") == 2012

    def test_established_in(self):
        assert _regex_founding_year("Established in 1998.") == 1998

    def test_since(self):
        assert _regex_founding_year("Serving customers since 2005.") == 2005

    def test_incorporated_in(self):
        assert _regex_founding_year("Incorporated in 2020.") == 2020

    def test_present_range(self):
        assert _regex_founding_year("Acme Corp (2015 - present)") == 2015

    def test_no_match(self):
        assert _regex_founding_year("No year information here.") is None

    def test_out_of_range_year_ignored(self):
        # Year 1700 is before 1800 — should be ignored.
        assert _regex_founding_year("Founded in 1700") is None


class TestRegexEmployeeCount:
    def test_range_employees(self):
        assert _regex_employee_count("We have 50-200 employees worldwide.") == "50-200"

    def test_single_count_employees(self):
        assert _regex_employee_count("Over 500 employees globally.") == "500"

    def test_employees_label(self):
        assert _regex_employee_count("Employees: 100-500") == "100-500"

    def test_team_of(self):
        assert _regex_employee_count("A team of 30 engineers.") == "30"

    def test_no_match(self):
        assert _regex_employee_count("No headcount info here.") is None


class TestRegexTotalFunding:
    def test_raised_dollars(self):
        assert _regex_total_funding("The company raised $10M in its latest round.") == "$10M"

    def test_total_funding_label(self):
        assert _regex_total_funding("Total Funding: $2.5B") == "$2.5B"

    def test_funding_label(self):
        assert _regex_total_funding("Funding: $500K") == "$500K"

    def test_no_match(self):
        assert _regex_total_funding("No funding information available.") is None


class TestRegexFundingStage:
    def test_series_a(self):
        assert _regex_funding_stage("Closed a Series A round last year.") == "Series A"

    def test_series_b(self):
        assert _regex_funding_stage("Announced Series B funding.") == "Series B"

    def test_seed(self):
        assert _regex_funding_stage("Completed a Seed round in 2021.") == "Seed"

    def test_pre_seed(self):
        assert _regex_funding_stage("Pre-Seed funding secured.") == "Pre-Seed"

    def test_ipo(self):
        assert _regex_funding_stage("The company completed its IPO in 2019.") == "IPO"

    def test_no_match(self):
        assert _regex_funding_stage("No funding stage mentioned.") is None


# ---------------------------------------------------------------------------
# extract_company_profile — LLM success path
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_extract_llm_success_all_fields():
    """When LLM returns all fields, CompanyProfile should be fully populated."""
    llm_response = _llm_json(
        name="Acme Corp",
        website="https://acme.com",
        founding_year=2012,
        headquarters="San Francisco, CA",
        industry="SaaS",
        employee_count="50-200",
        funding_stage="Series B",
        total_funding="$25M",
        products_services=["Widget API", "Dashboard Pro"],
        description="Acme Corp builds widgets for enterprises.",
    )

    pages = [_make_page("# Acme Corp\n\nFounded in 2012. Series B. 50-200 employees.")]

    with patch("agent.tools.extract.call_llm", new=AsyncMock(return_value=llm_response)):
        profile = await extract_company_profile(pages)

    assert isinstance(profile, CompanyProfile)
    assert profile.name == "Acme Corp"
    assert profile.website == "https://acme.com"
    assert profile.founding_year == 2012
    assert profile.headquarters == "San Francisco, CA"
    assert profile.industry == "SaaS"
    assert profile.employee_count == "50-200"
    assert profile.funding_stage == "Series B"
    assert profile.total_funding == "$25M"
    assert profile.products_services == ["Widget API", "Dashboard Pro"]
    assert profile.description == "Acme Corp builds widgets for enterprises."


# ---------------------------------------------------------------------------
# extract_company_profile — regex fallback for null LLM fields
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_extract_regex_fallback_for_null_fields():
    """When LLM returns null for founding_year/employee_count/funding, regex fills them in."""
    llm_response = _llm_json(
        name="Beta Inc",
        website="https://beta.io",
        # All numeric/funding fields are null — regex should fill them.
        founding_year=None,
        employee_count=None,
        funding_stage=None,
        total_funding=None,
    )

    content = (
        "Beta Inc was Founded in 2015. "
        "We have 100-500 employees. "
        "We raised $5M in our Series A round."
    )
    pages = [_make_page(content)]

    with patch("agent.tools.extract.call_llm", new=AsyncMock(return_value=llm_response)):
        profile = await extract_company_profile(pages)

    assert profile.founding_year == 2015
    assert profile.employee_count == "100-500"
    assert profile.total_funding == "$5M"
    assert profile.funding_stage == "Series A"


# ---------------------------------------------------------------------------
# extract_company_profile — LLM exception → full regex fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_extract_llm_exception_falls_back_to_regex():
    """When LLM raises an exception, regex heuristics should still extract data."""
    content = (
        "Gamma Ltd. Founded in 2018. "
        "50-200 employees. "
        "Raised $3M Seed round."
    )
    pages = [_make_page(content)]

    with patch(
        "agent.tools.extract.call_llm",
        new=AsyncMock(side_effect=RuntimeError("LLM unavailable")),
    ):
        profile = await extract_company_profile(pages)

    # Name defaults to "Unknown" when LLM fails.
    assert profile.name == "Unknown"
    assert profile.founding_year == 2018
    assert profile.employee_count == "50-200"
    assert profile.total_funding == "$3M"
    assert profile.funding_stage == "Seed"


# ---------------------------------------------------------------------------
# extract_company_profile — error pages are skipped
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_extract_skips_error_pages():
    """Pages with source='error' should be ignored."""
    good_page = _make_page("# Good Page\nFounded in 2010.", source="firecrawl")
    error_page = _make_page("This should be ignored.", source="error")

    llm_response = _llm_json(name="Good Co", founding_year=2010)

    with patch("agent.tools.extract.call_llm", new=AsyncMock(return_value=llm_response)) as mock_llm:
        profile = await extract_company_profile([good_page, error_page])

    # LLM should have been called (good page was present).
    mock_llm.assert_called_once()
    assert profile.name == "Good Co"
    assert profile.founding_year == 2010


@pytest.mark.asyncio
async def test_extract_skips_empty_content_pages():
    """Pages with empty content_markdown should be ignored."""
    empty_page = _make_page("", source="firecrawl")
    whitespace_page = _make_page("   \n\t  ", source="crawlee")
    good_page = _make_page("# Real Content\nFounded in 2020.", source="firecrawl")

    llm_response = _llm_json(name="Real Co", founding_year=2020)

    with patch("agent.tools.extract.call_llm", new=AsyncMock(return_value=llm_response)):
        profile = await extract_company_profile([empty_page, whitespace_page, good_page])

    assert profile.name == "Real Co"


# ---------------------------------------------------------------------------
# extract_company_profile — no valid pages
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_extract_no_valid_pages_returns_unknown_profile():
    """When all pages are errors or empty, return a profile with name='Unknown' and all nulls."""
    pages = [
        _make_page("", source="error"),
        _make_page("", source="firecrawl"),
    ]

    profile = await extract_company_profile(pages)

    assert profile.name == "Unknown"
    assert profile.website is None
    assert profile.founding_year is None
    assert profile.headquarters is None
    assert profile.industry is None
    assert profile.employee_count is None
    assert profile.funding_stage is None
    assert profile.total_funding is None
    assert profile.products_services == []
    assert profile.description is None


@pytest.mark.asyncio
async def test_extract_empty_list_returns_unknown_profile():
    """An empty crawled_pages list should return a profile with name='Unknown'."""
    profile = await extract_company_profile([])

    assert profile.name == "Unknown"
    assert profile.founding_year is None


# ---------------------------------------------------------------------------
# extract_company_profile — text truncation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_extract_truncates_combined_text():
    """Combined text should be truncated to _MAX_CONTEXT_CHARS characters."""
    from agent.tools.extract import _MAX_CONTEXT_CHARS

    # Create a page with content much larger than the budget.
    large_content = "A" * (_MAX_CONTEXT_CHARS * 3)
    pages = [_make_page(large_content)]

    captured_prompts: list[str] = []

    async def capture_llm(prompt: str, schema=None):
        captured_prompts.append(prompt)
        return _llm_json(name="Truncated Co")

    with patch("agent.tools.extract.call_llm", new=capture_llm):
        await extract_company_profile(pages)

    assert len(captured_prompts) == 1
    # The prompt contains the combined text; verify it doesn't exceed the budget
    # by checking the "A" characters in the prompt are at most _MAX_CONTEXT_CHARS.
    a_count = captured_prompts[0].count("A")
    assert a_count <= _MAX_CONTEXT_CHARS


# ---------------------------------------------------------------------------
# extract_company_profile — products_services defaults
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_extract_products_services_empty_when_absent():
    """When LLM returns null or empty list for products_services, default to []."""
    llm_response = _llm_json(name="Delta Corp", products_services=None)
    pages = [_make_page("# Delta Corp")]

    with patch("agent.tools.extract.call_llm", new=AsyncMock(return_value=llm_response)):
        profile = await extract_company_profile(pages)

    assert profile.products_services == []


@pytest.mark.asyncio
async def test_extract_products_services_populated():
    """When LLM returns a list for products_services, it should be preserved."""
    llm_response = _llm_json(
        name="Epsilon Ltd",
        products_services=["Product A", "Service B", "Platform C"],
    )
    pages = [_make_page("# Epsilon Ltd")]

    with patch("agent.tools.extract.call_llm", new=AsyncMock(return_value=llm_response)):
        profile = await extract_company_profile(pages)

    assert profile.products_services == ["Product A", "Service B", "Platform C"]


# ---------------------------------------------------------------------------
# extract_company_profile — multiple pages are combined
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_extract_combines_multiple_pages():
    """Content from multiple valid pages should be combined and sent to the LLM."""
    page1 = _make_page("# Zeta Corp\nFounded in 2008.", url="https://zeta.com/about")
    page2 = _make_page("## Products\nZeta Widget, Zeta Dashboard.", url="https://zeta.com/products")

    captured_prompts: list[str] = []

    async def capture_llm(prompt: str, schema=None):
        captured_prompts.append(prompt)
        return _llm_json(name="Zeta Corp")

    with patch("agent.tools.extract.call_llm", new=capture_llm):
        await extract_company_profile([page1, page2])

    assert len(captured_prompts) == 1
    # Both page URLs should appear in the prompt.
    assert "https://zeta.com/about" in captured_prompts[0]
    assert "https://zeta.com/products" in captured_prompts[0]


# ---------------------------------------------------------------------------
# extract_company_profile — LLM returns non-JSON text
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_extract_llm_non_json_falls_back_to_regex():
    """When LLM returns non-JSON text, regex heuristics should still run."""
    content = "Eta Inc. Founded in 2003. 200-1000 employees."
    pages = [_make_page(content)]

    with patch(
        "agent.tools.extract.call_llm",
        new=AsyncMock(return_value="Sorry, I cannot extract that information."),
    ):
        profile = await extract_company_profile(pages)

    # Regex should still find the founding year and employee count.
    assert profile.founding_year == 2003
    assert profile.employee_count == "200-1000"
