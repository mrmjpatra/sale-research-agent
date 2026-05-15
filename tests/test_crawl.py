"""
Unit tests for agent/tools/crawl.py — crawl_url() and crawl_urls().

Tests cover:
- Firecrawl success path → CrawledPage with source="firecrawl"
- Firecrawl returns empty content → Crawlee fallback → source="crawlee"
- Firecrawl raises exception → Crawlee fallback → source="crawlee"
- Both Firecrawl and Crawlee fail (exception) → source="error"
- Both Firecrawl and Crawlee return empty content → source="error"
- crawl_urls with mixed results → correct separation into crawled_pages / crawl_errors

Requirements: 2.2, 2.4, 9.2
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from agent.models import CrawledPage
from agent.tools.crawl import crawl_url, crawl_urls


# ---------------------------------------------------------------------------
# crawl_url — Firecrawl success
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_crawl_url_firecrawl_success():
    """When Firecrawl returns non-empty Markdown, source should be 'firecrawl'."""
    markdown = "# Acme Corp\n\nWe build widgets."

    with patch("agent.tools.crawl._crawl_with_firecrawl", new=AsyncMock(return_value=markdown)):
        result = await crawl_url("https://acme.com")

    assert isinstance(result, CrawledPage)
    assert result.source == "firecrawl"
    assert result.content_markdown == markdown
    assert result.url == "https://acme.com"
    assert result.http_status == 200


# ---------------------------------------------------------------------------
# crawl_url — Firecrawl empty → Crawlee fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_crawl_url_firecrawl_empty_falls_back_to_crawlee():
    """When Firecrawl returns empty string, Crawlee should be used as fallback."""
    crawlee_content = "Acme Corp body text from Playwright"

    with (
        patch("agent.tools.crawl._crawl_with_firecrawl", new=AsyncMock(return_value="")),
        patch("agent.tools.crawl._crawl_with_playwright", new=AsyncMock(return_value=crawlee_content)),
    ):
        result = await crawl_url("https://acme.com")

    assert result.source == "crawlee"
    assert result.content_markdown == crawlee_content
    assert result.http_status == 200


# ---------------------------------------------------------------------------
# crawl_url — Firecrawl exception → Crawlee fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_crawl_url_firecrawl_exception_falls_back_to_crawlee():
    """When Firecrawl raises an exception, Crawlee should be used as fallback."""
    crawlee_content = "Fallback content from Playwright"

    with (
        patch(
            "agent.tools.crawl._crawl_with_firecrawl",
            new=AsyncMock(side_effect=RuntimeError("Firecrawl API error")),
        ),
        patch("agent.tools.crawl._crawl_with_playwright", new=AsyncMock(return_value=crawlee_content)),
    ):
        result = await crawl_url("https://acme.com")

    assert result.source == "crawlee"
    assert result.content_markdown == crawlee_content
    assert result.http_status == 200


# ---------------------------------------------------------------------------
# crawl_url — both fail (exceptions)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_crawl_url_both_fail_returns_error_page():
    """When both Firecrawl and Crawlee raise exceptions, source should be 'error'."""
    with (
        patch(
            "agent.tools.crawl._crawl_with_firecrawl",
            new=AsyncMock(side_effect=RuntimeError("Firecrawl down")),
        ),
        patch(
            "agent.tools.crawl._crawl_with_playwright",
            new=AsyncMock(side_effect=RuntimeError("Crawlee down")),
        ),
    ):
        result = await crawl_url("https://acme.com")

    assert result.source == "error"
    assert result.content_markdown == ""
    assert result.http_status is None
    assert result.url == "https://acme.com"


# ---------------------------------------------------------------------------
# crawl_url — both return empty content
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_crawl_url_both_empty_returns_error_page():
    """When both Firecrawl and Crawlee return empty strings, source should be 'error'."""
    with (
        patch("agent.tools.crawl._crawl_with_firecrawl", new=AsyncMock(return_value="")),
        patch("agent.tools.crawl._crawl_with_playwright", new=AsyncMock(return_value="")),
    ):
        result = await crawl_url("https://acme.com")

    assert result.source == "error"
    assert result.content_markdown == ""
    assert result.http_status is None


# ---------------------------------------------------------------------------
# crawl_urls — mixed results
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_crawl_urls_separates_successes_and_failures():
    """crawl_urls should split results into crawled_pages and crawl_errors."""
    success_url = "https://success.com"
    failure_url = "https://failure.com"

    async def fake_crawl_url(url: str) -> CrawledPage:
        if url == success_url:
            return CrawledPage(
                url=url,
                content_markdown="# Success",
                source="firecrawl",
                http_status=200,
            )
        return CrawledPage(url=url, content_markdown="", source="error", http_status=None)

    with patch("agent.tools.crawl.crawl_url", new=fake_crawl_url):
        crawled_pages, crawl_errors = await crawl_urls([success_url, failure_url])

    assert len(crawled_pages) == 1
    assert crawled_pages[0].url == success_url
    assert crawled_pages[0].source == "firecrawl"

    assert len(crawl_errors) == 1
    assert crawl_errors[0] == f"Failed to crawl: {failure_url}"


@pytest.mark.asyncio
async def test_crawl_urls_all_succeed():
    """When all URLs succeed, crawl_errors should be empty."""
    urls = ["https://a.com", "https://b.com"]

    async def fake_crawl_url(url: str) -> CrawledPage:
        return CrawledPage(url=url, content_markdown="content", source="crawlee", http_status=200)

    with patch("agent.tools.crawl.crawl_url", new=fake_crawl_url):
        crawled_pages, crawl_errors = await crawl_urls(urls)

    assert len(crawled_pages) == 2
    assert crawl_errors == []


@pytest.mark.asyncio
async def test_crawl_urls_all_fail():
    """When all URLs fail, crawled_pages should be empty."""
    urls = ["https://a.com", "https://b.com"]

    async def fake_crawl_url(url: str) -> CrawledPage:
        return CrawledPage(url=url, content_markdown="", source="error", http_status=None)

    with patch("agent.tools.crawl.crawl_url", new=fake_crawl_url):
        crawled_pages, crawl_errors = await crawl_urls(urls)

    assert crawled_pages == []
    assert len(crawl_errors) == 2
    assert all("Failed to crawl:" in e for e in crawl_errors)


@pytest.mark.asyncio
async def test_crawl_urls_empty_list():
    """An empty URL list should return two empty lists."""
    crawled_pages, crawl_errors = await crawl_urls([])
    assert crawled_pages == []
    assert crawl_errors == []


@pytest.mark.asyncio
async def test_crawl_urls_error_message_format():
    """Error strings must follow the 'Failed to crawl: {url}' format."""
    url = "https://broken.com"

    async def fake_crawl_url(u: str) -> CrawledPage:
        return CrawledPage(url=u, content_markdown="", source="error", http_status=None)

    with patch("agent.tools.crawl.crawl_url", new=fake_crawl_url):
        _, crawl_errors = await crawl_urls([url])

    assert crawl_errors == [f"Failed to crawl: {url}"]
