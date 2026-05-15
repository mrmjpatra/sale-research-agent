"""
Unit tests for agent/tools/search.py — search_company().

Tests cover:
- Tavily returns ≥ 3 results → used directly, Serper not called
- Tavily returns < 3 results → Serper fallback triggered, results merged
- Tavily raises exception → retry once after ≥ 5 s, then fall back to Serper
- Serper raises exception → retry once after ≥ 5 s, then marked unavailable
- Both sources unavailable → empty lists returned
- URL deduplication when merging Tavily + Serper results

Requirements: 2.1, 9.1
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch, call

import pytest

from agent.tools.search import (
    search_company,
    _parse_tavily_results,
    _parse_serper_results,
    _try_with_retry,
    _RETRY_DELAY_SECONDS,
    _TAVILY_MIN_RESULTS,
)


# ---------------------------------------------------------------------------
# Helper factories
# ---------------------------------------------------------------------------


def _make_tavily_results(n: int, base_url: str = "https://tavily.com/result") -> list[dict]:
    return [
        {"url": f"{base_url}/{i}", "content": f"Tavily snippet {i}"}
        for i in range(n)
    ]


def _make_serper_response(n: int, base_url: str = "https://serper.com/result") -> dict:
    return {
        "organic": [
            {"link": f"{base_url}/{i}", "snippet": f"Serper snippet {i}"}
            for i in range(n)
        ]
    }


# ---------------------------------------------------------------------------
# _parse_tavily_results
# ---------------------------------------------------------------------------


def test_parse_tavily_results_extracts_urls_and_snippets():
    raw = [
        {"url": "https://example.com", "content": "Example content"},
        {"url": "https://other.com", "content": "Other content"},
    ]
    result = _parse_tavily_results(raw)
    assert result["search_urls"] == ["https://example.com", "https://other.com"]
    assert result["search_snippets"] == ["Example content", "Other content"]


def test_parse_tavily_results_empty():
    assert _parse_tavily_results([]) == {"search_urls": [], "search_snippets": []}


def test_parse_tavily_results_missing_fields():
    raw = [{"url": "https://example.com"}]  # no content
    result = _parse_tavily_results(raw)
    assert result["search_urls"] == ["https://example.com"]
    assert result["search_snippets"] == []


# ---------------------------------------------------------------------------
# _parse_serper_results
# ---------------------------------------------------------------------------


def test_parse_serper_results_extracts_organic():
    raw = {
        "organic": [
            {"link": "https://a.com", "snippet": "Snippet A"},
            {"link": "https://b.com", "snippet": "Snippet B"},
        ]
    }
    result = _parse_serper_results(raw)
    assert result["search_urls"] == ["https://a.com", "https://b.com"]
    assert result["search_snippets"] == ["Snippet A", "Snippet B"]


def test_parse_serper_results_empty():
    assert _parse_serper_results({}) == {"search_urls": [], "search_snippets": []}


# ---------------------------------------------------------------------------
# _try_with_retry
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_try_with_retry_succeeds_on_first_attempt():
    """No retry should occur when the first call succeeds."""
    call_count = 0

    async def factory():
        nonlocal call_count
        call_count += 1
        return "ok"

    result = await _try_with_retry(factory, "TestSource")
    assert result == "ok"
    assert call_count == 1


@pytest.mark.asyncio
async def test_try_with_retry_retries_once_on_failure(monkeypatch):
    """On first failure, exactly one retry should occur after the delay."""
    call_count = 0
    sleep_calls: list[float] = []

    async def fake_sleep(delay: float):
        sleep_calls.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    async def factory():
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise RuntimeError("first failure")
        return "recovered"

    result = await _try_with_retry(factory, "TestSource")
    assert result == "recovered"
    assert call_count == 2
    assert len(sleep_calls) == 1
    assert sleep_calls[0] >= _RETRY_DELAY_SECONDS


@pytest.mark.asyncio
async def test_try_with_retry_returns_none_after_two_failures(monkeypatch):
    """When both attempts fail, None is returned and sleep is called once."""
    sleep_calls: list[float] = []

    async def fake_sleep(delay: float):
        sleep_calls.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    async def factory():
        raise RuntimeError("always fails")

    result = await _try_with_retry(factory, "TestSource")
    assert result is None
    assert len(sleep_calls) == 1
    assert sleep_calls[0] >= _RETRY_DELAY_SECONDS


# ---------------------------------------------------------------------------
# search_company — Tavily sufficient
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_company_uses_tavily_when_sufficient(monkeypatch):
    """When Tavily returns ≥ 3 results, Serper should NOT be called."""
    tavily_raw = _make_tavily_results(_TAVILY_MIN_RESULTS)

    async def fake_call_tavily(query):
        return tavily_raw

    serper_called = False

    async def fake_call_serper(query):
        nonlocal serper_called
        serper_called = True
        return _make_serper_response(5)

    monkeypatch.setattr("agent.tools.search._call_tavily", fake_call_tavily)
    monkeypatch.setattr("agent.tools.search._call_serper", fake_call_serper)

    result = await search_company("Acme Corp")

    assert not serper_called
    assert len(result["search_urls"]) == _TAVILY_MIN_RESULTS
    assert all("tavily.com" in url for url in result["search_urls"])


# ---------------------------------------------------------------------------
# search_company — Tavily insufficient → Serper fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_company_falls_back_to_serper_when_tavily_insufficient(monkeypatch):
    """When Tavily returns < 3 results, Serper should be called and results merged."""
    tavily_raw = _make_tavily_results(2)  # below threshold
    serper_raw = _make_serper_response(5)

    async def fake_call_tavily(query):
        return tavily_raw

    async def fake_call_serper(query):
        return serper_raw

    monkeypatch.setattr("agent.tools.search._call_tavily", fake_call_tavily)
    monkeypatch.setattr("agent.tools.search._call_serper", fake_call_serper)

    result = await search_company("Acme Corp")

    # Should have Tavily results + Serper results merged
    assert len(result["search_urls"]) == 7  # 2 Tavily + 5 Serper
    assert result["search_urls"][0].startswith("https://tavily.com")
    assert result["search_urls"][2].startswith("https://serper.com")


# ---------------------------------------------------------------------------
# search_company — Tavily fails → retry → Serper fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_company_retries_tavily_once_then_falls_back(monkeypatch):
    """Tavily failure triggers one retry; after two failures Serper is used."""
    sleep_calls: list[float] = []
    tavily_call_count = 0

    async def fake_sleep(delay: float):
        sleep_calls.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    async def fake_call_tavily(query):
        nonlocal tavily_call_count
        tavily_call_count += 1
        raise RuntimeError("Tavily down")

    async def fake_call_serper(query):
        return _make_serper_response(5)

    monkeypatch.setattr("agent.tools.search._call_tavily", fake_call_tavily)
    monkeypatch.setattr("agent.tools.search._call_serper", fake_call_serper)

    result = await search_company("Acme Corp")

    # Tavily should have been attempted twice (original + 1 retry)
    assert tavily_call_count == 2
    # Sleep should have been called once with the retry delay
    assert len(sleep_calls) == 1
    assert sleep_calls[0] >= _RETRY_DELAY_SECONDS
    # Serper results should be present
    assert len(result["search_urls"]) == 5
    assert all("serper.com" in url for url in result["search_urls"])


# ---------------------------------------------------------------------------
# search_company — Serper also fails
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_company_retries_serper_once_on_failure(monkeypatch):
    """When Serper fails, it should be retried once before being marked unavailable."""
    sleep_calls: list[float] = []
    serper_call_count = 0

    async def fake_sleep(delay: float):
        sleep_calls.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    async def fake_call_tavily(query):
        return _make_tavily_results(1)  # insufficient → triggers Serper

    async def fake_call_serper(query):
        nonlocal serper_call_count
        serper_call_count += 1
        raise RuntimeError("Serper down")

    monkeypatch.setattr("agent.tools.search._call_tavily", fake_call_tavily)
    monkeypatch.setattr("agent.tools.search._call_serper", fake_call_serper)

    result = await search_company("Acme Corp")

    assert serper_call_count == 2
    # One sleep for Serper retry
    assert len(sleep_calls) == 1
    assert sleep_calls[0] >= _RETRY_DELAY_SECONDS
    # Only the 1 Tavily result should be present
    assert len(result["search_urls"]) == 1


# ---------------------------------------------------------------------------
# search_company — both sources unavailable
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_company_returns_empty_when_both_unavailable(monkeypatch):
    """When both Tavily and Serper fail entirely, empty lists are returned."""

    async def fake_sleep(delay: float):
        pass

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    async def fake_call_tavily(query):
        raise RuntimeError("Tavily down")

    async def fake_call_serper(query):
        raise RuntimeError("Serper down")

    monkeypatch.setattr("agent.tools.search._call_tavily", fake_call_tavily)
    monkeypatch.setattr("agent.tools.search._call_serper", fake_call_serper)

    result = await search_company("Acme Corp")

    assert result == {"search_urls": [], "search_snippets": []}


# ---------------------------------------------------------------------------
# search_company — URL deduplication
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_company_deduplicates_urls(monkeypatch):
    """URLs present in both Tavily and Serper results should appear only once."""
    shared_url = "https://shared.com/page"
    tavily_raw = [
        {"url": shared_url, "content": "Shared snippet from Tavily"},
        {"url": "https://tavily-only.com", "content": "Tavily only"},
    ]
    serper_raw = {
        "organic": [
            {"link": shared_url, "snippet": "Shared snippet from Serper"},
            {"link": "https://serper-only.com", "snippet": "Serper only"},
        ]
    }

    async def fake_call_tavily(query):
        return tavily_raw  # 2 results — below threshold

    async def fake_call_serper(query):
        return serper_raw

    monkeypatch.setattr("agent.tools.search._call_tavily", fake_call_tavily)
    monkeypatch.setattr("agent.tools.search._call_serper", fake_call_serper)

    result = await search_company("Acme Corp")

    # shared_url should appear only once
    assert result["search_urls"].count(shared_url) == 1
    assert len(result["search_urls"]) == 3  # shared + tavily-only + serper-only


# ---------------------------------------------------------------------------
# search_company — return shape
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_company_return_shape(monkeypatch):
    """Return value must always have search_urls and search_snippets keys."""

    async def fake_call_tavily(query):
        return _make_tavily_results(5)

    monkeypatch.setattr("agent.tools.search._call_tavily", fake_call_tavily)

    result = await search_company("Acme Corp")

    assert "search_urls" in result
    assert "search_snippets" in result
    assert isinstance(result["search_urls"], list)
    assert isinstance(result["search_snippets"], list)
