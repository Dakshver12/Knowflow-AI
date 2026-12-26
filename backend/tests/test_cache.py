"""Tests for the query result cache."""

from __future__ import annotations

import time
from unittest.mock import patch

import pytest

from app.core.cache import QueryCache, _make_key


# ------------------------------------------------------------------ #
# _make_key
# ------------------------------------------------------------------ #

def test_key_is_stable():
    k1 = _make_key("What is X?", [1, 2, 3])
    k2 = _make_key("What is X?", [1, 2, 3])
    assert k1 == k2


def test_key_normalises_query_whitespace():
    k1 = _make_key("  What is X?  ", [1])
    k2 = _make_key("what is x?", [1])
    assert k1 == k2


def test_key_sorts_doc_ids():
    k1 = _make_key("q", [3, 1, 2])
    k2 = _make_key("q", [1, 2, 3])
    assert k1 == k2


def test_different_queries_produce_different_keys():
    assert _make_key("query A", [1]) != _make_key("query B", [1])


def test_different_doc_sets_produce_different_keys():
    assert _make_key("q", [1, 2]) != _make_key("q", [1, 3])


# ------------------------------------------------------------------ #
# QueryCache behaviour
# ------------------------------------------------------------------ #

def test_cache_miss_returns_none():
    cache = QueryCache(max_size=10, ttl_seconds=60)
    assert cache.get("unknown query", [1]) is None


def test_cache_set_and_get():
    cache = QueryCache(max_size=10, ttl_seconds=60)
    payload = {"answer": "42", "citations": []}
    cache.set("What is 42?", [1], payload)
    result = cache.get("What is 42?", [1])
    assert result == payload


def test_cache_hit_is_case_and_whitespace_normalised():
    cache = QueryCache(max_size=10, ttl_seconds=60)
    cache.set("  Hello World  ", [1], {"answer": "hi"})
    result = cache.get("hello world", [1])
    assert result is not None
    assert result["answer"] == "hi"


def test_cache_miss_after_ttl_expired():
    cache = QueryCache(max_size=10, ttl_seconds=1)
    # Freeze time: set at t=0, get at t=2 → expired
    t = 0.0
    with patch("app.core.cache.time.monotonic", side_effect=lambda: t):
        cache.set("query", [1], {"data": "x"})
        t = 2.0  # advance past TTL
        result = cache.get("query", [1])
    assert result is None


def test_cache_lru_eviction():
    cache = QueryCache(max_size=3, ttl_seconds=600)
    cache.set("q1", [1], "v1")
    cache.set("q2", [1], "v2")
    cache.set("q3", [1], "v3")
    # q1 is LRU — adding q4 should evict q1
    cache.set("q4", [1], "v4")
    assert cache.get("q1", [1]) is None
    assert cache.get("q2", [1]) == "v2"
    assert cache.get("q3", [1]) == "v3"
    assert cache.get("q4", [1]) == "v4"


def test_cache_lru_access_refreshes_order():
    cache = QueryCache(max_size=3, ttl_seconds=600)
    cache.set("q1", [1], "v1")
    cache.set("q2", [1], "v2")
    cache.set("q3", [1], "v3")
    # Access q1 to make it recently used
    cache.get("q1", [1])
    # Now add q4 — q2 should be evicted (LRU), not q1
    cache.set("q4", [1], "v4")
    assert cache.get("q1", [1]) == "v1"
    assert cache.get("q2", [1]) is None


def test_cache_invalidate_all():
    cache = QueryCache(max_size=10, ttl_seconds=600)
    cache.set("q1", [1], "v1")
    cache.set("q2", [1], "v2")
    cache.invalidate_all()
    assert cache.size() == 0
    assert cache.get("q1", [1]) is None


def test_cache_size_tracking():
    cache = QueryCache(max_size=10, ttl_seconds=600)
    assert cache.size() == 0
    cache.set("q1", [1], "v1")
    assert cache.size() == 1
    cache.set("q2", [1], "v2")
    assert cache.size() == 2


def test_cache_overwrite_same_key():
    cache = QueryCache(max_size=10, ttl_seconds=600)
    cache.set("q", [1], "first")
    cache.set("q", [1], "second")
    assert cache.get("q", [1]) == "second"
    assert cache.size() == 1  # not doubled


def test_cache_respects_different_doc_sets():
    cache = QueryCache(max_size=10, ttl_seconds=600)
    cache.set("q", [1, 2], "result_12")
    cache.set("q", [1, 3], "result_13")
    assert cache.get("q", [1, 2]) == "result_12"
    assert cache.get("q", [1, 3]) == "result_13"
