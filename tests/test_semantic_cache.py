import pytest
from patterns.caching.semantic_cache import SemanticCache


def make_embedding(value: float, dim: int = 8) -> list[float]:
    """Make a unit vector with a given value pattern for testing."""
    v = [value] * dim
    norm = sum(x**2 for x in v) ** 0.5
    return [x / norm for x in v]


def test_cache_miss_returns_none():
    cache = SemanticCache(similarity_threshold=0.95)
    result = cache.lookup(make_embedding(0.5))
    assert result is None


def test_cache_hit_identical_embedding():
    cache = SemanticCache(similarity_threshold=0.95)
    emb = make_embedding(0.5)
    cache.store("test query", emb, "cached response")
    result = cache.lookup(emb)
    assert result == "cached response"


def test_cache_miss_dissimilar_embedding():
    cache = SemanticCache(similarity_threshold=0.95)
    cache.store("query A", make_embedding(1.0), "response A")
    # Orthogonal vector — cosine similarity = 0
    result = cache.lookup([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert result is None


def test_hit_count_increments():
    cache = SemanticCache(similarity_threshold=0.90)
    emb = make_embedding(0.5)
    cache.store("q", emb, "r")
    cache.lookup(emb)
    cache.lookup(emb)
    assert cache._entries[0].hit_count == 2
