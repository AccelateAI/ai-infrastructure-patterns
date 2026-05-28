"""
Semantic cache for LLM responses — avoid redundant API calls for similar queries.

Unlike exact-match caching (which is trivial), semantic caching embeds the query
and finds near-duplicate previous queries using cosine similarity. A 90%+ similar
query gets the cached response without hitting the LLM.

Trade-off: cache key is probabilistic. Use threshold ≥ 0.95 for factual queries
where subtle differences matter; 0.90 is fine for creative/summarization tasks.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass
class CacheEntry:
    query: str
    embedding: list[float]
    response: str
    hit_count: int = 0
    created_at: float = 0.0

    def __post_init__(self):
        if not self.created_at:
            self.created_at = time.time()


class SemanticCache:
    def __init__(
        self,
        similarity_threshold: float = 0.95,
        max_entries: int = 1000,
        ttl_seconds: float = 3600.0,
    ) -> None:
        self.threshold = similarity_threshold
        self.max_entries = max_entries
        self.ttl = ttl_seconds
        self._entries: list[CacheEntry] = []

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        va, vb = np.array(a), np.array(b)
        denom = np.linalg.norm(va) * np.linalg.norm(vb)
        return float(np.dot(va, vb) / denom) if denom > 0 else 0.0

    def _evict_expired(self) -> None:
        cutoff = time.time() - self.ttl
        self._entries = [e for e in self._entries if e.created_at > cutoff]

    def lookup(self, query_embedding: list[float]) -> str | None:
        self._evict_expired()
        best_score, best_entry = 0.0, None
        for entry in self._entries:
            score = self._cosine(query_embedding, entry.embedding)
            if score > best_score:
                best_score, best_entry = score, entry

        if best_score >= self.threshold and best_entry:
            best_entry.hit_count += 1
            return best_entry.response
        return None

    def store(self, query: str, embedding: list[float], response: str) -> None:
        self._evict_expired()
        if len(self._entries) >= self.max_entries:
            # Evict least-recently-hit entry
            self._entries.sort(key=lambda e: e.hit_count)
            self._entries.pop(0)
        self._entries.append(CacheEntry(query=query, embedding=embedding, response=response))

    @property
    def size(self) -> int:
        return len(self._entries)
