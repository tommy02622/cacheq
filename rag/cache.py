"""Semantic cache: reuse an answer when a new question is similar enough.

The cache compares the incoming question with previously answered questions
using :meth:`HybridEmbedder.query_similarity` and returns the stored response if
the best similarity is >= ``threshold``. A higher threshold means fewer hits but
fewer wrong reuse; the evaluation script sweeps 0.55–0.95 to show the trade-off.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .embed import HybridEmbedder


@dataclass
class CacheEntry:
    query: str
    response: Any  # AnswerResult (kept generic to avoid a circular import)
    created_at: float
    hits: int = 0


@dataclass
class CacheLookup:
    hit: bool
    similarity: float
    matched_query: str | None
    entry: CacheEntry | None
    latency_ms: float


class SemanticCache:
    def __init__(self, embedder: HybridEmbedder, threshold: float = 0.75, max_entries: int = 200):
        self.embedder = embedder
        self.threshold = float(threshold)
        self.max_entries = int(max_entries)
        self.entries: list[CacheEntry] = []
        self.lookups = 0
        self.hits = 0
        self.misses = 0
        self.wrong_hits = 0
        self._similarities: list[float] = []

    # ---- core --------------------------------------------------------------
    def lookup(self, query: str) -> CacheLookup:
        t0 = time.perf_counter()
        best_sim, best_entry = 0.0, None
        for entry in self.entries:
            sim = self.embedder.query_similarity(query, entry.query)
            if sim > best_sim:
                best_sim, best_entry = sim, entry
        self.lookups += 1
        self._similarities.append(best_sim)
        if best_entry is not None and best_sim >= self.threshold:
            best_entry.hits += 1
            self.hits += 1
            latency_ms = (time.perf_counter() - t0) * 1000
            return CacheLookup(True, best_sim, best_entry.query, best_entry, latency_ms)
        self.misses += 1
        latency_ms = (time.perf_counter() - t0) * 1000
        return CacheLookup(False, best_sim, None, None, latency_ms)

    def store(self, query: str, response: Any) -> CacheEntry:
        # Refresh an existing near-identical query instead of duplicating it.
        for entry in self.entries:
            if self.embedder.query_similarity(query, entry.query) >= 0.99:
                entry.response = response
                return entry
        entry = CacheEntry(query=query, response=response, created_at=time.time())
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            # Evict the least recently useful entry (fewest hits, oldest first).
            self.entries.sort(key=lambda e: (e.hits, e.created_at))
            self.entries.pop(0)
        return entry

    # ---- stats -------------------------------------------------------------
    @property
    def hit_rate(self) -> float:
        return (self.hits / self.lookups) if self.lookups else 0.0

    def stats(self) -> dict:
        return {
            "lookups": self.lookups,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hit_rate, 4),
            "entries": len(self.entries),
            "threshold": self.threshold,
            "saved_llm_calls": self.hits,
        }

    def clear(self) -> None:
        self.entries.clear()
        self.lookups = self.hits = self.misses = 0
        self._similarities.clear()
