"""Hybrid retriever over pre-chunked documents."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .corpus import Chunk
from .embed import HybridEmbedder


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int

    def to_dict(self) -> dict:
        return {
            "rank": self.rank,
            "score": round(float(self.score), 4),
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "page": self.chunk.page,
            "section": self.chunk.section,
            "citation": self.chunk.citation,
            "text": self.chunk.text,
            "source_url": self.chunk.source_url,
        }


class Retriever:
    """Embeds chunks once and scores queries with the hybrid TF-IDF embedder."""

    def __init__(self, chunks: list[Chunk], embedder: HybridEmbedder | None = None):
        if not chunks:
            raise ValueError("Retriever needs at least one chunk")
        self.chunks: list[Chunk] = list(chunks)
        self.embedder = embedder or HybridEmbedder()
        if embedder is None:
            self.embedder.fit(
                [c.embed_text for c in self.chunks],
                headings=[c.heading_text for c in self.chunks],
                token_texts=[c.token_text or c.text for c in self.chunks],
            )

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        query = (query or "").strip()
        if not query:
            return []
        scores: np.ndarray = self.embedder.scores(query)
        k = min(top_k, len(self.chunks))
        order = np.argsort(-scores)[:k]
        return [
            RetrievedChunk(chunk=self.chunks[i], score=float(scores[i]), rank=r + 1)
            for r, i in enumerate(order)
        ]

    def extend(self, extra_chunks: list[Chunk]) -> "Retriever":
        """Return a new retriever that also indexes session-only chunks (e.g. uploads)."""
        return Retriever(self.chunks + list(extra_chunks))
