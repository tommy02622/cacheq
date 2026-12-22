"""Evidence-grounded answer generation with an extractive, LLM-free fallback.

Two modes:
  * ``extractive`` (default, no API key needed): takes the top retrieved chunks,
    splits them into sentence-like units, scores the units against the question
    (IDF-weighted token overlap + character n-gram similarity) and returns the
    best 1–2 units verbatim with their source citation.
  * ``gemini`` (optional): if a Gemini API key is configured (st.secrets or
    env ``GEMINI_API_KEY``) and the daily call budget is not exhausted, asks
    Gemini to summarise ONLY the retrieved evidence. Any error or quota
    exhaustion silently falls back to ``extractive``.

If the best retrieval score is below ``min_score`` the answerer abstains:
"공고문에서 찾지 못했습니다."
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import asdict, dataclass, field

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .embed import highlight_terms, normalize_tokens
from .retrieve import RetrievedChunk, Retriever

ABSTAIN_TEXT = "공고문에서 찾지 못했습니다. 질문을 바꿔 다시 시도하거나, 아래 관련 문서를 확인해 주세요."

_AMOUNT_Q_RE = re.compile(r"얼마|금액|비용|가격|비싸")
_WHEN_Q_RE = re.compile(r"언제|일정|기간|날짜|마감|몇\s*년|몇\s*월|몇\s*일")
_AMOUNT_A_RE = re.compile(r"\d[\d,]*\s*(?:만원|원|천원)")
_WHEN_A_RE = re.compile(r"\d{1,2}\s*\.\s*\d{1,2}|\d+\s*(?:년|개월|일|월|시간)|\d{1,2}:\d{2}")


def question_type(query: str) -> str | None:
    """Coarse wh-type so the extractive answer can favour units that contain a matching answer."""
    if _AMOUNT_Q_RE.search(query):
        return "amount"
    if _WHEN_Q_RE.search(query):
        return "when"
    return None


def type_bonus(qtype: str | None, unit: str) -> float:
    if qtype == "amount" and _AMOUNT_A_RE.search(unit):
        return 0.15
    if qtype == "when" and _WHEN_A_RE.search(unit):
        return 0.15
    return 0.0

_UNIT_START_RE = re.compile(r"^\s*(■|•|ㅇ|※|\*|-|\d+\.|\d+\)|［|\[|Q\.)")
_SENTENCE_END_RE = re.compile(r"(다\.|요\.|니다\.|습니다\.|\)|\]|☎\s*[\d-]+)\s*$")
_SHORT_HEADING_RE = re.compile(r"^■\s*.{1,38}$")

_sentence_hasher = HashingVectorizer(
    analyzer="char_wb", ngram_range=(2, 4), norm="l2", n_features=4096, alternate_sign=False
)


def split_units(text: str, max_chars: int = 220) -> list[str]:
    """Group hard-wrapped PDF lines into sentence-like units.

    A short ``■ ...`` heading is attached to the unit that follows it, so the
    heading text stays available for scoring (e.g. "■ 입주자격" + its bullets).
    """
    units: list[str] = []
    buf = ""
    pending = ""

    def flush() -> None:
        nonlocal buf
        if buf.strip():
            units.append(buf.strip())
        buf = ""

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _SHORT_HEADING_RE.match(line):
            flush()
            pending = line
            continue
        if pending:
            buf = f"{pending} {line}".strip()
            pending = ""
            continue
        if _UNIT_START_RE.match(line) and buf:
            flush()
            buf = line
        elif buf and (_SENTENCE_END_RE.search(buf) or len(buf) + len(line) > max_chars):
            flush()
            buf = line
        else:
            buf = f"{buf} {line}".strip() if buf else line
    flush()
    # Split any unit still longer than max_chars on sentence punctuation.
    out: list[str] = []
    for u in units:
        if len(u) <= max_chars:
            out.append(u)
            continue
        pieces = re.split(r"(?<=[.다])\s+", u)
        cur = ""
        for p in pieces:
            if cur and len(cur) + 1 + len(p) > max_chars:
                out.append(cur.strip())
                cur = p
            else:
                cur = f"{cur} {p}".strip()
        if cur.strip():
            out.append(cur.strip())
    # Merge tiny fragments (table cells like "12.14(월)", "~") into the previous unit.
    merged: list[str] = []
    for u in out:
        if len(u) <= 12 and merged:
            merged[-1] = f"{merged[-1]} {u}".strip()
        else:
            merged.append(u)
    return merged


def _unit_score(query: str, q_tokens: list[str], idf: dict[str, float], max_idf: float, unit: str) -> float:
    if not q_tokens:
        return 0.0
    u_tokens = set(normalize_tokens(unit))
    denom = sum(idf.get(t, max_idf) for t in q_tokens) or 1.0
    covered = sum(idf.get(t, max_idf) for t in set(q_tokens) if t in u_tokens)
    coverage = covered / denom
    char_sim = float(cosine_similarity(_sentence_hasher.transform([query]), _sentence_hasher.transform([unit]))[0, 0])
    return 0.8 * coverage + 0.2 * char_sim


def parse_env_key(name: str = "GEMINI_API_KEY") -> str:
    secret = os.environ.get(name, "").strip()
    if secret:
        return secret
    try:  # pragma: no cover - depends on Streamlit runtime
        import streamlit as st

        return str(st.secrets.get(name, "") or "").strip()
    except Exception:
        return ""


@dataclass
class SourceRef:
    chunk_id: str
    citation: str
    doc_id: str
    page: int | None
    section: str
    text: str
    excerpt: str
    score: float
    source_url: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AnswerResult:
    query: str
    answer: str
    mode: str  # "extractive" | "gemini" | "abstain"
    answerable: bool
    sources: list[SourceRef] = field(default_factory=list)
    top_score: float = 0.0
    latency_ms: float = 0.0
    llm_called: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "answer": self.answer,
            "mode": self.mode,
            "answerable": self.answerable,
            "top_score": round(self.top_score, 4),
            "latency_ms": round(self.latency_ms, 2),
            "llm_called": self.llm_called,
            "notes": self.notes,
            "sources": [s.to_dict() for s in self.sources],
        }


class Answerer:
    def __init__(
        self,
        retriever: Retriever,
        gemini_api_key: str | None = None,
        gemini_model: str = "gemini-2.5-flash",
        min_score: float = 0.20,
        min_coverage: float = 0.60,
        daily_limit: int = 30,
    ):
        self.retriever = retriever
        self.gemini_api_key = (gemini_api_key if gemini_api_key is not None else parse_env_key()).strip()
        self.gemini_model = gemini_model
        self.min_score = float(min_score)
        self.min_coverage = float(min_coverage)
        self.daily_limit = int(daily_limit)
        self.calls_used = 0
        self.calls_blocked_quota = 0
        self._last_call_day: str | None = None

    # ---- quota -------------------------------------------------------------
    def _check_day(self) -> None:
        today = time.strftime("%Y-%m-%d")
        if self._last_call_day != today:
            self._last_call_day = today
            self.calls_used = 0
            self.calls_blocked_quota = 0

    @property
    def llm_available(self) -> bool:
        return bool(self.gemini_api_key)

    @property
    def quota_remaining(self) -> int:
        self._check_day()
        return max(0, self.daily_limit - self.calls_used)

    # ---- main --------------------------------------------------------------
    def answer(self, query: str, top_k: int = 3) -> AnswerResult:
        t0 = time.perf_counter()
        query = (query or "").strip()
        hits: list[RetrievedChunk] = self.retriever.search(query, top_k=top_k)
        if not hits:
            return AnswerResult(query, ABSTAIN_TEXT, "abstain", False, latency_ms=(time.perf_counter() - t0) * 1000)

        top = hits[0]
        notes: list[str] = []
        coverage = self.retriever.embedder.coverage(query, top.chunk.token_text or top.chunk.text)
        if top.score < self.min_score or coverage < self.min_coverage:
            srcs = [self._source_ref(h, query, excerpt=split_units(h.chunk.text)[0][:180] if split_units(h.chunk.text) else h.chunk.text[:180]) for h in hits[:1]]
            notes.append(
                f"검색 점수 {top.score:.3f}(기준 {self.min_score:.2f}), 질의 토큰 근거 충족률 {coverage:.2f}(기준 {self.min_coverage:.2f}) → 근거 부족으로 답변 보류"
            )
            return AnswerResult(
                query=query,
                answer=ABSTAIN_TEXT,
                mode="abstain",
                answerable=False,
                sources=srcs,
                top_score=top.score,
                latency_ms=(time.perf_counter() - t0) * 1000,
                notes=notes,
            )

        # Optional generative summary (only when a key is configured and within budget).
        llm_text: str | None = None
        llm_called = False
        if self.gemini_api_key:
            self._check_day()
            if self.calls_used < self.daily_limit:
                llm_text = self._call_gemini(query, hits)
                if llm_text:
                    llm_called = True
                    self.calls_used += 1
                else:
                    notes.append("Gemini 호출 실패 → 검색 근거 발췌 모드로 폴백")
            else:
                self.calls_blocked_quota += 1
                notes.append(f"일일 LLM 호출 한도({self.daily_limit}회) 소진 → 검색 근거 발췌 모드로 폴백")

        excerpts, selected_text = self._extractive(query, hits)
        sources = [
            self._source_ref(h, query, excerpt=excerpts.get(h.chunk.chunk_id, "")) for h in hits
        ]
        if llm_text:
            answer_text = llm_text
            mode = "gemini"
        else:
            answer_text = selected_text
            mode = "extractive"

        return AnswerResult(
            query=query,
            answer=answer_text,
            mode=mode,
            answerable=True,
            sources=sources,
            top_score=top.score,
            latency_ms=(time.perf_counter() - t0) * 1000,
            llm_called=llm_called,
            notes=notes,
        )

    # ---- extractive fallback ----------------------------------------------
    def _extractive(self, query: str, hits: list[RetrievedChunk]) -> tuple[dict[str, str], str]:
        emb = self.retriever.embedder
        q_tokens = normalize_tokens(query)
        qtype = question_type(query)
        idf, max_idf = emb.idf_, emb.max_idf_
        scored: list[tuple[float, str, str]] = []  # (score, chunk_id, unit)
        best_per_chunk: dict[str, tuple[float, str]] = {}
        rank_factor = {1: 1.0, 2: 0.92, 3: 0.85}
        for h in hits[:3]:
            factor = rank_factor.get(h.rank, 0.85)
            for unit in split_units(h.chunk.text):
                s = _unit_score(query, q_tokens, idf, max_idf, unit) + type_bonus(qtype, unit)
                if unit.lstrip().startswith("Q."):
                    s -= 0.08  # Q&A document: the question line is not the answer
                s *= factor
                scored.append((s, h.chunk.chunk_id, unit))
                cur = best_per_chunk.get(h.chunk.chunk_id)
                if cur is None or s > cur[0]:
                    best_per_chunk[h.chunk.chunk_id] = (s, unit)
        scored.sort(key=lambda x: -x[0])
        chosen: list[tuple[str, str]] = []
        seen_units: list[str] = []
        total = 0
        for s, cid, unit in scored:
            if len(chosen) >= 2:
                break
            norm_unit = re.sub(r"\s+", "", unit)
            if any(norm_unit in prev or prev in norm_unit for prev in seen_units):
                continue
            if chosen and (s < 0.28 or total + len(unit) > 320):
                continue
            chosen.append((cid, unit))
            seen_units.append(norm_unit)
            total += len(unit)
        if not chosen:
            first = split_units(hits[0].chunk.text)
            unit = first[0] if first else hits[0].chunk.text
            chosen = [(hits[0].chunk.chunk_id, unit)]

        excerpts: dict[str, str] = {cid: unit for cid, (_, unit) in best_per_chunk.items()}
        answer = " ".join(u for _, u in chosen).strip()
        if len(answer) > 420:
            answer = answer[:417].rstrip() + "…"
        return excerpts, answer

    @staticmethod
    def _source_ref(hit: RetrievedChunk, query: str, excerpt: str = "") -> SourceRef:
        c = hit.chunk
        terms = highlight_terms(query)
        return SourceRef(
            chunk_id=c.chunk_id,
            citation=c.citation,
            doc_id=c.doc_id,
            page=c.page,
            section=c.section,
            text=c.text,
            excerpt=excerpt,
            score=round(hit.score, 4),
            source_url=c.source_url,
        )

    # ---- optional Gemini ---------------------------------------------------
    def _call_gemini(self, query: str, hits: list[RetrievedChunk]) -> str | None:
        try:
            import requests
        except Exception:  # pragma: no cover
            return None
        context = "\n\n".join(f"[{h.chunk.citation}]\n{h.chunk.text}" for h in hits)
        prompt = (
            "너는 LH 공공임대주택 공고문 Q&A 도우미다. 아래 '근거'에 적힌 내용만 사용해 한국어로 2문장 이내로 답하라. "
            "근거에 없는 내용은 추측하지 말고 '공고문에서 찾지 못했습니다'라고 답하라. "
            "답변 끝에 [출처: 문서명 p.페이지] 형식으로 표기하라.\n\n"
            f"[질문]\n{query}\n\n[근거]\n{context}"
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.gemini_model}:generateContent"
        try:
            resp = requests.post(
                url,
                params={"key": self.gemini_api_key},
                json={
                    "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.1, "maxOutputTokens": 300},
                },
                timeout=15,
            )
            if resp.status_code != 200:
                return None
            data = resp.json()
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts).strip()
            return text or None
        except Exception:
            return None
