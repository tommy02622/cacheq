"""Lightweight Korean text normalisation and hybrid retrieval embedding for CacheQ.

Why not a dense embedding model?
    Streamlit Community Cloud's free tier gives a small CPU/RAM budget (the app
    must start fast for a first-time visitor clicking a preset question). A
    multilingual transformer model (torch + ~500 MB weights) is slow to cold
    start and heavy in RAM. Instead we use two small scikit-learn views:

      1. word view   — rule-normalised Korean tokens (particles / verb endings /
                       common synonyms collapsed to a canonical token) scored
                       with BM25 (Okapi). BM25 fits short Q&A chunks better than
                       cosine because it does not let long chunks dilute a match.
      2. char view   — character n-grams (2–4) TF-IDF cosine, robust to spacing
                       and typos.

    The same normalised-token view is used for query↔query similarity in the
    semantic cache, so behaviour is reproducible offline with no model download
    or API key.

Trade-off (documented in README): rule-based normalisation only covers the
synonyms in ``PHRASES``; an unseen paraphrase falls back to raw character
overlap, giving a lower similarity score (a cache miss, never a wrong hit).
Replacing this module with a dense embedding (e.g. multilingual-e5-small) +
Qdrant is the natural next step when the corpus or query log grows.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable, Sequence

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Trailing particles stripped from a token (longest first). We only strip when
# the remaining stem is at least 2 characters so short roots survive.
PARTICLES: tuple[str, ...] = tuple(
    sorted(
        [
            "에서는", "으로는", "에게서", "한테서", "까지", "부터", "에서", "으로",
            "에게", "한테", "보다", "처럼", "이나", "라도", "과는", "와는",
            "은", "는", "이", "가", "을", "를", "에", "의", "도", "만", "와", "과", "로", "랑", "나",
        ],
        key=len,
        reverse=True,
    )
)

# Common Korean verb endings stripped after normalization ("신청할" -> "신청").
VERB_ENDINGS: tuple[str, ...] = tuple(
    sorted(
        [
            "해야", "해도", "하면", "하나요", "할까", "하려면", "하는", "하고", "할", "해", "했", "함",
            "된다", "되나요", "되는", "되면", "돼요", "돼", "됨", "인가요", "인지", "이에요", "예요",
            "있나요", "있어요", "있어", "어야", "여야", "아야", "을까", "나요", "군요", "네요", "죠",
        ],
        key=len,
        reverse=True,
    )
)

# Question fillers / words that do not carry intent.
STOPWORDS: frozenset[str] = frozenset(
    """
    뭐 뭐야 뭐예요 뭔가 무엇 무슨 어떤 어떻게 얼마 얼마나 얼마야 얼마예요 얼마인가요 얼마인지
    얼마일까 알려줘 알려주세요 알려줄래 알려 해줘 해요 하나요 되나요 돼 되나 돼요 가능해
    가능한가요 가능한지 가능 할수있어 있어 있나요 있어요 있나 어때 인가요 인지 이에요 예요 인가
    야 어 아 좀 그 이 저 거 것 수 때 등 및 그리고 몇 어디 누구 왜 언제나 여부 경우 대한 대해
    위해 통해 관련 언제 언제야 언제예요 언제인가요 내야 받아 받을 받나요 이랑 하고
    """.split()
)

# (regex, canonical token(s)). Applied to the whole normalized string BEFORE tokenising.
# Replacement values stay close to the corpus vocabulary so BM25 can match them.
PHRASES: list[tuple[str, str]] = [
    (r"청년\s*매입\s*임대\s*주택|청년매입임대주택|청년\s*매입\s*임대|청년매입임대|매입\s*임대\s*주택|매입임대주택|매입임대", "매입임대"),
    (r"기숙사형\s*청년\s*주택|기숙사형청년주택|기숙사형\s*청년\s*기숙사|청년\s*기숙사|기숙사형|기숙사", "기숙사형"),
    (r"입주\s*자격|입주자격", "자격"),
    (r"몇\s*년\s*살|몇년\s*살|거주\s*기간|거주기간|임대\s*기간|임대기간|최대\s*거주|얼마나\s*살|살\s*수\s*있", "임대기간"),
    (r"신청\s*기간|신청기간|접수\s*기간|접수기간|언제\s*신청\w*|신청\s*언제|신청\s*일정|공고\s*기간|접수\s*일정", "신청 일정"),
    (r"중복\s*신청\w*|중복신청\w*|두\s*곳\w*|두곳\w*|여러\s*곳\w*|여러곳\w*|동시에?\s*신청\w*|같이\s*신청\w*|함께\s*신청\w*|다른\s*곳에도", "중복신청"),
    (r"취업\s*준비생|취업준비생|취준생|취준", "취업준비생"),
    (r"보증금\w*\s*(?:늘리면|늘려|더\s*내면|증액\w*)|증액\w*", "보증금 증액"),
    (r"월\s*임대료|월임대료|월세|임대료", "임대료"),
    (r"깎\w*|낮춰\w*|낮출\w*|낮추\w*|줄여\w*|줄일\w*|줄어\w*", "낮출"),
    (r"임대\s*보증금|임대보증금|보증금", "보증금"),
    (r"서류\s*제출\s*대상자|서류제출대상자|서류\s*대상자", "서류제출대상자"),
    (r"제출\s*서류|제출서류|구비\s*서류|구비서류|증빙\s*서류|증빙서류|준비물|무슨\s*서류|어떤\s*서류|서류\s*뭐|서류", "서류 제출"),
    (r"자격\s*요건|자격요건|신청\s*자격|신청자격|자격\s*조건|지원\s*자격|요건|조건|자격", "자격"),
    (r"계약\s*연장\w*|연장\s*계약|재계약\w*|갱신", "재계약"),
    (r"소득\s*기준|소득기준|소득\s*얼마|월평균\s*소득", "소득 기준"),
    (r"소득", "소득"),
    (r"신청\s*방법|신청방법|어떻게\s*신청\w*|어디서\s*신청\w*|신청\s*사이트|접수\s*방법|신청\s*절차", "신청방법"),
    (r"예비\s*입주자|예비입주자|예비\s*순번|대기\s*순번", "예비입주자"),
    (r"임대\s*조건|임대조건", "임대조건"),
    (r"퇴거|퇴실|나가야", "퇴거"),
    (r"입주\s*가능|입주\s*시기|입주\s*시점|입주일|입주\s*언제|언제\s*입주", "입주시기"),
    (r"무주택|집\s*없\w*|집이\s*없\w*", "무주택"),
    (r"몇\s*살|나이|연령|출생", "나이"),
    (r"대학교?\s*및\s*대학원\s*재학생|대학교?\s*재학생|대학원\s*재학생|대학원생|대학생|대학교\s*재학|학부생", "대학생"),
]
PHRASE_PATTERNS = [(re.compile(p), r) for p, r in PHRASES]

_ASCII_OR_HANGUL_RE = re.compile(r"[^0-9a-z가-힣\s]")


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, apply phrase-level synonym canonicalisation.

    Replacements go through numbered sentinels so one rule's canonical output
    is never re-matched by a later rule (e.g. 서류제출대상자 → 서류 제출).
    """
    t = text.lower().strip()
    t = _ASCII_OR_HANGUL_RE.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    for i, (pat, _) in enumerate(PHRASE_PATTERNS):
        t = pat.sub(f" @@{i}@@ ", t)
    for i, (_, rep) in enumerate(PHRASES):
        token = f"@@{i}@@"
        if token in t:
            t = t.replace(token, f" {rep} ")
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _strip_suffix(word: str, suffixes: Sequence[str], min_stem: int = 2) -> str:
    changed = True
    while changed and len(word) > min_stem:
        changed = False
        for suf in suffixes:
            if word.endswith(suf) and len(word) - len(suf) >= min_stem:
                word = word[: -len(suf)]
                changed = True
                break
    return word


def normalize_tokens(text: str) -> list[str]:
    """Return canonical intent tokens for a Korean question or chunk."""
    tokens: list[str] = []
    for w in normalize_text(text).split():
        if not w or w in STOPWORDS:
            continue
        w = _strip_suffix(w, PARTICLES)
        w = _strip_suffix(w, VERB_ENDINGS)
        if not w or w in STOPWORDS or len(w) == 1:
            continue
        tokens.append(w)
    return tokens


def content_tokens(text: str) -> list[str]:
    """Lightly normalised tokens WITHOUT phrase collapsing (keeps original words)."""
    t = text.lower().strip()
    t = _ASCII_OR_HANGUL_RE.sub(" ", t)
    tokens: list[str] = []
    for w in t.split():
        if not w or w in STOPWORDS:
            continue
        w = _strip_suffix(w, PARTICLES)
        w = _strip_suffix(w, VERB_ENDINGS)
        if not w or w in STOPWORDS or len(w) == 1:
            continue
        tokens.append(w)
    return tokens


def doc_tokens(text: str) -> list[str]:
    """Tokens indexed for a chunk: original content words + canonical intent tokens."""
    return content_tokens(text) + normalize_tokens(text)


def query_tokens(text: str) -> list[str]:
    """Tokens used to score a query: canonical intent tokens, de-duplicated."""
    return list(dict.fromkeys(normalize_tokens(text)))


def highlight_terms(query: str) -> list[str]:
    """Raw query terms (>=2 chars) used to highlight evidence text in the UI."""
    raw = _ASCII_OR_HANGUL_RE.sub(" ", query.lower())
    terms: list[str] = []
    for w in raw.split():
        w = _strip_suffix(w, PARTICLES)
        if len(w) >= 2 and w not in STOPWORDS and w not in terms:
            terms.append(w)
    for tok in normalize_tokens(query):
        if tok not in terms and len(tok) >= 2:
            terms.append(tok)
    return terms


class HybridEmbedder:
    """BM25 (normalised tokens) + char n-gram TF-IDF cosine over chunks."""

    def __init__(
        self,
        word_weight: float = 0.65,
        char_weight: float = 0.35,
        max_features: int = 40000,
        k1: float = 1.2,
        b: float = 0.75,
        heading_weight: float = 1.0,
    ):
        self.word_weight = word_weight
        self.char_weight = char_weight
        self.max_features = max_features
        self.k1 = k1
        self.b = b
        self.heading_weight = heading_weight
        self._fitted = False

    # ---- fitting -----------------------------------------------------------
    def fit(
        self,
        texts: Iterable[str],
        headings: Iterable[str] | None = None,
        token_texts: Iterable[str] | None = None,
    ) -> "HybridEmbedder":
        texts = list(texts)
        headings = list(headings) if headings is not None else [""] * len(texts)
        token_texts = list(token_texts) if token_texts is not None else texts
        token_docs = [doc_tokens(t) or ["_empty_"] for t in token_texts]
        self.n_docs = len(texts)

        # --- BM25 token view (body + heading field) ---
        self._count_vec = CountVectorizer(analyzer=lambda toks: toks, dtype=np.float32)
        self.tf_matrix = self._count_vec.fit_transform(token_docs)  # (n_docs, vocab)
        self.vocab_: dict[str, int] = self._count_vec.vocabulary_
        tf_bin = (self.tf_matrix > 0).astype(np.float32)
        df = np.asarray(tf_bin.sum(axis=0)).ravel()
        self.df_: dict[str, int] = {tok: int(df[i]) for tok, i in self.vocab_.items()}
        self.idf_: dict[str, float] = {
            tok: float(math.log(1 + (self.n_docs - df[i] + 0.5) / (df[i] + 0.5))) for tok, i in self.vocab_.items()
        }
        self.max_idf_: float = float(math.log(1 + (self.n_docs + 0.5) / 0.5))  # df = 0 (OOV)
        self.doc_len_ = np.asarray(self.tf_matrix.sum(axis=1)).ravel().astype(np.float32)
        self.avgdl_ = float(self.doc_len_.mean()) if self.n_docs else 1.0

        # Heading field (section + subsection): separate short-field BM25.
        heading_docs = [doc_tokens(h) or ["_empty_"] for h in headings]
        if any(h.strip() for h in headings):
            hvec = CountVectorizer(analyzer=lambda toks: toks, vocabulary=self.vocab_, dtype=np.float32)
            self.heading_tf = hvec.fit_transform(heading_docs)
            self.heading_len_ = np.asarray(self.heading_tf.sum(axis=1)).ravel().astype(np.float32)
            self.avg_heading_len_ = float(self.heading_len_.mean()) or 1.0
        else:
            self.heading_tf = None

        # --- char n-gram view ---
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=1, max_features=self.max_features
        )
        self.char_matrix = self.char_vec.fit_transform(texts).astype(np.float32)

        # Stateless char n-gram view for query↔query similarity inside the cache.
        self.query_char_hasher = HashingVectorizer(
            analyzer="char_wb", ngram_range=(2, 4), norm="l2", n_features=4096, alternate_sign=False
        )
        self._fitted = True
        return self

    def _check(self) -> None:
        if not self._fitted:
            raise RuntimeError("HybridEmbedder.fit() must be called before use")

    # ---- vectors -----------------------------------------------------------
    def _weighted_token_vec(self, tokens: Sequence[str]) -> tuple[dict[str, float], float]:
        counts = Counter(tokens)
        weights = {t: (1.0 + math.log(c)) * self.idf_.get(t, self.max_idf_) for t, c in counts.items()}
        norm = math.sqrt(sum(w * w for w in weights.values()))
        if norm == 0:
            return {}, 0.0
        return {t: w / norm for t, w in weights.items()}, norm

    @staticmethod
    def _dict_cos(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        if len(a) > len(b):
            a, b = b, a
        return float(sum(v * b.get(k, 0.0) for k, v in a.items()))

    def query_tokens(self, query: str) -> list[str]:
        return normalize_tokens(query)

    def query_similarity(self, q1: str, q2: str) -> float:
        """Similarity in [0, 1] between two user questions (used by the cache)."""
        self._check()
        t1, t2 = normalize_tokens(q1), normalize_tokens(q2)
        v1, _ = self._weighted_token_vec(t1)
        v2, _ = self._weighted_token_vec(t2)
        tok_cos = self._dict_cos(v1, v2)
        char_vecs = self.query_char_hasher.transform([q1, q2])
        char_cos = float(cosine_similarity(char_vecs[0], char_vecs[1])[0, 0])
        if tok_cos == 0.0:
            return round(0.5 * char_cos, 4)
        return round(0.9 * tok_cos + 0.1 * char_cos, 4)

    def bm25_scores(self, query: str) -> tuple[np.ndarray, float]:
        """Normalised BM25 score per chunk and the query's token coverage weight.

        The score is normalised by the sum of IDF weights of ALL query tokens
        (including OOV tokens, which get ``max_idf_``): a question whose key
        words never appear in the corpus therefore gets a low score.
        """
        self._check()
        q_toks = query_tokens(query)
        if not q_toks:
            return np.zeros(self.n_docs, dtype=np.float32), 0.0
        denom = sum(self.idf_.get(t, self.max_idf_) for t in q_toks) or 1.0
        len_norm = self.k1 * (1 - self.b + self.b * (self.doc_len_ / max(self.avgdl_, 1e-6)))
        hw = self.heading_weight if self.heading_tf is not None else 0.0
        if self.heading_tf is not None:
            h_len_norm = self.k1 * (1 - self.b + self.b * (self.heading_len_ / max(self.avg_heading_len_, 1e-6)))
        total = np.zeros(self.n_docs, dtype=np.float32)
        h_total = np.zeros(self.n_docs, dtype=np.float32)
        for t in q_toks:
            idx = self.vocab_.get(t)
            if idx is None:
                continue  # OOV token: counts in the denominator only
            tf = self.tf_matrix[:, idx].toarray().ravel()
            sat = (tf * (self.k1 + 1)) / (tf + len_norm + 1e-9)
            total += self.idf_[t] * sat.astype(np.float32)
            if self.heading_tf is not None:
                htf = self.heading_tf[:, idx].toarray().ravel()
                hsat = (htf * (self.k1 + 1)) / (htf + h_len_norm + 1e-9)
                h_total += self.idf_[t] * hsat.astype(np.float32)
        combined = (total + hw * h_total) / (1.0 + hw)
        return combined / denom, denom

    def scores(self, query: str) -> np.ndarray:
        """Hybrid relevance score of every chunk for ``query``."""
        self._check()
        bm25, _ = self.bm25_scores(query)
        cvec = self.char_vec.transform([query])
        char_scores = cosine_similarity(cvec, self.char_matrix)[0].astype(np.float32)
        return (self.word_weight * bm25 + self.char_weight * char_scores).ravel()

    def coverage(self, query: str, chunk_text: str) -> float:
        """Fraction of the query's IDF weight that appears in a chunk's tokens."""
        q_toks = set(query_tokens(query))
        if not q_toks:
            return 0.0
        c_toks = set(doc_tokens(chunk_text))
        denom = sum(self.idf_.get(t, self.max_idf_) for t in q_toks) or 1.0
        covered = sum(self.idf_.get(t, self.max_idf_) for t in q_toks if t in c_toks)
        return round(covered / denom, 4)

    def fit_stats(self) -> dict:
        self._check()
        return {
            "n_chunks": int(self.tf_matrix.shape[0]),
            "token_vocab": int(self.tf_matrix.shape[1]),
            "char_vocab": int(self.char_matrix.shape[1]),
            "avg_doc_tokens": round(self.avgdl_, 1),
            "word_weight": self.word_weight,
            "char_weight": self.char_weight,
        }
