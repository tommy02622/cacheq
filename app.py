"""CacheQ — 시맨틱 캐시 기반 근거 제시 LH 청년임대 공고 Q&A (Streamlit)."""
from __future__ import annotations

import html
import json
import re
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from rag.cache import SemanticCache
from rag.corpus import chunk_stats, load_chunks, load_custom_text
from rag.embed import highlight_terms
from rag.generate import Answerer, parse_env_key
from rag.retrieve import Retriever

ROOT = Path(__file__).resolve().parent
EVAL_CSV = ROOT / "eval" / "results.csv"
EVAL_SUMMARY = ROOT / "eval" / "results_summary.json"

PRESET_QUESTIONS = [
    ("🧑‍💼 신청 자격은?", "청년 매입임대 신청 자격이 뭐야?"),
    ("💰 보증금·월 임대료는?", "청년 매입임대 보증금과 월 임대료는 얼마야?"),
    ("📄 제출 서류는?", "제출 서류 알려줘"),
    ("🎓 대학생도 되나?", "대학생도 신청할 수 있어?"),
    ("🔁 중복 신청은?", "중복 신청 가능해?"),
]

DIFFICULT_EXAMPLES = [
    "임대기간은 얼마야?",
    "몇 년 살 수 있어?",  # 같은 의도, 다른 표현 → 캐시 히트 확인용
    "언제 신청해야 해?",
    "재계약 가능해?",
    "계약 연장할 수 있나요?",
    "기숙사형 청년주택 보증금은 얼마야?",
    "금천독산동 보창 월세가 얼마인가요?",  # 공고문에 없는 질문 → 근거 부족 응답 확인용
]

st.set_page_config(page_title="CacheQ · LH 청년임대 공고 Q&A", page_icon="⚡", layout="wide")


# --------------------------------------------------------------------------- #
# Resources
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_base_chunks():
    return load_chunks()


@st.cache_resource(show_spinner=False)
def get_base_retriever():
    return Retriever(get_base_chunks())


def init_state() -> None:
    ss = st.session_state
    if "cache" not in ss:
        ss.cache = SemanticCache(get_base_retriever().embedder, threshold=0.75)
    if "answerer" not in ss:
        ss.answerer = Answerer(get_base_retriever())
    if "history" not in ss:
        ss.history = []  # [{query, hit, similarity, latency_ms, mode, query_time}]
    if "pending_query" not in ss:
        ss.pending_query = None
    if "upload_sig" not in ss:
        ss.upload_sig = None
    if "upload_name" not in ss:
        ss.upload_name = None


init_state()
ss = st.session_state


def get_active_retriever() -> Retriever:
    """Base retriever, or base + session-only uploaded TXT chunks."""
    if ss.get("upload_chunks"):
        return Retriever(get_base_retriever().chunks + ss.upload_chunks)
    return get_base_retriever()


def highlight_html(text: str, terms: list[str]) -> str:
    escaped = html.escape(text)
    if not terms:
        return escaped
    pattern = "|".join(re.escape(html.escape(t)) for t in sorted(set(terms), key=len, reverse=True) if t)
    if not pattern:
        return escaped
    return re.sub(f"({pattern})", r"<mark>\1</mark>", escaped, flags=re.IGNORECASE)


def badge(text: str, color: str = "#0f766e", bg: str = "#ccfbf1") -> str:
    return f"<span style='background:{bg};color:{color};padding:2px 10px;border-radius:999px;font-size:0.82rem;font-weight:600;'>{text}</span>"


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("## ⚡ CacheQ")
    st.caption("시맨틱 캐시 기반 · 근거 제시 LH 청년임대 공고 Q&A")
    st.divider()

    st.markdown("### ⚙️ 설정")
    threshold = st.slider(
        "시맨틱 캐시 유사도 임계값",
        min_value=0.55,
        max_value=0.95,
        value=float(ss.cache.threshold),
        step=0.01,
        help="새 질문과 이전 질문의 정규화 토큰 유사도가 이 값 이상이면 캐시를 재사용합니다. 낮추면 히트↑·오답 위험↑, 높이면 히트↓·정확↑.",
    )
    ss.cache.threshold = threshold

    llm_available = bool(ss.answerer.gemini_api_key)
    if llm_available:
        st.success(f"Gemini 연결됨 · 남은 호출 {ss.answerer.quota_remaining}/{ss.answerer.daily_limit}")
    else:
        st.info("LLM 키 미설정 → **검색 근거 발췌 모드**로 동작 (키 없이 100% 체험 가능)")

    st.divider()
    st.markdown("### 📎 TXT 문서 업로드 (선택)")
    uploaded = st.file_uploader(
        "공고문·안내문 TXT를 올려 이 세션에서만 함께 검색",
        type=["txt"],
        help="업로드 파일은 서버에 저장하지 않고 이 브라우저 세션 메모리에서만 처리합니다. 민감한 실제 문서는 올리지 마세요.",
    )
    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        sig = f"{uploaded.name}:{len(raw_bytes)}"
        if sig != ss.upload_sig:
            try:
                text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                text = raw_bytes.decode("cp949", errors="ignore")
            ss.upload_chunks = load_custom_text(text, uploaded.name)
            ss.upload_sig = sig
            ss.upload_name = uploaded.name
            # Rebuild embedder for the combined index and reset cache (source ids changed).
            new_ret = Retriever(get_base_retriever().chunks + ss.upload_chunks)
            ss.cache = SemanticCache(new_ret.embedder, threshold=ss.cache.threshold)
            ss.answerer = Answerer(new_ret, gemini_api_key=ss.answerer.gemini_api_key or None)
            st.toast(f"'{uploaded.name}' 세션 전용 색인 완료 ({len(ss.upload_chunks)}청크)")
    if ss.get("upload_chunks"):
        st.caption(f"세션 업로드: **{ss.upload_name}** · {len(ss.upload_chunks)}청크 (저장 안 됨)")
        if st.button("업로드 문서 제거", width="stretch"):
            ss.upload_chunks = None
            ss.upload_sig = None
            ss.upload_name = None
            ss.cache = SemanticCache(get_base_retriever().embedder, threshold=ss.cache.threshold)
            ss.answerer = Answerer(get_base_retriever())
            st.rerun()

    st.divider()
    if st.button("🧹 세션 대시보드·캐시 초기화", width="stretch"):
        ss.cache.clear()
        ss.history = []
        st.rerun()

    st.caption(
        "데이터: LH청약플러스 공개 공고문 2건(2026.12.03 공고) + 기숙사형 Q&A 1건. "
        "원문 텍스트는 `data/docs/`에 있고 출처는 `data/docs/SOURCES.md` 참고."
    )

retriever = get_active_retriever()
active_chunks = retriever.chunks
stats_c = chunk_stats(active_chunks)


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.title("⚡ CacheQ — 반복 질문은 캐시로, 새 질문은 근거와 함께")
st.markdown(
    "LH 청년 매입임대·기숙사형 모집공고문(공개 문서)에서 **근거 문장과 출처**를 찾아 답하는 Q&A입니다. "
    "같은 뜻의 질문이 다시 오면 **시맨틱 캐시**가 이전 응답을 재사용해 LLM·검색 호출을 아낍니다."
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("색인 청크", f"{stats_c['n_chunks']}개")
m2.metric("문서", f"{len(stats_c['by_doc'])}건", "매입임대·기숙사형·Q&A")
m3.metric("답변 모드", "Gemini" if ss.answerer.llm_available else "발췌 모드", "키 연결됨" if ss.answerer.llm_available else "무키 폴백")
m4.metric("캐시 임계값", f"{ss.cache.threshold:.2f}")

tab_qa, tab_eval = st.tabs(["💬 질의응답", "📊 평가 결과 (골든셋 28문항 실측)"])

# --------------------------------------------------------------------------- #
# Tab 1: Q&A
# --------------------------------------------------------------------------- #
with tab_qa:
    st.markdown("#### 자주 묻는 질문 (버튼 한 번으로 체험)")
    cols = st.columns(len(PRESET_QUESTIONS))
    for col, (label, query) in zip(cols, PRESET_QUESTIONS):
        if col.button(label, width="stretch"):
            ss.pending_query = query

    with st.expander("같은 뜻 다른 표현 · 어려운 질문 예시 (캐시 히트/근거 부족 확인용)", expanded=False):
        ecols = st.columns(4)
        for i, q in enumerate(DIFFICULT_EXAMPLES):
            if ecols[i % 4].button(q, key=f"ex_{i}", width="stretch"):
                ss.pending_query = q

    typed = st.chat_input("공고문에 대해 무엇이든 물어보세요 (예: 소득 기준이 뭐야?)")
    query = typed or ss.pending_query
    ss.pending_query = None

    if query:
        query = query.strip()
        look = ss.cache.lookup(query)
        if look.hit:
            response = look.entry.response
            hit, sim = True, look.similarity
            total_ms = look.latency_ms
            cache_hit = True
        else:
            t0 = time.perf_counter()
            response = ss.answerer.answer(query)
            total_ms = (time.perf_counter() - t0) * 1000 + look.latency_ms
            ss.cache.store(query, response)
            hit, sim = False, look.similarity
            cache_hit = False
        ss.history.append(
            {
                "query": query,
                "hit": cache_hit,
                "similarity": round(sim, 4),
                "latency_ms": round(total_ms, 2),
                "mode": response.mode,
            }
        )

        st.markdown("---")
        st.markdown(f"**Q. {html.escape(query)}**")
        if cache_hit:
            st.markdown(
                badge(f"⚡ 캐시 히트 · LLM 호출 0회 · {look.latency_ms:.1f}ms", "#92400e", "#fef3c7")
                + " "
                + badge(f"유사도 {sim:.2f} ≥ 임계값 {ss.cache.threshold:.2f}")
                + f" &nbsp; <span style='font-size:0.85rem;color:#475569;'>이전 질문: “{html.escape(look.matched_query or '')}”</span>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                badge(f"🆕 새 질문 처리 · {total_ms:.1f}ms")
                + " "
                + badge("검색 근거 발췌 모드" if response.mode == "extractive" else ("Gemini 요약" if response.mode == "gemini" else "근거 부족"))
                + f" &nbsp; <span style='font-size:0.85rem;color:#475569;'>최고 유사 이전 질문 {sim:.2f} &lt; 임계값 {ss.cache.threshold:.2f}</span>",
                unsafe_allow_html=True,
            )

        if response.mode == "abstain":
            st.warning("공고문에서 찾지 못했습니다. 질문을 바꿔 다시 시도하거나, 아래 관련 문서를 확인해 주세요.")
        else:
            st.markdown(
                f"<div style='background:#f8fafc;border:1px solid #e2e8f0;border-left:4px solid #0f766e;"
                f"border-radius:8px;padding:12px 16px;font-size:1.02rem;line-height:1.6;'>{highlight_html(response.answer, highlight_terms(query))}</div>",
                unsafe_allow_html=True,
            )
            if response.mode == "extractive":
                st.caption(
                    "LLM 없이 동작하는 폴백 모드입니다. 검색된 근거 문장을 질의 토큰과의 관련도로 골라 원문 그대로 발췌했습니다. "
                    "GEMINI_API_KEY를 설정하면 같은 근거를 Gemini가 2문장으로 요약합니다(일일 호출 한도 후 자동 폴백)."
                )
            for n in response.notes:
                st.caption(f"↳ {n}")

        st.markdown("#### 📌 근거 출처")
        terms = highlight_terms(query)
        for i, src in enumerate(response.sources, start=1):
            label = f"{i}. {src.citation}  ·  관련도 {src.score:.3f}"
            with st.expander(label, expanded=(i == 1)):
                body = src.excerpt or src.text[:600]
                st.markdown(
                    f"<div style='font-size:0.95rem;line-height:1.65;'>{highlight_html(body, terms)}</div>",
                    unsafe_allow_html=True,
                )
                if src.excerpt and src.excerpt.strip() != src.text.strip():
                    with st.popover("원문 청크 전체 보기"):
                        st.markdown(
                            f"<div style='font-size:0.9rem;line-height:1.6;'>{highlight_html(src.text, terms)}</div>",
                            unsafe_allow_html=True,
                        )
                if src.source_url:
                    st.caption(f"원문 공고 페이지: {src.source_url}")

        st.markdown("---")

    # ---- session dashboard ----
    st.markdown("#### 📈 세션 대시보드")
    hist = ss.history
    n_q = len(hist)
    n_hit = sum(1 for h in hist if h["hit"])
    hit_rate = (n_hit / n_q * 100) if n_q else 0.0
    lat_all = [h["latency_ms"] for h in hist]
    lat_hit = [h["latency_ms"] for h in hist if h["hit"]]
    lat_miss = [h["latency_ms"] for h in hist if not h["hit"]]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("누적 질문", n_q)
    c2.metric("캐시 히트", n_hit)
    c3.metric("캐시 히트율", f"{hit_rate:.0f}%")
    c4.metric("절약된 호출 수", n_hit, "LLM·검색 호출 절약")
    c5.metric(
        "평균 응답 시간",
        f"{(sum(lat_all) / len(lat_all)):.1f}ms" if lat_all else "-",
        f"히트 {sum(lat_hit) / len(lat_hit):.1f} / 미스 {sum(lat_miss) / len(lat_miss):.1f}ms" if lat_hit and lat_miss else None,
    )
    st.caption(
        f"캐시 항목 {len(ss.cache.entries)}개 · 임계값 {ss.cache.threshold:.2f} · "
        "임계값을 바꾸면 다음 질문부터 즉시 다른 히트/미스 결과를 볼 수 있습니다."
    )
    if hist:
        with st.expander("질문 로그 보기"):
            st.dataframe(pd.DataFrame(hist), width="stretch", hide_index=True)

# --------------------------------------------------------------------------- #
# Tab 2: Evaluation
# --------------------------------------------------------------------------- #
with tab_eval:
    st.markdown("#### 골든셋 실측 결과")
    if not EVAL_CSV.exists() or not EVAL_SUMMARY.exists():
        st.error("`eval/results.csv`가 없습니다. 저장소 루트에서 `python eval/run_eval.py`를 먼저 실행하세요.")
    else:
        summary = json.loads(EVAL_SUMMARY.read_text(encoding="utf-8"))
        df = pd.read_csv(EVAL_CSV)
        ret = summary["retrieval"]
        meta = summary["goldenset"]

        e1, e2, e3, e4, e5 = st.columns(5)
        e1.metric("골든셋 문항", f"{meta['n_questions']}문항", f"답변가능 {meta['n_answerable']} · 불가 {meta['n_unanswerable']}")
        e2.metric("검색 Hit@3", f"{ret['hit_at_3'] * 100:.1f}%", f"{ret['hit_at_3_count']}/{ret['n_answerable']}")
        e3.metric("출처 정확도@1", f"{ret['hit_at_1'] * 100:.1f}%", f"{ret['hit_at_1_count']}/{ret['n_answerable']}")
        e4.metric("근거 부족 거절률", f"{ret['abstention_accuracy'] * 100:.1f}%", f"{ret['abstention_correct']}/{ret['n_unanswerable']}")
        e5.metric("평균 응답(캐시 미스)", f"{ret['avg_retrieval_answer_ms']:.1f}ms")

        default_row = df.iloc[(df["threshold"] - 0.75).abs().argsort()[:1]]
        d0 = default_row.iloc[0]
        st.markdown(
            f"**기본 임계값 0.75 실측:** 캐시 히트 {int(d0['cache_hits'])}건 / {int(d0['n_questions'])}문항 "
            f"(히트율 {d0['cache_hit_rate'] * 100:.1f}%), 오답 캐시 {int(d0['wrong_cache_hits'])}건, "
            f"절약된 호출 {int(d0['saved_llm_calls'])}회 · 캐시 히트 평균 {d0['avg_hit_ms']:.1f}ms vs 미스 평균 {d0['avg_miss_ms']:.1f}ms."
        )

        show_cols = [
            "threshold",
            "cache_hits",
            "cache_hit_rate",
            "wrong_cache_hits",
            "wrong_cache_rate",
            "cross_intent_hits",
            "saved_llm_calls",
            "avg_response_ms",
            "avg_hit_ms",
            "avg_miss_ms",
            "abstention_accuracy",
        ]
        table = df[show_cols].rename(
            columns={
                "threshold": "임계값",
                "cache_hits": "캐시 히트",
                "cache_hit_rate": "히트율",
                "wrong_cache_hits": "오답 캐시",
                "wrong_cache_rate": "오답률",
                "cross_intent_hits": "교차 의도 히트",
                "saved_llm_calls": "절약 호출",
                "avg_response_ms": "평균 응답(ms)",
                "avg_hit_ms": "히트(ms)",
                "avg_miss_ms": "미스(ms)",
                "abstention_accuracy": "거절률",
            }
        )
        st.dataframe(
            table.style.format(
                {
                    "임계값": "{:.2f}",
                    "히트율": "{:.1%}",
                    "오답률": "{:.1%}",
                    "평균 응답(ms)": "{:.1f}",
                    "히트(ms)": "{:.1f}",
                    "미스(ms)": "{:.1f}",
                    "거절률": "{:.0%}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        chart_df = df[["threshold", "cache_hit_rate", "wrong_cache_rate"]].melt(
            id_vars="threshold", var_name="metric", value_name="value"
        )
        chart_df["metric"] = chart_df["metric"].map({"cache_hit_rate": "캐시 히트율", "wrong_cache_rate": "오답 캐시율"})
        ch1 = (
            alt.Chart(chart_df)
            .mark_line(point=True)
            .encode(
                x=alt.X("threshold:Q", title="캐시 유사도 임계값", scale=alt.Scale(domain=[0.55, 0.95])),
                y=alt.Y("value:Q", title="비율", axis=alt.Axis(format="%")),
                color=alt.Color("metric:N", title=None, scale=alt.Scale(range=["#0ea5e9", "#dc2626"])),
            )
            .properties(height=260, title="임계값별 캐시 히트율 · 오답 캐시율")
        )
        lat_df = df[["threshold", "avg_hit_ms", "avg_miss_ms"]].melt(id_vars="threshold", var_name="metric", value_name="ms")
        lat_df["metric"] = lat_df["metric"].map({"avg_hit_ms": "캐시 히트 평균", "avg_miss_ms": "미스 평균(검색+발췌)"})
        ch2 = (
            alt.Chart(lat_df)
            .mark_line(point=True)
            .encode(
                x=alt.X("threshold:Q", title="캐시 유사도 임계값", scale=alt.Scale(domain=[0.55, 0.95])),
                y=alt.Y("ms:Q", title="응답 시간(ms)"),
                color=alt.Color("metric:N", title=None),
            )
            .properties(height=260, title="임계값별 평균 응답 시간")
        )
        cc1, cc2 = st.columns(2)
        cc1.altair_chart(ch1, width="stretch")
        cc2.altair_chart(ch2, width="stretch")

        with st.expander("평가 방법론 · 문항별 결과"):
            st.markdown(
                f"""
- **코퍼스**: LH 공개 공고문 3건 → 청크 {summary['corpus']['n_chunks']}개 (평균 {summary['corpus']['avg_chars']}자)
- **검색**: 정규화 토큰 BM25(본문 + 섹션 제목 필드) 0.65 + 문자 n-gram TF-IDF 코사인 0.35
- **측정 조건**: LLM API 키 없이 폴백(검색 근거 발췌) 모드로 실제 파이프라인 실행, `eval/run_eval.py`
- **골든셋**: 답변 가능 {meta['n_answerable']}문항(의도 16종, 그중 8개는 같은 의도의 다른 표현) + 공고문에 없는 질문 {meta['n_unanswerable']}문항
- **Hit@3**: 상위 3개 청크 안에 정답 근거 문단(문서·페이지·핵심 키워드로 사전 정의)이 포함된 비율
- **출처 정확도@1**: 1위 청크가 정답 근거 문단인 비율
- **오답 캐시**: 캐시 히트가 다른 의도의 질문에서 발생(교차 의도)했거나, 캐시된 응답의 근거가 현재 질문을 뒷받침하지 못한 건수
- **응답 시간**: 같은 프로세스에서 `time.perf_counter()`로 측정한 평균값(환경에 따라 달라질 수 있음)
"""
            )
            items = pd.DataFrame(summary["retrieval_items"])[
                ["id", "kind", "question", "answerable", "top_chunk", "hit_at_1", "hit_at_3", "answer_mode", "top_score"]
            ]
            st.dataframe(items, width="stretch", hide_index=True)
            st.caption("원자료: `eval/results.csv`, `eval/results_summary.json` · 문항 정의: `eval/goldenset.jsonl`")

st.divider()
st.caption(
    "CacheQ · 1인 프로젝트 · 기존 팀 프로젝트(EcoCache: 교내 공지 RAG + 시맨틱 캐시) 경험을 바탕으로 "
    "공개 LH 공고문을 대상으로 새로 1인 구현한 독립 프로젝트입니다. "
    "Streamlit Community Cloud는 12시간 무방문 시 잠들며, 첫 방문 시 'Yes, get this app back up!'을 한 번 누르면 기동합니다."
)
