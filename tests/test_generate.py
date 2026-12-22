from rag.embed import highlight_terms, normalize_tokens
from rag.generate import ABSTAIN_TEXT, Answerer, split_units, question_type


def test_normalize_tokens_collapse_synonyms():
    assert "자격" in normalize_tokens("신청 자격이 뭐야?")
    assert normalize_tokens("신청 자격이 뭐야?") == normalize_tokens("자격 요건 알려줘")
    assert normalize_tokens("몇 년 살 수 있어?") == ["임대기간"]
    assert "임대료" in normalize_tokens("월세 얼마야?")
    assert "보증금" in normalize_tokens("임대보증금 얼마야?")


def test_highlight_terms_include_query_words():
    terms = highlight_terms("청년 매입임대 신청 자격이 뭐야?")
    assert "매입임대" in terms or "매입임대주택" in terms
    assert "자격" in terms


def test_split_units_attaches_heading_and_merges_fragments():
    text = "■ 입주자격\n• 공고일 현재 무주택자인 미혼 청년으로서 소득 및 자산 기준을 충족하는,\n① 19세 이상 39세 이하인 사람\n12.14(월)\n~"
    units = split_units(text)
    assert units[0].startswith("■ 입주자격")
    assert "19세" in units[0]


def test_question_type():
    assert question_type("보증금은 얼마야?") == "amount"
    assert question_type("언제 신청해야 해?") == "when"
    assert question_type("중복 신청 가능해?") is None


def test_extractive_answer_has_citation_and_excerpt(answerer):
    r = answerer.answer("청년 매입임대 신청 자격이 뭐야?")
    assert r.mode == "extractive" and r.answerable
    assert not r.llm_called
    assert r.sources and "청년매입임대 공고문 p.3" in r.sources[0].citation
    assert "무주택" in r.answer or "19세" in r.answer
    assert r.sources[0].excerpt


def test_unanswerable_question_abstains(answerer):
    r = answerer.answer("금천독산동 보창 월세가 얼마인가요?")
    assert r.mode == "abstain" and not r.answerable
    assert r.answer == ABSTAIN_TEXT
    assert "찾지 못했습니다" in r.answer


def test_all_unanswerable_examples_abstain(answerer):
    for q in ["전세자금대출 이자 지원도 되나요?", "이사비용 지원이 있나요?", "청년수당은 어떻게 받아?"]:
        assert answerer.answer(q).mode == "abstain", q


def test_llm_quota_exhausted_falls_back_to_extractive(retriever):
    a = Answerer(retriever, gemini_api_key="dummy-key", daily_limit=0)
    r = a.answer("제출 서류 알려줘")
    assert r.mode == "extractive" and not r.llm_called
    assert any("한도" in n for n in r.notes)
    assert a.quota_remaining == 0
