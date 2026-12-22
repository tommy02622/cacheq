from rag.retrieve import Retriever


PRESETS = [
    ("청년 매입임대 신청 자격이 뭐야?", ["19세", "39세"]),
    ("청년 매입임대 보증금과 월 임대료는 얼마야?", ["100만원", "200만원"]),
    ("제출 서류 알려줘", ["주민등록표등본", "가족관계증명서"]),
    ("대학생도 신청할 수 있어?", ["재학생", "대학생·대학원생"]),
    ("중복 신청 가능해?", ["중복신청", "여러개의 입주자 모집공고"]),
]


def test_search_returns_top_k_sorted(retriever):
    hits = retriever.search("보증금이 얼마야?", top_k=3)
    assert len(hits) == 3
    assert [h.rank for h in hits] == [1, 2, 3]
    assert hits[0].score >= hits[1].score >= hits[2].score


def test_empty_query_returns_nothing(retriever):
    assert retriever.search("   ") == []


def test_preset_questions_find_expected_evidence(retriever):
    for question, keywords in PRESETS:
        hits = retriever.search(question, top_k=3)
        top3_text = "\n".join(h.chunk.text for h in hits)
        assert any(k in top3_text for k in keywords), f"{question!r} top-3 missed {keywords}"


def test_doc_scoping_favours_the_named_document(retriever):
    hits = retriever.search("기숙사형 청년주택 보증금은 얼마야?", top_k=3)
    assert hits[0].chunk.doc_id.startswith("dorm")
    assert any("60만원" in h.chunk.text for h in hits)

    hits = retriever.search("청년 매입임대 보증금과 월 임대료는 얼마야?", top_k=3)
    assert hits[0].chunk.doc_id == "maeip"
    assert "100만원" in hits[0].chunk.text


def test_retriever_extend_adds_upload_chunks(retriever, chunks):
    from rag.corpus import load_custom_text

    extra = load_custom_text("스마트도시 특별법 제7조에 따른 세종시 스마트도시계획 수립 절차 안내.\n" * 15, "업로드문서")
    extended = retriever.extend(extra)
    assert len(extended.chunks) == len(chunks) + len(extra)
    hits = extended.search("스마트도시계획 수립 절차", top_k=1)
    assert hits[0].chunk.doc_id == "upload"
    # original retriever must stay untouched
    assert len(retriever.chunks) == len(chunks)


def test_fit_is_deterministic(chunks):
    r1 = Retriever(chunks)
    r2 = Retriever(chunks)
    s1 = [h.chunk.chunk_id for h in r1.search("제출 서류", top_k=3)]
    s2 = [h.chunk.chunk_id for h in r2.search("제출 서류", top_k=3)]
    assert s1 == s2
