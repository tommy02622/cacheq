from rag.cache import SemanticCache


def test_paraphrase_similarity_is_high_and_unrelated_is_low(retriever):
    emb = retriever.embedder
    assert emb.query_similarity("신청 자격이 뭐야?", "자격 요건 알려줘") >= 0.80
    assert emb.query_similarity("제출 서류 알려줘", "무슨 서류를 제출해야 해?") >= 0.80
    assert emb.query_similarity("언제 신청해야 해?", "신청 기간 알려줘") >= 0.80
    assert emb.query_similarity("신청 자격이 뭐야?", "제출 서류 알려줘") < 0.30
    assert emb.query_similarity("임대기간은 얼마야?", "소득 기준이 뭐야?") < 0.30


def test_document_scoped_question_does_not_match_generic_one(retriever):
    emb = retriever.embedder
    sim = emb.query_similarity("청년 매입임대 보증금과 월 임대료는 얼마야?", "기숙사형 청년주택 보증금은 얼마야?")
    assert sim < 0.75  # default threshold blocks this cross-document reuse


def test_cache_miss_then_hit_on_paraphrase(retriever, answerer):
    cache = SemanticCache(retriever.embedder, threshold=0.75)
    q1 = "청년 매입임대 신청 자격이 뭐야?"
    first = cache.lookup(q1)
    assert not first.hit and first.entry is None
    resp = answerer.answer(q1)
    cache.store(q1, resp)

    second = cache.lookup("청년 매입임대 자격 요건 알려줘")
    assert second.hit
    assert second.matched_query == q1
    assert second.entry.response is resp
    assert second.similarity >= 0.75
    assert cache.stats()["hits"] == 1 and cache.stats()["lookups"] == 2


def test_threshold_controls_hit(retriever, answerer):
    q1 = "재계약 가능해?"
    para = "계약 연장할 수 있나요?"
    emb = retriever.embedder
    sim = emb.query_similarity(q1, para)

    for th, expect_hit in [(0.75, True), (min(0.999, sim + 0.01), False)]:
        cache = SemanticCache(emb, threshold=th)
        cache.store(q1, answerer.answer(q1))
        look = cache.lookup(para)
        assert look.hit is expect_hit, f"threshold={th}, sim={sim}"


def test_clear_resets_stats(retriever, answerer):
    cache = SemanticCache(retriever.embedder, threshold=0.75)
    resp = answerer.answer("중복 신청 가능해?")
    cache.store("중복 신청 가능해?", resp)
    cache.lookup("중복 신청 가능해?")
    assert cache.hits == 1
    cache.clear()
    assert cache.stats()["lookups"] == 0 and cache.stats()["entries"] == 0
