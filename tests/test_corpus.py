from rag.corpus import chunk_stats, load_chunks, load_custom_text


def test_chunk_ids_are_unique(chunks):
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_chunk_stats_and_distribution(chunks):
    stats = chunk_stats(chunks)
    assert stats["n_chunks"] == len(chunks)
    assert stats["by_doc"]["maeip"] > 50
    assert stats["by_doc"]["dorm"] > 40
    assert stats["by_doc"]["dorm_qna"] > 25
    assert stats["max_chars"] <= 620  # 520 target + a wrapped tail line
    assert stats["avg_chars"] > 200


def test_page_markers_and_sections(chunks):
    p3 = [c for c in chunks if c.doc_id == "maeip" and c.page == 3]
    assert p3, "maeip page 3 chunks missing"
    assert any("19세" in c.text for c in p3)
    assert any(c.section.startswith("2 ") for c in p3)
    # subsection heading should be captured for table continuation chunks
    assert any("소득" in c.heading_text for c in p3)


def test_qna_items_parsed_with_section_labels(chunks):
    qna = [c for c in chunks if c.doc_id == "dorm_qna"]
    assert all(c.page is None for c in qna)
    i4 = [c for c in qna if c.section.startswith("I-4 ")]
    assert i4 and "무주택자이면" in i4[0].text
    i15 = [c for c in qna if c.section.startswith("I-15 ")]
    assert i15 and "6개월" in i15[0].text


def test_citation_format(chunks):
    maeip = next(c for c in chunks if c.doc_id == "maeip" and c.page == 3)
    assert "청년매입임대 공고문 p.3" in maeip.citation
    qna = next(c for c in chunks if c.doc_id == "dorm_qna")
    assert "기숙사형 청년주택 Q&A" in qna.citation


def test_load_custom_text_chunks_upload():
    text = "제1조 이 문서는 테스트용 업로드 문서입니다.\n" * 20
    cs = load_custom_text(text, "내 문서.txt")
    assert cs and all(c.doc_id == "upload" for c in cs)
    assert cs[0].citation.startswith("내 문서.txt")
