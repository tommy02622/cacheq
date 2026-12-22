"""Corpus loading, page parsing and chunking for CacheQ.

The demo corpus is three public LH (Korea Land & Housing Corporation) documents:
  - 2026년 4차 서울지역본부 청년매입임대주택 예비입주자 모집공고
  - 2026년 4차 서울지역본부 기숙사형 청년주택 예비입주자 모집공고
  - 기숙사형 청년주택 관련 Q&A

Each text file was extracted from the original PDF (page markers ``=== PAGE N ===``
are preserved so chunks can cite a page number). The Q&A file has no page markers
and is split by item instead.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "docs"

# Metadata for each document. Source URLs point to the official LH 청약플러스 notice pages.
DOC_META: dict[str, dict] = {
    "maeip": {
        "doc_id": "maeip",
        "title": "2026년 4차 서울지역본부 청년매입임대주택 예비입주자 모집공고 (공고일 2026.12.03.)",
        "short_title": "청년매입임대 공고문",
        "embed_prefix": "청년 매입임대주택",
        "filename": "lh_maeip_2026.txt",
        "url": "https://apply.lh.or.kr/lhapply/apply/wt/wrtanc/selectWrtancInfo.do?aisTpCd=26&ccrCnntSysDsCd=03&mi=1026&panId=2015122300021160&uppAisTpCd=13",
    },
    "dorm": {
        "doc_id": "dorm",
        "title": "2026년 4차 서울지역본부 기숙사형 청년주택 예비입주자 모집공고 (공고일 2026.12.03.)",
        "short_title": "기숙사형 청년주택 공고문",
        "embed_prefix": "기숙사형 청년주택",
        "filename": "lh_dorm_2026.txt",
        "url": "https://apply.lh.or.kr/lhapply/apply/wt/wrtanc/selectWrtancInfo.do?aisTpCd=10&ccrCnntSysDsCd=03&mi=1026&panId=2015122300021163&uppAisTpCd=06",
    },
    "dorm_qna": {
        "doc_id": "dorm_qna",
        "title": "기숙사형 청년주택 관련 Q&A (모집공고 첨부)",
        "short_title": "기숙사형 청년주택 Q&A",
        "embed_prefix": "기숙사형 청년주택 Q&A",
        "filename": "lh_dorm_qna_2026.txt",
        "url": "https://apply.lh.or.kr/lhapply/apply/wt/wrtanc/selectWrtancInfo.do?aisTpCd=10&ccrCnntSysDsCd=03&mi=1026&panId=2015122300021163&uppAisTpCd=06",
    },
}

DOC_ORDER = ["maeip", "dorm", "dorm_qna"]

PAGE_MARKER_RE = re.compile(r"=== PAGE (\d+) ===")
PAGE_HEADER_RE = re.compile(r"^\s*-\s*\d+\s*-\s*$")
SECTION_NUM_RE = re.compile(r"^\s*([1-9])\s*$")
BULLET_LINE_RE = re.compile(r"^\s*(■|•|ㅇ|※|\*|-|\d+\.|\d+\)|［|\[|[①②③④⑤⑥⑦⑧⑨⑩])")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    short_title: str
    page: int | None  # None for the Q&A document (no page markers)
    section: str      # e.g. "2 입주자격 및 입주자 선정기준" or "Ⅰ-1 신청자격 관련"
    text: str
    embed_text: str
    source_url: str
    heading_text: str = ""
    token_text: str = ""

    @property
    def citation(self) -> str:
        """Human-readable source label shown in the answer card."""
        if self.page is not None:
            return f"{self.short_title} p.{self.page} · {self.section}"
        return f"{self.short_title} {self.section}"

    def to_dict(self) -> dict:
        return asdict(self) | {"citation": self.citation}


def _clean(text: str) -> str:
    # Remove control characters (the PDF extraction leaves a few \x01 cells) but keep newlines.
    text = text.replace("\x01", " ").replace("\u200b", "")
    text = re.sub(r"[ \t]+", " ", text)
    return text


def _split_pages(text: str) -> dict[int | None, str]:
    parts = PAGE_MARKER_RE.split(text)
    if len(parts) == 1:
        return {None: text}
    pages: dict[int | None, str] = {}
    for i in range(1, len(parts), 2):
        pages[int(parts[i])] = parts[i + 1]
    return pages


def _split_long_line(line: str, max_chars: int) -> list[str]:
    """Split an over-long line on sentence-ish boundaries (or hard cut as a last resort)."""
    if len(line) <= max_chars:
        return [line]
    pieces: list[str] = []
    buf = ""
    for piece in re.split(r"(?<=[.다])\s+", line):
        if not piece:
            continue
        if buf and len(buf) + 1 + len(piece) > max_chars:
            pieces.append(buf.strip())
            buf = piece
        else:
            buf = f"{buf} {piece}".strip()
    if buf:
        pieces.append(buf.strip())
    out: list[str] = []
    for p in pieces:
        if len(p) <= max_chars:
            out.append(p)
        else:
            for i in range(0, len(p), max_chars):
                out.append(p[i : i + max_chars])
    return [p for p in out if p.strip()]


def _chunk_lines(lines: list[str], max_chars: int = 520, min_chars: int = 90) -> list[str]:
    """Pack lines into chunks of roughly ``max_chars`` without cutting a line in half."""
    chunks: list[str] = []
    buf: list[str] = []
    size = 0

    def flush() -> None:
        nonlocal buf, size
        if buf:
            text = "\n".join(x for x in buf if x.strip()).strip()
            if text:
                chunks.append(text)
        buf, size = [], 0

    for raw in lines:
        line = raw.rstrip()
        if not line.strip():
            continue
        for part in _split_long_line(line.strip(), max_chars):
            if buf and size + len(part) + 1 > max_chars:
                flush()
            buf.append(part)
            size += len(part) + 1
    flush()
    if len(chunks) > 1 and len(chunks[-1]) < min_chars:
        chunks[-2] = chunks[-2] + "\n" + chunks[-1]
        chunks.pop()
    return chunks


def _pack_lines_with_sub(lines_with_sub: list[tuple[str, str]], max_chars: int, min_chars: int) -> list[tuple[str, str]]:
    """Like ``_chunk_lines`` but remembers the ■ sub-heading at the chunk's first line."""
    chunks: list[tuple[str, str]] = []
    buf: list[str] = []
    buf_sub = ""
    size = 0

    def flush() -> None:
        nonlocal buf, size, buf_sub
        if buf:
            text = "\n".join(x for x in buf if x.strip()).strip()
            if text:
                chunks.append((text, buf_sub))
        buf, size, buf_sub = [], 0, ""

    for line, sub in lines_with_sub:
        if not line.strip():
            continue
        for part in _split_long_line(line.strip(), max_chars):
            if buf and size + len(part) + 1 > max_chars:
                flush()
            if not buf:
                buf_sub = sub
            buf.append(part)
            size += len(part) + 1
    flush()
    if len(chunks) > 1 and len(chunks[-1][0]) < min_chars:
        last_text, last_sub = chunks.pop()
        chunks[-1] = (chunks[-1][0] + "\n" + last_text, chunks[-1][1] or last_sub)
    return chunks


def _parse_paged_doc(doc_id: str, raw: str, max_chars: int) -> list[Chunk]:
    meta = DOC_META[doc_id]
    pages = _split_pages(raw)
    chunks: list[Chunk] = []
    current_section = "공고문 안내"
    current_sub = ""
    for page in sorted(pages):
        body = pages[page]
        lines = body.splitlines()
        # Drop the "- 3 -" page footer/header line.
        lines = [ln for ln in lines if not PAGE_HEADER_RE.match(ln)]
        kept: list[tuple[str, str]] = []
        i = 0
        while i < len(lines):
            ln = lines[i]
            if ln.strip().startswith("※ LH 청년기숙사 운영규정") or ln.strip().startswith("제1조"):
                current_section = "부록 LH 청년기숙사 운영규정"
                current_sub = ""
                kept.append((ln, current_sub))
                i += 1
                continue
            if ln.strip().startswith("■"):
                current_sub = ln.strip().lstrip("■").strip()[:40]
            m = SECTION_NUM_RE.match(ln)
            if m and i + 1 < len(lines):
                nxt = lines[i + 1].strip()
                if nxt and len(nxt) <= 30 and not BULLET_LINE_RE.match(nxt) and not SECTION_NUM_RE.match(nxt):
                    current_section = f"{m.group(1)} {nxt}"
                    current_sub = ""
                    i += 2
                    continue
            kept.append((ln, current_sub))
            i += 1
        for idx, (text, sub) in enumerate(_pack_lines_with_sub(kept, max_chars=max_chars, min_chars=90), start=1):
            prefix = f"{meta['embed_prefix']} | {current_section}"
            if sub:
                prefix += f" | {sub}"
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}-p{page:02d}-c{idx:02d}",
                    doc_id=doc_id,
                    doc_title=meta["title"],
                    short_title=meta["short_title"],
                    page=page,
                    section=current_section,
                    text=text,
                    embed_text=f"[{prefix}] {text}",
                    source_url=meta["url"],
                    heading_text=f"{current_section} {sub}".strip(),
                    token_text=f"{text}\n{'매입임대' if doc_id == 'maeip' else '기숙사형'}",
                )
            )
    return chunks


ROMAN_SECTIONS = {"Ⅰ": "I", "Ⅱ": "II", "Ⅲ": "III", "Ⅳ": "IV", "Ⅴ": "V"}
ROMAN_LINE_RE = re.compile(r"^\s*([ⅠⅡⅢⅣⅤ])\s*$")
QNUM_LINE_RE = re.compile(r"^\s*(\d{1,2})\s*$")
PIPE_LINE_RE = re.compile(r"^\s*\|\s*")


def _parse_qna_doc(doc_id: str, raw: str, max_chars: int) -> list[Chunk]:
    """Split the Q&A document by item number (Ⅰ-1, Ⅰ-2 ... Ⅲ-7)."""
    meta = DOC_META[doc_id]
    lines = _clean(raw).splitlines()
    items: list[tuple[str, str, str]] = []  # (section_label, question, body)
    roman_code, roman_title = "", ""
    i = 0
    while i < len(lines):
        ln = lines[i]
        rm = ROMAN_LINE_RE.match(ln)
        if rm:
            roman_code = ROMAN_SECTIONS.get(rm.group(1), rm.group(1))
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            roman_title = lines[j].strip() if j < len(lines) else ""
            i = j + 1
            continue
        qm = QNUM_LINE_RE.match(ln)
        if qm and i + 1 < len(lines) and PIPE_LINE_RE.match(lines[i + 1]):
            qnum = qm.group(1)
            question = PIPE_LINE_RE.sub("", lines[i + 1]).strip()
            j = i + 2
            body: list[str] = []
            while j < len(lines):
                if ROMAN_LINE_RE.match(lines[j]):
                    break
                if QNUM_LINE_RE.match(lines[j]) and j + 1 < len(lines) and PIPE_LINE_RE.match(lines[j + 1]):
                    break
                body.append(lines[j])
                j += 1
            body_text = "\n".join(body).strip()
            section_label = f"{roman_code}-{qnum} {roman_title}".strip()
            items.append((section_label, question, body_text))
            i = j
            continue
        i += 1

    chunks: list[Chunk] = []
    for seq, (section_label, question, body) in enumerate(items, start=1):
        text = f"Q. {question}\n{body}".strip()
        roman_match = re.match(r"([IVX]+)-", section_label)
        roman_code = roman_match.group(1) if roman_match else "Q"
        for idx, part in enumerate(_chunk_lines(text.splitlines(), max_chars=max_chars, min_chars=60), start=1):
            suffix = "" if len(text) <= max_chars else f" ({idx})"
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}-{roman_code}-q{seq:02d}-c{idx:02d}",
                    doc_id=doc_id,
                    doc_title=meta["title"],
                    short_title=meta["short_title"],
                    page=None,
                    section=f"{section_label}{suffix}",
                    text=part,
                    embed_text=f"[{meta['embed_prefix']} | {section_label} | {question}] {part}",
                    source_url=meta["url"],
                    token_text=f"{part}\n기숙사형",
                )
            )
    return chunks


def load_chunks(data_dir: Path | str = DATA_DIR, max_chars: int = 520) -> list[Chunk]:
    """Load all documents from ``data_dir`` and return the flattened chunk list."""
    data_dir = Path(data_dir)
    chunks: list[Chunk] = []
    for doc_id in DOC_ORDER:
        meta = DOC_META[doc_id]
        path = data_dir / meta["filename"]
        raw = _clean(path.read_text(encoding="utf-8"))
        if doc_id == "dorm_qna":
            chunks.extend(_parse_qna_doc(doc_id, raw, max_chars))
        else:
            chunks.extend(_parse_paged_doc(doc_id, raw, max_chars))
    return chunks


def chunk_stats(chunks: Iterable[Chunk]) -> dict:
    chunks = list(chunks)
    sizes = [len(c.text) for c in chunks]
    by_doc: dict[str, int] = {}
    for c in chunks:
        by_doc[c.doc_id] = by_doc.get(c.doc_id, 0) + 1
    return {
        "n_chunks": len(chunks),
        "by_doc": by_doc,
        "avg_chars": round(sum(sizes) / len(sizes), 1) if sizes else 0,
        "max_chars": max(sizes) if sizes else 0,
        "min_chars": min(sizes) if sizes else 0,
    }


def load_custom_text(text: str, name: str = "업로드 문서") -> list[Chunk]:
    """Chunk a user-uploaded TXT file (processed in session memory only, never stored)."""
    raw = _clean(text)
    meta = {
        "doc_id": "upload",
        "title": name,
        "short_title": name,
        "embed_prefix": name,
        "url": "",
    }
    pages = _split_pages(raw)
    chunks: list[Chunk] = []
    for page in sorted(pages):
        lines = pages[page].splitlines()
        for idx, part in enumerate(_chunk_lines(lines, max_chars=520), start=1):
            page_tag = f" p.{page}" if page is not None else ""
            chunks.append(
                Chunk(
                    chunk_id=f"upload{'-p' + str(page) if page is not None else ''}-c{idx:02d}",
                    doc_id="upload",
                    doc_title=meta["title"],
                    short_title=meta["short_title"],
                    page=page,
                    section=f"업로드 문서{page_tag}",
                    text=part,
                    embed_text=f"[{meta['embed_prefix']}{page_tag}] {part}",
                    source_url="",
                )
            )
    return chunks


if __name__ == "__main__":  # pragma: no cover - manual inspection helper
    cs = load_chunks()
    print(chunk_stats(cs))
    for c in cs[:5]:
        print("-", c.chunk_id, "|", c.citation, "|", c.text[:60].replace("\n", " "))
