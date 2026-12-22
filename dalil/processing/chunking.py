"""Section-aware chunking.

Strategy (a standard recursive splitter specialised for wiki text):
1. split a document on MediaWiki headings (``== H ==``, any level) -> sections;
2. drop boilerplate sections (references, external links, ...);
3. inside a section, split on paragraphs, then sentences when a paragraph is
   longer than the budget;
4. greedily pack units into chunks of <= ``max_words`` with ``overlap_words``
   of trailing context carried into the next chunk of the *same* section.

Every chunk is prefixed with a context header ``Title › Section`` so it remains
self-contained once retrieved out of its page (a cheap form of "contextual
chunk headers"; it measurably helps both BM25 and dense retrieval because the
entity name appears in every passage).

Sizes are in whitespace words, not model tokens: ~220 words ~= 300-350
XLM-R/e5 tokens for French, safely below e5's 512-token limit; Arabic is
tokenised more coarsely so stays below it too.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

from dalil.processing.documents import Chunk, Document
from dalil.processing.geo import WilayaIndex

HEADING = re.compile(r"^\s*(={2,6})\s*(.+?)\s*\1\s*$", re.M)
SENTENCE = re.compile(r"(?<=[.!?؟。])\s+")
BOILERPLATE = {
    # fr
    "voir aussi", "notes et références", "références", "liens externes", "bibliographie",
    "articles connexes", "notes", "annexes", "galerie", "sources",
    # en
    "see also", "references", "external links", "further reading", "notes", "bibliography",
    "gallery", "sources", "citations",
    # ar
    "مراجع", "المراجع", "وصلات خارجية", "انظر أيضا", "انظر أيضًا", "المصادر", "مصادر", "معرض صور",
    "هوامش", "روابط خارجية",
}


@dataclass(frozen=True)
class ChunkParams:
    max_words: int = 220
    overlap_words: int = 40
    min_words: int = 25  # drop fragments shorter than this (after header)


def split_sections(text: str, title: str) -> list[tuple[str, str]]:
    """Return [(section_path, body)], with nested headings joined by ' › '."""
    sections: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    pos, current = 0, ""
    for m in HEADING.finditer(text):
        sections.append((current, text[pos:m.start()]))
        level, name = len(m.group(1)), m.group(2).strip()
        stack = [(lv, n) for lv, n in stack if lv < level] + [(level, name)]
        current = " › ".join(n for _, n in stack)
        pos = m.end()
    sections.append((current, text[pos:]))
    out = []
    for path, body in sections:
        if any(part.strip().lower() in BOILERPLATE for part in path.split(" › ") if part):
            continue
        body = body.strip()
        if body:
            out.append((path, body))
    return out


def _units(body: str, max_words: int) -> list[str]:
    """Paragraphs, with over-long paragraphs broken into sentences / hard slices."""
    units: list[str] = []
    for para in (p.strip() for p in re.split(r"\n\s*\n|\n(?=- )", body)):
        if not para:
            continue
        if len(para.split()) <= max_words:
            units.append(para)
            continue
        for sent in SENTENCE.split(para):
            words = sent.split()
            for i in range(0, len(words), max_words):  # pathological sentences
                units.append(" ".join(words[i:i + max_words]))
    return units


def pack(units: list[str], params: ChunkParams) -> list[str]:
    """Greedy packing with word overlap between consecutive chunks."""
    chunks: list[str] = []
    cur: list[str] = []
    n = 0
    for u in units:
        w = len(u.split())
        if cur and n + w > params.max_words:
            chunks.append("\n".join(cur))
            tail = " ".join(" ".join(cur).split()[-params.overlap_words:]) if params.overlap_words else ""
            cur, n = ([tail], len(tail.split())) if tail else ([], 0)
        cur.append(u)
        n += w
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def chunk_document(doc: Document, wi: WilayaIndex, params: ChunkParams = ChunkParams()) -> Iterator[Chunk]:
    wilaya = wi.name(doc.wilaya_code, "fr")
    k = 0
    for section, body in split_sections(doc.text, doc.title):
        for piece in pack(_units(body, params.max_words), params):
            n_words = len(piece.split())
            if n_words < params.min_words and doc.source != "datadz":
                continue  # cards are short by design and always kept
            header = doc.title + (f" › {section}" if section else "")
            if wilaya and doc.source != "datadz":
                header += f" ({wilaya})"
            yield Chunk(
                chunk_id=f"{doc.doc_id}#{k}", doc_id=doc.doc_id, source=doc.source, lang=doc.lang,
                title=doc.title, section=section, text=f"{header}\n{piece}", url=doc.url,
                licence=doc.licence, wilaya_code=doc.wilaya_code, wilaya=wilaya, lat=doc.lat,
                lon=doc.lon, image=doc.image, place_type=doc.place_type, n_words=n_words)
            k += 1
