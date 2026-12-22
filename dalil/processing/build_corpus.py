"""Assemble the knowledge base: raw sources -> Documents -> Chunks.

Inputs  (produced by dalil.ingest.*):
  data/raw/datadz/**          structured POIs  -> verbalised cards
  data/raw/wiki/pages.jsonl   Wikivoyage + Wikipedia articles
  data/raw/heritage/pages.jsonl  Ministry of Culture heritage descriptions
Outputs:
  data/processed/documents.jsonl
  data/processed/chunks.jsonl
  data/processed/corpus_stats.json

Usage:  python -m dalil.processing.build_corpus
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from dalil.config import PROCESSED_DIR, RAW_DIR
from dalil.processing.cards import build_cards
from dalil.processing.chunking import ChunkParams, chunk_document
from dalil.processing.documents import Chunk, Document
from dalil.processing.geo import WilayaIndex, wilaya_index

log = logging.getLogger(__name__)
WIKI_LICENCE = "CC BY-SA 4.0 — {wiki} contributors"
HERITAGE_LICENCE = "Ministère de la Culture — cartes.patrimoineculturelalgerien.org"
_CLEAN_EMPTY_LINES = re.compile(r"\n{3,}")


def _wilaya_by_qid(wi: WilayaIndex) -> dict[str, str]:
    meta = json.loads((RAW_DIR / "datadz/divisions-administratives/wilayas.json").read_text("utf-8"))
    return {w["wikidata"]: f"{w['code']:02d}" for w in meta["wilayas"] if w.get("wikidata")}


def _poi_wilaya_by_qid() -> dict[str, str]:
    """QID -> wilaya code of the data-dz POI carrying it.

    Many ar/en Wikipedia articles have no coordinates; inheriting the wilaya of
    the POI they were reached from (same QID) tags them exactly.
    """
    out: dict[str, str] = {}
    for path in (RAW_DIR / "datadz").glob("*/*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            continue
        for r in data:
            qid = (r.get("refs") or {}).get("wikidata") or r.get("wikidata")
            code = r.get("wilaya_code") or re.split(r"[,·]", r.get("codes_wilaya") or "")[0].strip()
            if isinstance(qid, str) and code:
                out.setdefault(qid, code)
    return out


def wiki_documents(wi: WilayaIndex) -> Iterator[Document]:
    path = RAW_DIR / "wiki" / "pages.jsonl"
    if not path.exists():
        log.warning("no wiki pages at %s", path)
        return
    by_qid = _wilaya_by_qid(wi)
    poi_qid = _poi_wilaya_by_qid()
    by_name = {w.name_fr.lower(): c for c, w in wi.wilayas.items()} | \
              {w.name_en.lower(): c for c, w in wi.wilayas.items()}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        qid = r.get("qid") or ""
        code = by_qid.get(qid) or wi.locate(r.get("lat"), r.get("lon")) \
            or poi_qid.get(qid) or by_name.get(r["title"].lower())
        yield Document(
            doc_id=r["id"], source=r["wiki"], lang=r["lang"], title=r["title"],
            text=_CLEAN_EMPTY_LINES.sub("\n\n", r["text"]), url=r.get("url"),
            licence=WIKI_LICENCE.format(wiki=r["wiki"].capitalize()), wilaya_code=code,
            lat=r.get("lat"), lon=r.get("lon"), image=r.get("image"),
            place_type="wilaya" if r.get("qid") in by_qid else "article",
            extra={"qid": r.get("qid"), "origin": r.get("origin")})


def heritage_documents() -> Iterator[Document]:
    path = RAW_DIR / "heritage" / "pages.jsonl"
    if not path.exists():
        log.warning("no heritage pages at %s", path)
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if len(r.get("text", "").split()) < 8:
            continue  # pages with no real description
        names = " / ".join(dict.fromkeys(n for n in (r.get("name_fr"), r.get("name_ar")) if n))
        intro = f"{r['title']} — {r.get('type_label_fr') or r['type']}" + (f" ({names})" if names else "")
        lang = "ar" if re.search(r"[؀-ۿ]{3,}", r["text"]) else "fr"
        yield Document(
            doc_id=f"heritage:{r['id']}", source="heritage", lang=lang, title=r["title"],
            text=f"{intro}.\n{r['text']}", url=r["url"], licence=HERITAGE_LICENCE,
            wilaya_code=r.get("wilaya_code"), lat=r.get("lat"), lon=r.get("lon"),
            place_type=r["type"])


def dedupe(chunks: list[Chunk]) -> list[Chunk]:
    """Drop exact-duplicate passages (same body text), keeping the first."""
    seen: set[str] = set()
    out: list[Chunk] = []
    for c in chunks:
        body = c.text.split("\n", 1)[-1]
        h = hashlib.sha1(re.sub(r"\s+", " ", body).strip().lower().encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            out.append(c)
    return out


def _write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(params: ChunkParams = ChunkParams()) -> dict:
    wi = wilaya_index()
    docs: list[Document] = [*build_cards(), *wiki_documents(wi), *heritage_documents()]
    chunks = dedupe([c for d in docs for c in chunk_document(d, wi, params)])
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    _write_jsonl(PROCESSED_DIR / "documents.jsonl", (d.to_dict() for d in docs))
    _write_jsonl(PROCESSED_DIR / "chunks.jsonl", (c.to_dict() for c in chunks))
    words = sorted(c.n_words for c in chunks)
    stats = {
        "chunk_params": params.__dict__,
        "n_documents": len(docs),
        "n_chunks": len(chunks),
        "docs_by_source": Counter(d.source for d in docs),
        "chunks_by_source": Counter(c.source for c in chunks),
        "chunks_by_lang": Counter(c.lang for c in chunks),
        "chunks_with_wilaya": sum(c.wilaya_code is not None for c in chunks),
        "chunks_with_coords": sum(c.lat is not None for c in chunks),
        "wilayas_covered": len({c.wilaya_code for c in chunks if c.wilaya_code}),
        "words_per_chunk": {"p50": words[len(words) // 2], "p95": words[int(len(words) * .95)],
                            "max": words[-1]} if words else {},
    }
    (PROCESSED_DIR / "corpus_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False),
                                                    encoding="utf-8")
    log.info("corpus: %s", json.dumps(stats, ensure_ascii=False))
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
