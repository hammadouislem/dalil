"""Build the BM25 and Chroma indexes from data/processed/chunks.jsonl.

The chunk file is copied into the index directory so an index is
self-contained (it can be zipped to Google Drive and loaded on Colab).

Usage:  python -m dalil.rag.build_index [--model intfloat/multilingual-e5-base] [--device cuda]
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import shutil
import time

from rank_bm25 import BM25Okapi

from dalil.config import PROCESSED_DIR
from dalil.rag.retriever import INDEX_DIR, collection_name, load_chunks
from dalil.rag.text import tokenize

log = logging.getLogger(__name__)
_META_KEYS = ("doc_id", "source", "lang", "title", "section", "url", "wilaya_code", "wilaya",
              "lat", "lon", "image", "place_type")


def build_bm25(chunks: list[dict]) -> BM25Okapi:
    # Okapi defaults k1=1.5, b=0.75 (Robertson & Zaragoza, 2009).
    return BM25Okapi([tokenize(c["text"]) for c in chunks])


def build_dense(chunks: list[dict], model_name: str, device: str | None, batch_size: int) -> None:
    import chromadb
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    t0 = time.perf_counter()
    # e5 models are trained with "query: " / "passage: " prefixes; omitting them hurts recall.
    emb = model.encode([f"passage: {c['text']}" for c in chunks], batch_size=batch_size,
                       normalize_embeddings=True, show_progress_bar=True)
    log.info("embedded %d chunks in %.0fs (dim=%d)", len(chunks), time.perf_counter() - t0, emb.shape[1])
    client = chromadb.PersistentClient(path=str(INDEX_DIR / "chroma"))
    name = collection_name(model_name)
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    col = client.create_collection(name, metadata={"hnsw:space": "cosine", "model": model_name})
    for i in range(0, len(chunks), 2000):  # Chroma max batch size
        part = chunks[i:i + 2000]
        col.add(ids=[c["chunk_id"] for c in part],
                embeddings=emb[i:i + 2000].tolist(),
                documents=[c["text"] for c in part],
                metadatas=[{k: c[k] for k in _META_KEYS if c.get(k) is not None} for c in part])
    log.info("chroma collection %s: %d vectors", name, col.count())


def main(model: str, device: str | None, batch_size: int, skip_dense: bool) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(PROCESSED_DIR / "chunks.jsonl", INDEX_DIR / "chunks.jsonl")
    chunks = load_chunks(INDEX_DIR / "chunks.jsonl")
    with (INDEX_DIR / "bm25.pkl").open("wb") as fh:
        pickle.dump(build_bm25(chunks), fh)
    log.info("bm25 index: %d docs", len(chunks))
    if not skip_dense:
        build_dense(chunks, model, device, batch_size)
    (INDEX_DIR / "manifest.json").write_text(json.dumps(
        {"n_chunks": len(chunks), "embed_model": None if skip_dense else model,
         "built": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="intfloat/multilingual-e5-base")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--skip-dense", action="store_true")
    a = ap.parse_args()
    main(a.model, a.device, a.batch_size, a.skip_dense)
