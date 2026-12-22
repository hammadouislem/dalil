"""Hybrid retrieval: BM25 + dense (Chroma) -> Reciprocal Rank Fusion -> cross-encoder rerank.

Why each stage
--------------
* **BM25** (Robertson & Zaragoza, 2009) is exact on rare proper nouns
  ("Tin Taghirt", "Assekrem") that dense encoders often blur.
* **Dense retrieval** with multilingual-e5 (Wang et al., 2024, "Multilingual E5
  Text Embeddings") maps a Darija/English question and a French/Arabic passage
  into one space -> cross-lingual recall that BM25 cannot provide.
* **RRF** (Cormack, Clarke & Büttcher, SIGIR 2009): score(d) = sum_r 1/(k + rank_r(d)),
  k = 60. Rank-based, so no score calibration between BM25 and cosine is needed.
* **Cross-encoder rerank** (bge-reranker-v2-m3; Chen et al., 2024, "BGE M3-Embedding"):
  reads query and passage jointly -> much better precision@k than bi-encoders,
  but O(candidates) forward passes, so it is applied only to the fused top-N.
* **Wilaya prior** (optional): if the question names a wilaya, chunks tagged with
  it get an additive RRF-scale bonus. Soft, not a hard filter, because sites
  straddle borders (e.g. Tassili spans Illizi and Djanet).

Each stage can be switched off -> the ablation in ``dalil.eval.retrieval``.
"""

from __future__ import annotations

import json
import logging
import pickle
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from dalil.config import PROCESSED_DIR
from dalil.rag.text import normalize, tokenize

log = logging.getLogger(__name__)
INDEX_DIR: Path = PROCESSED_DIR / "index"


@dataclass(frozen=True)
class RetrievalConfig:
    embed_model: str = "intfloat/multilingual-e5-base"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    use_bm25: bool = True
    use_dense: bool = True
    use_rerank: bool = True
    use_wilaya_prior: bool = True
    k_bm25: int = 30
    k_dense: int = 30
    rrf_k: int = 60
    n_rerank: int = 20  # fused candidates passed to the cross-encoder
    top_k: int = 5
    wilaya_bonus: float = 1 / 60  # ~ one extra first-place vote in RRF units


@dataclass
class Hit:
    chunk: dict[str, Any]
    score: float
    ranks: dict[str, int] = field(default_factory=dict)  # stage -> 1-based rank (debug panel)


def rrf(rankings: Sequence[Sequence[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion over several ranked lists of ids."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


def load_chunks(path: Path = PROCESSED_DIR / "chunks.jsonl") -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class WilayaDetector:
    """Find wilaya mentions (fr / en / ar / common Latin spellings) in a query."""

    ALIASES: dict[str, tuple[str, ...]] = {  # frequent alternative spellings
        "16": ("alger", "algiers", "dzayer", "dzair"), "31": ("wahran", "wehran"),
        "06": ("bejaia", "bgayet", "bougie", "bjaya"), "25": ("qsentina", "ksentina", "constantine"),
        "13": ("tlemsen", "tilimsen"), "23": ("annaba", "bone", "3annaba"), "47": ("ghardaia", "mzab"),
        "56": ("djanet", "janet"), "11": ("tamanrasset", "tam", "hoggar", "ahaggar"),
        "15": ("tizi", "tizi ouzou"), "18": ("jijel", "djidjel"), "05": ("batna",),
    }

    def __init__(self, wilayas: dict[str, Any]) -> None:
        self._names: list[tuple[str, str]] = []
        for code, w in wilayas.items():
            for n in {w.name_fr, w.name_en, w.name_ar, *self.ALIASES.get(code, ())}:
                if n and len(n) >= 3:
                    self._names.append((normalize(n), code))
        self._names.sort(key=lambda x: -len(x[0]))  # longest match first

    def __call__(self, query: str) -> set[str]:
        q = f" {' '.join(tokenize(query))} "
        found: set[str] = set()
        for name, code in self._names:
            if f" {' '.join(tokenize(name))} " in q:
                found.add(code)
        return found


class HybridRetriever:
    def __init__(self, cfg: RetrievalConfig = RetrievalConfig(), index_dir: Path = INDEX_DIR,
                 device: str | None = None) -> None:
        self.cfg = cfg
        self.chunks = load_chunks(index_dir / "chunks.jsonl")
        self.by_id = {c["chunk_id"]: c for c in self.chunks}
        self.device = device
        self._bm25 = None
        self._collection = None
        self._embedder = None
        self._reranker = None
        self._index_dir = index_dir
        from dalil.processing.geo import wilaya_index  # lazy: needs raw data only for names
        self._detect = WilayaDetector(wilaya_index().wilayas)

    # ----------------------------------------------------------- lazy loading
    @property
    def bm25(self):
        if self._bm25 is None:
            with (self._index_dir / "bm25.pkl").open("rb") as fh:
                self._bm25 = pickle.load(fh)
        return self._bm25

    @property
    def embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(self.cfg.embed_model, device=self.device)
        return self._embedder

    @property
    def collection(self):
        if self._collection is None:
            import chromadb
            client = chromadb.PersistentClient(path=str(self._index_dir / "chroma"))
            self._collection = client.get_collection(collection_name(self.cfg.embed_model))
        return self._collection

    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(self.cfg.rerank_model, device=self.device, max_length=512)
        return self._reranker

    # ----------------------------------------------------------------- stages
    def search_bm25(self, query: str, k: int) -> list[str]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        return [self.chunks[i]["chunk_id"] for i in top if scores[i] > 0]

    def search_dense(self, query: str, k: int) -> list[str]:
        q = self.embedder.encode([f"query: {query}"], normalize_embeddings=True)
        res = self.collection.query(query_embeddings=q.tolist(), n_results=k)
        return res["ids"][0]

    def rerank(self, query: str, ids: list[str]) -> list[tuple[str, float]]:
        pairs = [(query, self.by_id[i]["text"]) for i in ids]
        scores = self.reranker.predict(pairs, batch_size=16, show_progress_bar=False)
        return sorted(zip(ids, map(float, scores)), key=lambda x: -x[1])

    # ------------------------------------------------------------------- main
    def retrieve(self, query: str, top_k: int | None = None) -> list[Hit]:
        cfg, t0 = self.cfg, time.perf_counter()
        top_k = top_k or cfg.top_k
        rankings: dict[str, list[str]] = {}
        if cfg.use_bm25:
            rankings["bm25"] = self.search_bm25(query, cfg.k_bm25)
        if cfg.use_dense:
            rankings["dense"] = self.search_dense(query, cfg.k_dense)
        if not rankings:
            raise ValueError("at least one of BM25 / dense must be enabled")
        fused = rrf(list(rankings.values()), cfg.rrf_k)
        if cfg.use_wilaya_prior and (wil := self._detect(query)):
            for cid in fused:
                if self.by_id[cid]["wilaya_code"] in wil:
                    fused[cid] += cfg.wilaya_bonus
        order = sorted(fused, key=lambda i: -fused[i])
        rank_of = {s: {cid: r for r, cid in enumerate(lst, 1)} for s, lst in rankings.items()}
        if cfg.use_rerank:
            scored = self.rerank(query, order[:cfg.n_rerank])
        else:
            scored = [(cid, fused[cid]) for cid in order]
        hits = []
        for cid, score in scored[:top_k]:
            ranks = {s: r[cid] for s, r in rank_of.items() if cid in r}
            ranks["fused"] = order.index(cid) + 1
            hits.append(Hit(self.by_id[cid], score, ranks))
        log.debug("retrieve %.0f ms", (time.perf_counter() - t0) * 1e3)
        return hits


def collection_name(model: str) -> str:
    return "dalil_" + model.split("/")[-1].replace(".", "_").replace("-", "_")[:50]
