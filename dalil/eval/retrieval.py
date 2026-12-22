"""Retrieval evaluation and ablation on the held-out test questions.

Ground truth: each answerable test question was generated from one gold chunk
(data/sft/test.jsonl). Because the gold is a single chunk while near-duplicate
passages exist (overlap, multilingual versions), we report two granularities:
  * chunk-level  — the exact gold chunk is retrieved;
  * doc-level    — any chunk of the gold document is retrieved (lenient).

Metrics: Hit@k (k = 1, 5) and MRR@10 (mean reciprocal rank, 0 if not in top 10),
overall and per question language — the per-language view shows where
cross-lingual retrieval and Darija rewriting matter.

Variants (each adds one component, i.e. an ablation ladder):
  bm25 · dense · hybrid (RRF) · hybrid+wilaya · +rerank · +rerank+rewrite

Usage:  python -m dalil.eval.retrieval [--limit 300] [--device cuda]
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from dalil.config import DATA_DIR
from dalil.rag.retriever import HybridRetriever, RetrievalConfig
from dalil.rag.rewrite import rewrite_rules

log = logging.getLogger(__name__)
OUT = DATA_DIR / "eval"

VARIANTS: dict[str, dict] = {
    "bm25": dict(use_dense=False, use_rerank=False, use_wilaya_prior=False),
    "dense": dict(use_bm25=False, use_rerank=False, use_wilaya_prior=False),
    "hybrid": dict(use_rerank=False, use_wilaya_prior=False),
    "hybrid+wilaya": dict(use_rerank=False),
    "hybrid+wilaya+rerank": dict(),
}
REWRITE_VARIANT = "hybrid+wilaya+rerank+rewrite"


def reciprocal_rank(ranked: list[str], gold: str, k: int = 10) -> float:
    for i, x in enumerate(ranked[:k], start=1):
        if x == gold:
            return 1.0 / i
    return 0.0


def evaluate(retriever: HybridRetriever, questions: list[dict], use_rewrite: bool) -> dict:
    per: dict[str, list[dict]] = defaultdict(list)
    t0 = time.perf_counter()
    for q in questions:
        query = rewrite_rules(q["question"]).query if use_rewrite else q["question"]
        hits = retriever.retrieve(query, top_k=10)
        ids = [h.chunk["chunk_id"] for h in hits]
        docs = [h.chunk["doc_id"] for h in hits]
        gold_doc = q["gold_chunk_id"].split("#")[0]
        row = {"hit1": float(ids[:1] == [q["gold_chunk_id"]]),
               "hit5": float(q["gold_chunk_id"] in ids[:5]),
               "mrr": reciprocal_rank(ids, q["gold_chunk_id"]),
               "doc_hit5": float(gold_doc in docs[:5]),
               "doc_mrr": reciprocal_rank(docs, gold_doc)}
        per["all"].append(row)
        per[q["lang"]].append(row)
    ms = (time.perf_counter() - t0) * 1000 / max(1, len(questions))
    return {lang: {m: round(sum(r[m] for r in rows) / len(rows), 4) for m in rows[0]} | {"n": len(rows)}
            for lang, rows in per.items()} | {"latency_ms": round(ms, 1)}


def main(limit: int | None, device: str | None) -> dict:
    path = DATA_DIR / "sft" / "test.jsonl"
    qs = [json.loads(l) for l in path.read_text("utf-8").splitlines()]
    qs = [q for q in qs if q["answerable"]][:limit]
    log.info("%d answerable test questions", len(qs))
    base = HybridRetriever(RetrievalConfig(), device=device)
    results = {}
    for name, overrides in VARIANTS.items():
        base.cfg = replace(RetrievalConfig(), **overrides)
        results[name] = evaluate(base, qs, use_rewrite=False)
        log.info("%-28s %s", name, results[name]["all"])
    base.cfg = RetrievalConfig()
    results[REWRITE_VARIANT] = evaluate(base, qs, use_rewrite=True)
    log.info("%-28s %s", REWRITE_VARIANT, results[REWRITE_VARIANT]["all"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "retrieval_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    main(a.limit, a.device)
