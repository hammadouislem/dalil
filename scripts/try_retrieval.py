"""Qualitative smoke test: print top hits per pipeline variant for a few queries.

Usage: python scripts/try_retrieval.py [--no-rerank] [--query "..."]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dalil.rag.retriever import HybridRetriever, RetrievalConfig  # noqa: E402

QUERIES = [
    "Quand visiter Djanet et le Tassili ?",                     # fr, climate card + wiki
    "wach afdal blasa f bejaia lel b7ar ?",                     # Darija (Arabizi), beaches
    "ما هي المواقع الأثرية في تيمقاد؟",                            # ar, archaeology
    "How do I get to Timimoun from Algiers?",                   # en, transport
    "hammam avec eau très chaude près de Guelma",               # fr, thermal card
    "chkoun bna qasr tamentit ?",                               # Darija, heritage portal (ar)
]


def show(name: str, hits) -> None:
    print(f"  [{name}]")
    for h in hits:
        c = h.chunk
        first = c["text"].split("\n", 1)[0][:90]
        print(f"    {h.score:7.3f} {c['source']:<10} {c['lang']} {c['wilaya'] or '-':<14} {first}  {h.ranks}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--query", action="append")
    a = ap.parse_args()
    base = HybridRetriever(RetrievalConfig(top_k=4))
    variants = {"bm25": replace(base.cfg, use_dense=False, use_rerank=False),
                "dense": replace(base.cfg, use_bm25=False, use_rerank=False),
                "hybrid": replace(base.cfg, use_rerank=False)}
    if not a.no_rerank:
        variants["hybrid+rerank"] = base.cfg
    for q in a.query or QUERIES:
        print(f"\nQ: {q}")
        for name, cfg in variants.items():
            base.cfg = cfg
            show(name, base.retrieve(q))


if __name__ == "__main__":
    main()
