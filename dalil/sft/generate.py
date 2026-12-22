"""Synthetic grounded-QA data for LoRA fine-tuning and evaluation (teacher: Gemini).

Goal of the fine-tune: *behaviour*, not facts — answer from the CONTEXT only,
cite [n], mirror the user's language (incl. Darija/Arabizi), refuse when the
answer is absent. Facts stay in the retriever (no memorisation, unlike the
course's NovaBot example, whose fine-tuned model hallucinated unseen facts).

Pipeline
--------
1. **Split by document** (70/15/15, seeded): every chunk of a document lands in
   one split, so no test question can be answered from a passage seen in
   training (prevents leakage between SFT train and the RAG evaluation set).
2. **Sample gold chunks**, stratified by source, with >= 40 words.
3. **Teacher call** (batched, ``--per-call`` chunks per request to respect
   free-tier quotas): for each gold chunk and an assigned target language
   (fr/en/ar/darija round-robin), Gemini writes {question, answer, refusal},
   with the answer grounded only in that chunk.
4. **Assemble examples** with the exact inference prompt (``build_messages``):
   * answerable (80%): gold + 4 BM25 hard-negative distractors from *other*
     documents, shuffled; the teacher's citation [1] is remapped to the gold's
     position k -> the model must locate evidence, not copy position 1;
   * unanswerable (20%): the same question with distractors only; target is
     the teacher's refusal in that language.

Outputs: data/sft/{train,val,test}.jsonl — one example per line:
  {"id", "split", "lang", "answerable", "gold_chunk_id", "question", "answer",
   "messages": [...system, user...], "target": "..."}
``test`` doubles as the RAG evaluation set (question -> gold_chunk_id).

Usage:  GEMINI_API_KEY=... python -m dalil.sft.generate --n 2000 [--model gemini-2.5-flash-lite]
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from dalil.config import DATA_DIR
from dalil.llm.backends import GeminiGenerator, complete
from dalil.llm.prompts import build_messages
from dalil.rag.retriever import INDEX_DIR, load_chunks

log = logging.getLogger(__name__)
OUT_DIR: Path = DATA_DIR / "sft"
SEED = 13
LANGS = ("fr", "darija", "ar", "en")
SPLIT_FRAC = {"train": 0.70, "val": 0.15, "test": 0.15}
N_DISTRACTORS = 4
P_UNANSWERABLE = 0.20

TEACHER_PROMPT = """You create training data for a grounded travel assistant about Algeria.
For EACH passage below, write one realistic traveller question whose answer is contained in that passage, then the ideal answer.

Rules for each item:
- "question": written in the requested language. For "darija", write Algerian Darija in Latin letters (Arabizi) the way young Algerians text, e.g. "wach kayen ...", "kifach nrouh l ...", "chhal ...". For "ar", Modern Standard Arabic. Questions must be specific to the passage (name the place) and natural, not copied phrases.
- "answer": in the SAME language as the question, 1-4 sentences, using ONLY facts from the passage, each factual sentence ending with the citation [1]. No outside knowledge, no invented numbers.
- "refusal": in the same language, one or two sentences politely saying the sources do not contain this information and suggesting how to rephrase. No citation.

Return ONLY a JSON list, one object per passage, in order: [{{"id": "...", "question": "...", "answer": "...", "refusal": "..."}}]

{items}"""


# ------------------------------------------------------------------ helpers
def split_by_document(chunks: list[dict[str, Any]], seed: int = SEED) -> dict[str, str]:
    """doc_id -> split name. Deterministic given the seed."""
    docs = sorted({c["doc_id"] for c in chunks})
    random.Random(seed).shuffle(docs)
    n = len(docs)
    cut1, cut2 = int(n * SPLIT_FRAC["train"]), int(n * (SPLIT_FRAC["train"] + SPLIT_FRAC["val"]))
    return {d: ("train" if i < cut1 else "val" if i < cut2 else "test") for i, d in enumerate(docs)}


def sample_gold(chunks: list[dict[str, Any]], n: int, seed: int = SEED) -> list[dict[str, Any]]:
    """Stratified by source (proportional, but each source >= 10% of its share cap)."""
    rng = random.Random(seed)
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in chunks:
        if c["n_words"] >= 40 and c["source"] != "open-meteo":
            by_src[c["source"]].append(c)
    total = sum(len(v) for v in by_src.values())
    picked: list[dict[str, Any]] = []
    for src, cs in sorted(by_src.items()):
        k = min(len(cs), max(round(n * len(cs) / total), n // 10))
        picked += rng.sample(cs, k)
    rng.shuffle(picked)
    return picked[:n]


def _parse_json_list(raw: str) -> list[dict[str, Any]]:
    """Parse the teacher's JSON list; if it is malformed, salvage the valid objects."""
    m = re.search(r"\[.*\]", raw, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    objs = []
    for frag in re.findall(r"\{[^{}]*\}", raw, re.S):  # flat objects only, as requested
        try:
            objs.append(json.loads(frag))
        except json.JSONDecodeError:
            continue
    if not objs:
        raise ValueError("no parsable JSON in teacher output")
    return objs


def assemble(item: dict[str, Any], gold: dict[str, Any], distractors: list[dict[str, Any]],
             answerable: bool, rng: random.Random) -> dict[str, Any]:
    ctx = distractors[:N_DISTRACTORS]
    if answerable:
        pos = rng.randrange(len(ctx) + 1)  # gold at a random position, not always [1]
        ctx = ctx[:pos] + [gold] + ctx[pos:]
        target = item["answer"].replace("[1]", f"[{pos + 1}]")
    else:
        target = item["refusal"]
    msgs = build_messages(item["question"], ctx, item["lang"])
    return {"question": item["question"], "lang": item["lang"], "answerable": answerable,
            "gold_chunk_id": gold["chunk_id"], "context_ids": [c["chunk_id"] for c in ctx],
            "answer": item["answer"], "messages": msgs, "target": target}


class Distractors:
    """BM25 hard negatives: lexically similar passages from other documents."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        import pickle

        import numpy as np

        from dalil.rag.text import tokenize
        with (INDEX_DIR / "bm25.pkl").open("rb") as fh:
            self.bm25 = pickle.load(fh)
        self.chunks, self.np, self.tok = chunks, np, tokenize

    def __call__(self, gold: dict[str, Any], split_of: dict[str, str], k: int) -> list[dict[str, Any]]:
        scores = self.bm25.get_scores(self.tok(gold["text"][:600]))
        out = []
        for i in self.np.argsort(-scores):
            c = self.chunks[i]
            # Other document, and same split: distractors must not leak test docs into train.
            if c["doc_id"] != gold["doc_id"] and split_of[c["doc_id"]] == split_of[gold["doc_id"]]:
                out.append(c)
                if len(out) == k:
                    break
        return out


# --------------------------------------------------------------------- main
class _Throttle:
    """Thread-safe minimum spacing between request starts (requests/minute cap)."""

    def __init__(self, rpm: int) -> None:
        self.interval, self.next_t, self.lock = 60.0 / rpm, 0.0, threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_t)
            self.next_t = start + self.interval
        time.sleep(max(0.0, start - now))


def _teach(teacher: GeminiGenerator, batch: list[dict[str, Any]], langs: list[str]) -> list[dict[str, Any]]:
    items = "\n\n".join(f'### id: {g["chunk_id"]} | language: {lang}\n{g["text"]}'
                        for g, lang in zip(batch, langs))
    raw = complete(teacher, [{"role": "user", "content": TEACHER_PROMPT.format(items=items)}],
                   max_new_tokens=4096, temperature=0.7)
    out = []
    objs = [o for o in _parse_json_list(raw) if isinstance(o, dict)]
    by_id = {str(o.get("id", "")).strip(): o for o in objs}
    # Match by echoed id; fall back to position only when the list is complete and ids are missing.
    positional = len(objs) == len(batch) and not any(g["chunk_id"] in by_id for g in batch)
    for k, (g, lang) in enumerate(zip(batch, langs)):
        o = objs[k] if positional else by_id.get(g["chunk_id"])
        if o is None:
            continue
        if all(o.get(k) for k in ("question", "answer", "refusal")) and "[1]" in o["answer"]:
            out.append({"gold_chunk_id": g["chunk_id"], "lang": lang,
                        **{k: o[k] for k in ("question", "answer", "refusal")}})
    return out  # items that ignored the citation rule are dropped


def main(n: int, per_call: int, model: str | None, rpm: int, workers: int = 4,
         cache: Path | None = None) -> None:
    rng = random.Random(SEED)
    chunks = load_chunks(INDEX_DIR / "chunks.jsonl")
    split_of = split_by_document(chunks)
    golds = sample_gold(chunks, n)
    teacher = GeminiGenerator(model=model)
    teacher.response_mime_type = "application/json"  # removes malformed-JSON failures
    distract = Distractors(chunks)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Resumable cache of teacher outputs; put it on Drive so a disconnect loses nothing.
    raw_path = cache or OUT_DIR / "teacher_raw.jsonl"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["gold_chunk_id"] for l in raw_path.read_text("utf-8").splitlines()} \
        if raw_path.exists() else set()
    # Language is a function of the gold's position in the sample -> stable across resumes.
    lang_of = {g["chunk_id"]: LANGS[i % len(LANGS)] for i, g in enumerate(golds)}
    todo = [g for g in golds if g["chunk_id"] not in done]
    batches = [todo[b:b + per_call] for b in range(0, len(todo), per_call)]
    log.info("%d gold chunks, %d cached, %d to generate (%d calls, %d workers, <=%d rpm)",
             len(golds), len(done), len(todo), len(batches), workers, rpm)
    throttle, write_lock = _Throttle(rpm), threading.Lock()
    n_ok = n_failed = 0

    def run(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        throttle.wait()
        return _teach(teacher, batch, [lang_of[g["chunk_id"]] for g in batch])

    with raw_path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run, b) for b in batches]
        for k, fut in enumerate(as_completed(futures), start=1):
            try:
                rows = fut.result()
            except Exception as exc:  # noqa: BLE001
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status in (400, 401, 403, 404):  # bad key / model: retrying cannot help
                    for f in futures:
                        f.cancel()
                    raise SystemExit(f"Gemini request rejected ({status}): {exc}") from exc
                n_failed += 1
                log.warning("batch failed (%d so far): %s", n_failed, exc)
                continue
            with write_lock:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                fh.flush()
            n_ok += len(rows)
            if k % 10 == 0 or k == len(batches):
                log.info("%d/%d calls done, %d examples kept, %d failed calls", k, len(batches), n_ok, n_failed)

    # Assemble final examples from the cache (cheap; re-runnable with new settings).
    by_id = {c["chunk_id"]: c for c in chunks}
    files = {s: (OUT_DIR / f"{s}.jsonl").open("w", encoding="utf-8") for s in SPLIT_FRAC}
    counts: dict[str, int] = defaultdict(int)
    for line in raw_path.read_text("utf-8").splitlines():
        item = json.loads(line)
        gold = by_id.get(item["gold_chunk_id"])
        if gold is None:
            continue
        split = split_of[gold["doc_id"]]
        ex = assemble(item, gold, distract(gold, split_of, N_DISTRACTORS),
                      answerable=rng.random() >= P_UNANSWERABLE, rng=rng)
        ex.update(id=f"{split}-{counts[split]:05d}", split=split)
        files[split].write(json.dumps(ex, ensure_ascii=False) + "\n")
        counts[split] += 1
    for f in files.values():
        f.close()
    log.info("examples per split: %s", dict(counts))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=2000, help="gold chunks to sample")
    ap.add_argument("--per-call", type=int, default=5, help="items per teacher request")
    ap.add_argument("--model", default=None, help="Gemini model (default: $GEMINI_MODEL, else auto-picked)")
    ap.add_argument("--rpm", type=int, default=8, help="max teacher requests started per minute")
    ap.add_argument("--workers", type=int, default=4, help="concurrent teacher requests")
    ap.add_argument("--cache", type=Path, default=None, help="teacher cache file (e.g. on Google Drive)")
    a = ap.parse_args()
    main(a.n, a.per_call, a.model, a.rpm, a.workers, a.cache)
