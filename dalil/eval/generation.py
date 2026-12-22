"""End-to-end answer evaluation: {base, fine-tuned} x {closed-book, RAG}.

For each held-out test example (answerable and unanswerable):
  * closed-book: the question alone (no CONTEXT) -> measures what the model
    "knows" and how much it hallucinates without retrieval (the baseline);
  * RAG: the exact assembled prompt (gold + distractors, or distractors only).

Automatic metrics (no judge needed):
  * citation_ok  — answerable: cites the gold passage's number;
  * abstain_ok   — unanswerable: no citation and a refusal (judge-checked below);
  * lang_ok      — detect_lang(answer) == question language (Darija vs French is
                   the hard case for small models);
LLM-as-judge (Gemini, Zheng et al., 2023 "Judging LLM-as-a-Judge"), 1-5 scales:
  * faithfulness — every claim supported by the provided passages;
  * correctness  — agrees with the reference answer.
The judge sees passages + reference, never which system produced the answer.

Usage (Colab GPU):
  python -m dalil.eval.generation --adapter /content/drive/MyDrive/DALIL/adapter --limit 200
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import defaultdict
from typing import Any

from dalil.config import DATA_DIR
from dalil.llm.backends import GeminiGenerator, Generator, HFGenerator, complete
from dalil.llm.lang import LANG_NAMES, detect_lang

log = logging.getLogger(__name__)
OUT = DATA_DIR / "eval"
_CITE = re.compile(r"\[(\d{1,2})\]")
# Refusal markers per language. The first version only knew the phrasings of
# our own ABSTAIN templates and missed most of what the fine-tuned model
# actually writes ("لا تتوفر هذه المعلومات", "Samahli, ... ma fihomch"), which
# under-reported abstention for ar/darija. Markers are generic "not available /
# sorry" phrases, not copied from specific outputs.
REFUSAL_HINTS = re.compile(
    r"pas d'information|pas cette information|ne contien|ne fourni|aucune information|je suis désolé|"
    r"couldn't find|could not find|not contain|n't contain|not provide|n't provide|no information|"
    r"i am sorry|i'm sorry|i apologi[sz]e|"
    r"لا تحتوي|لم أجد|لا توجد|لا يوجد|لا تتوفر|لا يتوفر|غير متوفر|ليست متوفرة|عذرا|عذراً|عذرًا|"
    r"ma l9itch|ma lqitch|makach|ma kaynach|ma kaynch|ma3andich|ma fih(?:om|a|oum)?ch|"
    r"\bsam(?:a)?h(?:li|ni)\b|\bsmah(?:li|ni)\b", re.I)


def is_refusal(answer: str) -> bool:
    """A refusal = a refusal marker and no citation (citing means it answered)."""
    return not _CITE.search(answer) and bool(REFUSAL_HINTS.search(answer))

CLOSED_BOOK_SYSTEM = ("You are Dalil, a travel guide for Algeria. Answer the question in {language}. "
                      "If you are not sure, say you don't know.")

JUDGE_PROMPT = """You are grading an answer from a travel assistant. Be strict.

PASSAGES given to the assistant (may be empty):
{passages}

QUESTION: {question}
REFERENCE ANSWER: {reference}
ANSWER TO GRADE: {answer}

Score two criteria from 1 (worst) to 5 (best):
- faithfulness: every factual claim in the ANSWER is supported by the PASSAGES (if there are no passages, any specific factual claim is unsupported). A justified refusal is fully faithful (5).
- correctness: the ANSWER agrees with the REFERENCE ANSWER (if the reference is a refusal, a refusal scores 5 and any attempted answer scores 1).
Return ONLY JSON: {{"faithfulness": n, "correctness": n}}"""


def closed_book_messages(ex: dict[str, Any]) -> list[dict[str, str]]:
    return [{"role": "system", "content": CLOSED_BOOK_SYSTEM.format(language=LANG_NAMES[ex["lang"]])},
            {"role": "user", "content": ex["question"]}]


def auto_metrics(ex: dict[str, Any], answer: str, rag: bool) -> dict[str, float]:
    cites = {int(n) for n in _CITE.findall(answer)}
    m: dict[str, float] = {"lang_ok": float(detect_lang(answer) == ex["lang"])}
    if rag and ex["answerable"]:
        gold_pos = ex["context_ids"].index(ex["gold_chunk_id"]) + 1
        m["citation_ok"] = float(gold_pos in cites)
    if ex["answerable"]:
        m["false_refusal"] = float(is_refusal(answer))  # over-abstention, lower is better
    else:
        m["abstain_ok"] = float(is_refusal(answer))
    return m


def rescore() -> dict[str, Any]:
    """Recompute the refusal-based metrics from saved answers (no model, no GPU).

    lang_ok / citation_ok / judge scores are kept as stored; only abstain_ok and
    false_refusal are recomputed, so a fix to the refusal detector can be applied
    to an existing run.
    """
    results: dict[str, Any] = {}
    for path in sorted(OUT.glob("answers_*.jsonl")):
        name = path.stem.removeprefix("answers_")
        rows = [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]
        for r in rows:
            r["metrics"].pop("abstain_ok", None)
            r["metrics"].pop("false_refusal", None)
            key = "false_refusal" if r["answerable"] else "abstain_ok"
            r["metrics"][key] = float(is_refusal(r["answer"]))
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", "utf-8")
        results[name] = summarise(rows)
    (OUT / "generation_results.json").write_text(json.dumps(results, indent=2), "utf-8")
    return results


def judge(j: Generator, ex: dict[str, Any], answer: str, rag: bool) -> dict[str, float]:
    passages = ex["messages"][-1]["content"].split("CONTEXT:\n", 1)[-1].rsplit("\n\nQUESTION:", 1)[0] if rag else ""
    ref = ex["answer"] if ex["answerable"] else "(refusal: the information is not available)"
    try:
        raw = complete(j, [{"role": "user", "content": JUDGE_PROMPT.format(
            passages=passages or "(none)", question=ex["question"], reference=ref, answer=answer)}],
            max_new_tokens=60, temperature=0.0)
        obj = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))  # type: ignore[union-attr]
        return {"faithfulness": float(obj["faithfulness"]), "correctness": float(obj["correctness"])}
    except Exception as exc:  # noqa: BLE001
        log.warning("judge failed: %s", exc)
        return {}


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("all", "answerable", "unanswerable", "fr", "en", "ar", "darija"):
        sel = [r for r in rows if key == "all" or r["lang"] == key
               or (key == "answerable" and r["answerable"]) or (key == "unanswerable" and not r["answerable"])]
        if not sel:
            continue
        metrics = defaultdict(list)
        for r in sel:
            for k, v in r["metrics"].items():
                metrics[k].append(v)
        out[key] = {k: round(sum(v) / len(v), 3) for k, v in metrics.items()} | {"n": len(sel)}
    return out


def main(base_model: str, adapter: str | None, limit: int, use_judge: bool) -> None:
    exs = [json.loads(l) for l in (DATA_DIR / "sft" / "test.jsonl").read_text("utf-8").splitlines()][:limit]
    j = GeminiGenerator() if use_judge else None
    systems: dict[str, HFGenerator] = {"base": HFGenerator(base_model)}
    results: dict[str, Any] = {}
    OUT.mkdir(parents=True, exist_ok=True)
    for sys_name in (["base", "lora"] if adapter else ["base"]):
        if sys_name == "lora":
            del systems["base"]  # free GPU memory before loading the merged LoRA model
            systems["lora"] = HFGenerator(base_model, adapter=adapter)
        gen = systems[sys_name]
        for rag in (False, True):
            name = f"{sys_name}{'+rag' if rag else ''}"
            rows = []
            for ex in exs:
                msgs = ex["messages"] if rag else closed_book_messages(ex)
                ans = complete(gen, msgs, max_new_tokens=300, temperature=0.0).strip()
                metrics = auto_metrics(ex, ans, rag)
                if j is not None:
                    metrics |= judge(j, ex, ans, rag)
                rows.append({"id": ex["id"], "lang": ex["lang"], "answerable": ex["answerable"],
                             "answer": ans, "metrics": metrics})
            results[name] = summarise(rows)
            (OUT / f"answers_{name}.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
            log.info("%-10s %s", name, results[name]["all"])
    (OUT / "generation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


def judge_only(max_calls: int, rpm: int, max_consecutive_failures: int = 5) -> dict[str, Any]:
    """Add LLM-judge scores to saved answers (answers_*.jsonl) within a call budget.

    Resumable: rows that already have a "faithfulness" score are skipped.
    Systems are interleaved example by example, so a partial budget still
    judges the same examples for every system (paired comparison).
    Stops early after ``max_consecutive_failures`` (typically: quota exhausted).
    """
    import time

    exs = {e["id"]: e for e in (json.loads(l) for l in
                                (DATA_DIR / "sft" / "test.jsonl").read_text("utf-8").splitlines())}
    files = sorted(OUT.glob("answers_*.jsonl"))
    systems = {f.stem.removeprefix("answers_"): [json.loads(l) for l in f.read_text("utf-8").splitlines() if l]
               for f in files}
    j = GeminiGenerator()
    calls = fails = 0
    interval = 60.0 / rpm
    n_rows = max((len(r) for r in systems.values()), default=0)
    for i in range(n_rows):
        for name, rows in systems.items():
            if i >= len(rows) or "faithfulness" in rows[i]["metrics"]:
                continue
            if calls >= max_calls or fails >= max_consecutive_failures:
                break
            t0 = time.monotonic()
            scores = judge(j, exs[rows[i]["id"]], rows[i]["answer"], rag=name.endswith("+rag"))
            calls += 1
            fails = 0 if scores else fails + 1
            rows[i]["metrics"] |= scores
            time.sleep(max(0.0, interval - (time.monotonic() - t0)))
    for name, rows in systems.items():
        (OUT / f"answers_{name}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    results = {name: summarise(rows) for name, rows in systems.items()}
    (OUT / "generation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    judged = {n: sum("faithfulness" in r["metrics"] for r in rows) for n, rows in systems.items()}
    log.info("judge calls this run: %d (stopped early: %s); judged rows per system: %s",
             calls, fails >= max_consecutive_failures, judged)
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--judge-only", action="store_true", help="score saved answers with the LLM judge")
    ap.add_argument("--max-calls", type=int, default=450, help="judge-only: API call budget")
    ap.add_argument("--rpm", type=int, default=12, help="judge-only: requests per minute")
    ap.add_argument("--rescore", action="store_true", help="recompute refusal metrics from saved answers")
    a = ap.parse_args()
    if a.rescore:
        print(json.dumps({k: v["all"] for k, v in rescore().items()}, indent=2))
    elif a.judge_only:
        judge_only(a.max_calls, a.rpm)
    else:
        main(a.base, a.adapter, a.limit, not a.no_judge)
