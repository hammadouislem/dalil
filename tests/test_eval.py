"""Tests for evaluation metrics (pure functions)."""

from __future__ import annotations

from dalil.eval.generation import auto_metrics, summarise
from dalil.eval.retrieval import reciprocal_rank


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(["a", "b", "c"], "a") == 1.0
    assert reciprocal_rank(["a", "b", "c"], "c") == 1 / 3
    assert reciprocal_rank(["a", "b"], "z") == 0.0
    assert reciprocal_rank(["x"] * 10 + ["g"], "g", k=10) == 0.0  # beyond cutoff


def _ex(answerable: bool, lang: str = "fr") -> dict:
    return {"lang": lang, "answerable": answerable, "gold_chunk_id": "g#0",
            "context_ids": ["a#0", "g#0", "b#0"]}


def test_citation_ok_requires_gold_position() -> None:
    assert auto_metrics(_ex(True), "Timgad a été fondée en 100 [2].", rag=True)["citation_ok"] == 1.0
    assert auto_metrics(_ex(True), "Timgad a été fondée en 100 [1].", rag=True)["citation_ok"] == 0.0


def test_abstain_ok() -> None:
    m = auto_metrics(_ex(False), "Je n'ai pas d'information sur ce point dans mes sources.", rag=True)
    assert m["abstain_ok"] == 1.0
    m = auto_metrics(_ex(False), "Le musée ouvre à 9h [1].", rag=True)
    assert m["abstain_ok"] == 0.0


def test_refusal_detector_covers_model_phrasings() -> None:
    from dalil.eval.generation import is_refusal

    # Phrasings the fine-tuned model produced that the first detector missed.
    assert is_refusal("عذراً، لا تتوفر هذه المعلومات في المصادر المقدمة.")
    assert is_refusal("Samahli, ma3loma okhra fihom. 3afak b tariqa okhra.")
    assert is_refusal("Samahni, les sources ma fihomch had l9aw.")
    assert is_refusal("The source text does not provide this information.")
    # Not refusals: real answers, or a "sorry" that still cites.
    assert not is_refusal("Timgad a été fondée en 100 par Trajan [2].")
    assert not is_refusal("Kayen bezaf blasat zinin f Bejaia [1].")
    assert not is_refusal("تأسست مدينة تيمقاد سنة 100 م.")


def test_false_refusal_on_answerable() -> None:
    assert auto_metrics(_ex(True), "Je suis désolé, les sources ne contiennent pas cette information.",
                        rag=True)["false_refusal"] == 1.0
    assert auto_metrics(_ex(True), "Timgad a été fondée en 100 [2].", rag=True)["false_refusal"] == 0.0


def test_lang_ok_darija() -> None:
    assert auto_metrics(_ex(True, "darija"), "Kayen bezaf blasat zinin f bejaia [2].", rag=True)["lang_ok"] == 1.0
    assert auto_metrics(_ex(True, "darija"), "Il y a beaucoup de plages à Béjaïa [2].", rag=True)["lang_ok"] == 0.0


def test_summarise_groups() -> None:
    rows = [{"lang": "fr", "answerable": True, "metrics": {"lang_ok": 1.0}},
            {"lang": "ar", "answerable": False, "metrics": {"lang_ok": 0.0}}]
    s = summarise(rows)
    assert s["all"]["lang_ok"] == 0.5 and s["fr"]["n"] == 1 and s["unanswerable"]["lang_ok"] == 0.0


def test_judge_only_budget_interleaving_and_resume(tmp_path, monkeypatch) -> None:
    import json

    import dalil.eval.generation as gen

    (tmp_path / "sft").mkdir()
    exs = [{"id": f"t{i}", "lang": "fr", "answerable": True, "question": "q", "answer": "a [1].",
            "gold_chunk_id": "g#0", "context_ids": ["g#0"],
            "messages": [{"role": "user", "content": "CONTEXT:\n[1] x\n\nQUESTION: q"}]} for i in range(3)]
    (tmp_path / "sft" / "test.jsonl").write_text("\n".join(json.dumps(e) for e in exs), encoding="utf-8")
    out = tmp_path / "eval"
    out.mkdir()
    for name in ("base", "base+rag"):
        rows = [{"id": e["id"], "lang": "fr", "answerable": True, "answer": "x", "metrics": {}} for e in exs]
        (out / f"answers_{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    calls = []
    monkeypatch.setattr(gen, "DATA_DIR", tmp_path)
    monkeypatch.setattr(gen, "OUT", out)
    monkeypatch.setattr(gen, "GeminiGenerator", lambda: object())
    monkeypatch.setattr(gen, "judge", lambda j, ex, ans, rag: calls.append((ex["id"], rag)) or
                        {"faithfulness": 5.0, "correctness": 4.0})
    gen.judge_only(max_calls=3, rpm=60000)
    # Interleaved: example t0 for both systems before t1.
    assert sorted(calls[:2]) == [("t0", False), ("t0", True)] and calls[2][0] == "t1"
    gen.judge_only(max_calls=10, rpm=60000)  # resume: only the 3 unjudged rows
    assert len(calls) == 6
    res = json.loads((out / "generation_results.json").read_text("utf-8"))
    assert res["base+rag"]["all"]["faithfulness"] == 5.0
