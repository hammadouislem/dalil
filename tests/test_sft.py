"""Tests for the SFT data assembly (no API calls)."""

from __future__ import annotations

import random

from dalil.sft.generate import _parse_json_list, assemble, sample_gold, split_by_document


def _chunks(n_docs: int = 40, per_doc: int = 3) -> list[dict]:
    return [{"chunk_id": f"d{d}#{k}", "doc_id": f"d{d}", "source": ["wikipedia", "datadz"][d % 2],
             "n_words": 60, "text": f"Title {d}\nbody {d} {k}"} for d in range(n_docs) for k in range(per_doc)]


def test_split_by_document_is_disjoint_and_deterministic() -> None:
    cs = _chunks()
    a, b = split_by_document(cs, seed=1), split_by_document(cs, seed=1)
    assert a == b
    assert set(a.values()) == {"train", "val", "test"}
    # every chunk of a document gets its document's split -> no cross-split leakage
    by_split = {s: {d for d, x in a.items() if x == s} for s in ("train", "val", "test")}
    assert not (by_split["train"] & by_split["test"])


def test_sample_gold_covers_sources() -> None:
    picked = sample_gold(_chunks(), 20, seed=3)
    assert len(picked) == 20 and {c["source"] for c in picked} == {"wikipedia", "datadz"}


def test_assemble_answerable_remaps_citation_to_gold_position() -> None:
    gold = {"chunk_id": "g#0", "text": "Gold\nfacts", "source": "wikipedia"}
    distract = [{"chunk_id": f"x{i}#0", "text": f"X{i}\n...", "source": "datadz"} for i in range(4)]
    item = {"question": "q?", "answer": "Fact [1].", "refusal": "No.", "lang": "fr"}
    ex = assemble(item, gold, distract, answerable=True, rng=random.Random(0))
    pos = ex["context_ids"].index("g#0") + 1
    assert ex["target"] == f"Fact [{pos}]." and len(ex["context_ids"]) == 5
    assert ex["messages"][-1]["content"].endswith("QUESTION: q?")


def test_assemble_unanswerable_excludes_gold() -> None:
    gold = {"chunk_id": "g#0", "text": "Gold\nfacts", "source": "wikipedia"}
    distract = [{"chunk_id": f"x{i}#0", "text": f"X{i}\n...", "source": "datadz"} for i in range(4)]
    item = {"question": "q?", "answer": "Fact [1].", "refusal": "Pas d'info.", "lang": "fr"}
    ex = assemble(item, gold, distract, answerable=False, rng=random.Random(0))
    assert "g#0" not in ex["context_ids"] and ex["target"] == "Pas d'info."


def test_parse_json_list_tolerates_prose() -> None:
    assert _parse_json_list('Here you go:\n[{"id": "a"}]\nDone.') == [{"id": "a"}]


def test_parallel_generation_with_fake_teacher(tmp_path, monkeypatch) -> None:
    """End-to-end main(): fake teacher, BM25 distractors stubbed, cache resumes."""
    import json

    import dalil.sft.generate as g

    chunks = [{"chunk_id": f"d{d}#0", "doc_id": f"d{d}", "source": "wikipedia", "n_words": 60,
               "text": f"T{d}\nbody {d}"} for d in range(60)]

    class FakeTeacher:
        name = "fake"

        def __init__(self, model=None):
            pass

        def stream(self, messages, max_new_tokens=0, temperature=0):
            ids = [ln.split("id: ")[1].split(" |")[0] for ln in messages[-1]["content"].splitlines()
                   if ln.startswith("### id:")]
            yield json.dumps([{"id": i, "question": f"q {i}?", "answer": "a [1].", "refusal": "no"} for i in ids])

    monkeypatch.setattr(g, "load_chunks", lambda path: chunks)
    monkeypatch.setattr(g, "GeminiGenerator", FakeTeacher)
    monkeypatch.setattr(g, "Distractors", lambda cs: (lambda gold, split_of, k: [c for c in cs if c["doc_id"] != gold["doc_id"]][:k]))
    monkeypatch.setattr(g, "OUT_DIR", tmp_path)
    cache = tmp_path / "cache" / "raw.jsonl"
    g.main(n=20, per_call=5, model=None, rpm=6000, workers=3, cache=cache)
    assert len(cache.read_text("utf-8").splitlines()) == 20
    total = sum(len((tmp_path / f"{s}.jsonl").read_text("utf-8").splitlines()) for s in ("train", "val", "test"))
    assert total == 20
    g.main(n=20, per_call=5, model=None, rpm=6000, workers=3, cache=cache)  # resume: nothing new
    assert len(cache.read_text("utf-8").splitlines()) == 20


def test_parse_json_list_salvages_valid_objects() -> None:
    raw = '[{"id": "a", "question": "q1"}, {"id": "b", "question": "q2" "oops"}, {"id": "c", "question": "q3"}]'
    assert [o["id"] for o in _parse_json_list(raw)] == ["a", "c"]


def test_teach_matches_items_by_id_even_if_reordered() -> None:
    import json

    from dalil.sft.generate import _teach

    class T:
        name = "t"

        def stream(self, messages, max_new_tokens=0, temperature=0):
            yield json.dumps([{"id": "x#1", "question": "Q1?", "answer": "A1 [1].", "refusal": "R1"},
                              {"id": "x#0", "question": "Q0?", "answer": "A0 [1].", "refusal": "R0"}])

    batch = [{"chunk_id": "x#0", "text": "t0"}, {"chunk_id": "x#1", "text": "t1"}]
    out = _teach(T(), batch, ["fr", "ar"])
    assert [(o["gold_chunk_id"], o["question"], o["lang"]) for o in out] == [("x#0", "Q0?", "fr"), ("x#1", "Q1?", "ar")]
