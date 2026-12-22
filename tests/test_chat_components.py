"""Tests for language ID, query rewriting, prompts and the itinerary planner."""

from __future__ import annotations

import json

import pytest

from dalil.llm.backends import MockGenerator, complete
from dalil.llm.lang import detect_lang
from dalil.llm.prompts import ABSTAIN, build_messages, format_context
from dalil.rag.rewrite import expand_darija, rewrite, rewrite_rules, rule_intent
from dalil.tools.itinerary import Stop, _dedupe, _same_name, nearest_neighbour_tour


# ----------------------------------------------------------------- language
@pytest.mark.parametrize("text,lang", [
    ("Quelles sont les plus belles plages de Béjaïa ?", "fr"),
    ("What are the best things to do in Oran?", "en"),
    ("ما هي أفضل الأماكن السياحية في قسنطينة؟", "ar"),
    ("wach afdal blasa f bejaia lel b7ar ?", "darija"),
    ("kifach nrouh l djanet ?", "darija"),
    ("chhal ysswa l'hotel f oran", "darija"),
])
def test_detect_lang(text: str, lang: str) -> None:
    assert detect_lang(text) == lang


def test_every_language_has_an_abstention_message() -> None:
    assert set(ABSTAIN) == {"fr", "en", "ar", "darija"}


# ------------------------------------------------------------------ rewrite
def test_expand_darija_adds_french_glosses() -> None:
    out = expand_darija("win nbat f tlemcen")
    assert "où" in out and "hôtel" in out and out.startswith("win nbat f tlemcen")


def test_expand_darija_no_change_for_french() -> None:
    assert expand_darija("Musée de Cirta") == "Musée de Cirta"


@pytest.mark.parametrize("text,intent,days", [
    ("Plan me 4 days in Constantine", "itinerary", 4),
    ("Fais-moi un itinéraire de 5 jours dans le Sahara", "itinerary", 5),
    ("bghit programme 3 ayam f oran", "itinerary", 3),
    ("Quelle est la météo à Tlemcen ?", "weather", None),
    ("kifach ta9s f djanet", "weather", None),
    ("Qui a construit la Kalâa des Béni Hammad ?", "qa", None),
])
def test_rule_intent(text: str, intent: str, days: int | None) -> None:
    assert rule_intent(text) == (intent, days)


def test_itinerary_days_are_capped() -> None:
    assert rule_intent("itinéraire de 30 jours")[1] == 10


def test_followup_inherits_previous_subject() -> None:
    hist = [{"role": "user", "content": "Parle-moi de Timgad"},
            {"role": "assistant", "content": "Timgad est une cité romaine..."}]
    plan = rewrite_rules("et les hôtels ?", hist)
    assert "Timgad" in plan.query


class _BadLLM:
    name = "bad"

    def stream(self, *a, **k):
        yield "not json at all"


def test_llm_rewrite_falls_back_to_rules_on_bad_json() -> None:
    plan = rewrite("wach kayen f bejaia", (), _BadLLM())
    assert plan.method == "rules"


def test_llm_rewrite_parses_json() -> None:
    class _Good:
        name = "good"

        def stream(self, *a, **k):
            yield 'Sure: {"query": "plages de Béjaïa", "intent": "qa", "days": null}'

    plan = rewrite("wach kayen b7ar f bejaia", (), _Good())
    assert plan.method == "llm" and plan.query.startswith("plages de Béjaïa")


# ------------------------------------------------------------------ prompts
def test_build_messages_numbers_context_and_sets_language() -> None:
    chunks = [{"text": "Timgad › Histoire\nFondée en 100.", "source": "wikipedia"},
              {"text": "Batna\nVille.", "source": "datadz"}]
    msgs = build_messages("Quand Timgad a-t-elle été fondée ?", chunks, "fr")
    assert msgs[0]["role"] == "system" and "French" in msgs[0]["content"]
    assert "[1] (wikipedia) Timgad" in msgs[-1]["content"]
    assert "[2] (datadz) Batna" in msgs[-1]["content"]
    assert msgs[-1]["content"].endswith("QUESTION: Quand Timgad a-t-elle été fondée ?")


def test_build_messages_truncates_history() -> None:
    hist = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(20)]
    msgs = build_messages("q", [], "en", hist, max_history_turns=2)
    assert [m["content"] for m in msgs[1:-1]] == ["m16", "m17", "m18", "m19"]


def test_format_context_empty() -> None:
    assert format_context([]) == ""


def test_mock_generator_cites_first_passage() -> None:
    msgs = build_messages("q", [{"text": "T\nbody text", "source": "x"}], "fr")
    out = complete(MockGenerator(), msgs)
    assert "[1]" in out


def test_mock_generator_rewrite_returns_json() -> None:
    out = complete(MockGenerator(), [{"role": "user", "content": "Rewrite ...\nUser's last message: hi\nJSON:"}])
    assert json.loads(out)["intent"] == "qa"


# ---------------------------------------------------------------- itinerary
def _stop(name: str, lat: float, lon: float, score: float) -> Stop:
    return Stop(name, lat, lon, "W", name, {"text": ""}, score)


def test_same_name_variants() -> None:
    assert _same_name("Parc culturel du Tassili", "Parc Culturel du Tassili N'Ajjer")
    assert not _same_name("Timgad", "Djemila")


def test_dedupe_merges_nearby_into_best_scored() -> None:
    stops = [_stop("Timgad", 35.485, 6.469, 5), _stop("Forum de Timgad", 35.4851, 6.4691, 4),
             _stop("Medracen", 35.707, 6.435, 3)]
    kept = _dedupe(stops)
    assert [s.name for s in kept] == ["Timgad", "Medracen"]
    assert kept[0].includes == ["Forum de Timgad"]


def test_nearest_neighbour_tour_order_and_distances() -> None:
    a, b, c = _stop("A", 0, 1, 1), _stop("B", 0, 3, 1), _stop("C", 0, 2, 1)
    tour = nearest_neighbour_tour((0.0, 0.0), [a, b, c])
    assert [s.name for s in tour] == ["A", "C", "B"]
    assert tour[0].km_from_prev == pytest.approx(111.2, abs=0.5)  # 1 degree of longitude at the equator


def test_two_opt_removes_crossing() -> None:
    from dalil.tools.itinerary import _path_km, two_opt
    # Path start -> (0,2) -> (1,1) -> (0,1) -> (1,2) crosses itself; 2-opt must shorten it.
    s = [_stop("a", 0, 2, 1), _stop("b", 1, 1, 1), _stop("c", 0, 1, 1), _stop("d", 1, 2, 1)]
    better = two_opt((0.0, 0.0), s)
    assert _path_km((0.0, 0.0), better) < _path_km((0.0, 0.0), s)
    assert sorted(x.name for x in better) == ["a", "b", "c", "d"]


def test_gemini_pick_model_prefers_newest_stable_flash(monkeypatch) -> None:
    from dalil.llm.backends import GeminiGenerator
    names = ["gemini-2.0-flash", "gemini-3.0-flash", "gemini-3.0-flash-lite", "gemini-3.5-flash-preview-05",
             "gemini-3.0-flash-001", "gemini-3.0-pro", "gemini-3.0-flash-image", "text-embedding-004"]
    monkeypatch.setattr(GeminiGenerator, "list_models", lambda self: names)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    g = GeminiGenerator(api_key="x")
    assert g.model == "gemini-3.0-flash"
