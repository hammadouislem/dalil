"""Query understanding: conversational rewriting, Darija normalisation, intent.

Two layers, so the system degrades gracefully:

1. **Deterministic** (always on, zero latency): a Darija/Arabizi -> French
   glossary appends French equivalents of travel words ("b7ar" -> "mer plage"),
   plus regex intent rules (days, weather words). Fixes the retrieval failure
   observed in phase 2 ("wach afdal blasa f bejaia lel b7ar" missed the beach card).
2. **LLM rewrite** (optional): condenses the conversation into a standalone
   French query and classifies intent as JSON — the "condense question" step of
   conversational RAG. Any parse failure falls back to layer 1.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass

from dalil.llm.backends import Generator, complete
from dalil.llm.prompts import REWRITE_PROMPT
from dalil.rag.text import normalize

log = logging.getLogger(__name__)

# Darija (Arabizi and Arabic-script) travel vocabulary -> French search terms.
DARIJA_GLOSSARY: dict[str, str] = {
    "b7ar": "mer plage", "bhar": "mer plage", "lb7ar": "mer plage", "بحر": "mer plage",
    "plage": "plage", "blasa": "endroit lieu", "blassa": "endroit lieu", "blays": "endroits",
    "afdal": "meilleur", "a7sen": "meilleur", "ahsen": "meilleur", "zin": "beau", "mzyan": "beau",
    "chaba": "beau", "chbab": "beau", "mli7": "bien", "mlih": "bien",
    "win": "où", "wine": "où", "fin": "où", "kifach": "comment", "kifech": "comment",
    "chhal": "combien prix", "ch7al": "combien prix", "sou9": "marché souk", "souk": "marché souk",
    "nrouh": "aller visiter", "nroho": "aller visiter", "nzour": "visiter", "zyara": "visite",
    "makla": "cuisine plat nourriture", "nakel": "manger restaurant", "ftour": "repas",
    "trig": "route trajet", "triq": "route trajet", "train": "train gare", "tran": "train gare",
    "taxi": "taxi transport", "car": "bus autocar", "tiyara": "avion aéroport", "avion": "avion aéroport",
    "nbat": "dormir hôtel hébergement", "nr9od": "dormir hôtel hébergement", "hotel": "hôtel",
    "otel": "hôtel", "ouTEL": "hôtel", "hammam": "hammam source thermale",
    "sahra": "désert sahara", "s7ra": "désert sahara", "jbel": "montagne", "jbal": "montagnes",
    "ghaba": "forêt", "wad": "oued rivière", "3in": "source", "ain": "source",
    "jame3": "mosquée", "djamaa": "mosquée", "9asr": "ksar palais", "qasr": "ksar palais",
    "ksar": "ksar", "9asba": "casbah", "kasba": "casbah", "mat7af": "musée", "mathaf": "musée",
    "tarikh": "histoire", "9dim": "ancien historique", "qdim": "ancien historique",
    "s5ana": "chaud chaleur", "skhana": "chaud chaleur", "berd": "froid", "chta": "pluie",
    "jaw": "météo temps", "ta9s": "météo", "taqs": "météo", "طقس": "météo",
    "chkoun": "qui", "chkon": "qui", "bna": "construit", "3lach": "pourquoi histoire",
    "ayam": "jours", "yom": "jour", "nhar": "jour", "simana": "semaine", "jem3a": "semaine",
    "wa9t": "période moment", "waqt": "période moment", "sayf": "été", "chtaa": "hiver",
    "rbi3": "printemps", "kharif": "automne", "atay": "thé", "lbaroud": "fantasia",
}
_DAYS = re.compile(r"(\d{1,2})\s*(?:jours?|days?|ayam|iyam|يوم|أيام|ايام|nhar|nharat|j\b)", re.I)
_WORD_DAYS = {"un": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6, "sept": 7,
              "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "week": 7, "semaine": 7,
              "simana": 7, "jem3a": 7, "weekend": 2, "week-end": 2}
_ITIN = re.compile(r"itin[ée]raire|itinerary|circuit|programme|planifi|plan (?:me|my|a)|road ?trip|"
                   r"برنامج|رحلة|خطة|\bplan\b|organis", re.I)
_WEATHER = re.compile(r"m[ée]t[ée]o|weather|temps qu.il fait|forecast|pr[ée]vision|"
                      r"\bjaw\b|\bta9s\b|\btaqs\b|طقس|الجو|درجة الحرارة", re.I)


@dataclass
class QueryPlan:
    query: str  # what is sent to the retriever
    intent: str  # qa | itinerary | weather
    days: int | None
    original: str
    method: str  # "rules" | "llm"


def expand_darija(text: str) -> str:
    """Append French glosses for recognised Darija words (original text kept for BM25 names)."""
    extra = []
    for tok in re.findall(r"[\w']+", text.lower()):
        gloss = DARIJA_GLOSSARY.get(tok) or DARIJA_GLOSSARY.get(normalize(tok))
        if gloss and gloss not in extra:
            extra.append(gloss)
    return f"{text} ({' '.join(extra)})" if extra else text


def rule_intent(text: str) -> tuple[str, int | None]:
    days = None
    if m := _DAYS.search(text):
        days = int(m.group(1))
    else:
        low = text.lower()
        for w, n in _WORD_DAYS.items():
            if re.search(rf"\b{re.escape(w)}\b", low) and (_ITIN.search(text) or "jour" in low or "day" in low):
                days = n
                break
    if _ITIN.search(text) or (days is not None and days > 0):
        return "itinerary", min(days or 3, 10)
    if _WEATHER.search(text):
        return "weather", None
    return "qa", None


def rewrite_rules(question: str, history: Sequence[dict[str, str]] = ()) -> QueryPlan:
    intent, days = rule_intent(question)
    query = expand_darija(question)
    # Short follow-ups ("and the hotels there?") inherit the previous user turn's subject.
    prev = [t["content"] for t in history if t.get("role") == "user"]
    if prev and len(question.split()) <= 6:
        query = f"{query} — contexte : {expand_darija(prev[-1])}"
    return QueryPlan(query, intent, days, question, "rules")


def _history_text(history: Sequence[dict[str, str]], max_turns: int = 3) -> str:
    turns = list(history)[-2 * max_turns:]
    return "\n".join(f"{t['role']}: {t['content'][:300]}" for t in turns) or "(none)"


def rewrite(question: str, history: Sequence[dict[str, str]] = (),
            llm: Generator | None = None) -> QueryPlan:
    rules = rewrite_rules(question, history)
    if llm is None:
        return rules
    prompt = REWRITE_PROMPT.format(history=_history_text(history), question=question)
    try:
        raw = complete(llm, [{"role": "user", "content": prompt}], max_new_tokens=120, temperature=0.0)
        obj = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))  # type: ignore[union-attr]
        query = str(obj["query"]).strip()
        intent = obj.get("intent") if obj.get("intent") in ("qa", "itinerary", "weather") else rules.intent
        days = obj.get("days") if isinstance(obj.get("days"), int) else rules.days
        if intent == "itinerary":
            days = min(max(days or 3, 1), 10)
        if not query:
            raise ValueError("empty query")
        # Keep the original wording too: BM25 benefits from exact names typed by the user.
        return QueryPlan(f"{query} | {expand_darija(question)}", intent, days, question, "llm")
    except Exception as exc:  # noqa: BLE001 — any LLM/JSON failure falls back to rules
        log.warning("LLM rewrite failed (%s); using rules", exc)
        return rules
