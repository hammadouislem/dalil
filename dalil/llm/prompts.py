"""Prompt templates. Kept in one place: the SFT data generator (phase 3) uses
exactly the same templates, so train-time and inference-time formats match.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from dalil.llm.lang import LANG_NAMES

SYSTEM_PROMPT = """You are Dalil (دليل), a friendly and precise travel guide for Algeria.

Rules:
1. Answer ONLY with facts found in the CONTEXT passages. Never use outside knowledge for facts.
2. Cite every factual sentence with the passage number in square brackets, e.g. [1] or [2][3].
3. If the CONTEXT does not contain the answer, say so plainly in one sentence and suggest what the user could ask instead. Do not guess.
4. Never invent prices, opening hours, phone numbers, schedules or distances that are not in the CONTEXT.
5. Reply in {language}. Keep proper nouns as they appear in the sources.
6. Be concise: 2-6 sentences, or a short bullet list for lists of places."""

ITINERARY_SYSTEM_PROMPT = SYSTEM_PROMPT + """
7. You are given a DRAFT PLAN computed from the knowledge base (days, stops, approximate driving distances). Present it day by day, adding one short grounded sentence per stop from the CONTEXT. Do not add stops that are not in the plan."""


def format_context(chunks: Sequence[dict[str, Any]]) -> str:
    """Numbered passages; the number is what the model cites."""
    blocks = []
    for i, c in enumerate(chunks, start=1):
        src = c.get("source", "")
        blocks.append(f"[{i}] ({src}) {c['text'].strip()}")
    return "\n\n".join(blocks)


def build_messages(question: str, chunks: Sequence[dict[str, Any]], lang: str,
                   history: Sequence[dict[str, str]] = (), plan: str | None = None,
                   max_history_turns: int = 3) -> list[dict[str, str]]:
    """Chat-format messages for a grounded answer.

    History is included (last turns only) so the model can keep conversational
    coherence, but facts must still come from the freshly retrieved CONTEXT.
    """
    system = (ITINERARY_SYSTEM_PROMPT if plan else SYSTEM_PROMPT).format(
        language=LANG_NAMES.get(lang, "the user's language"))
    msgs: list[dict[str, str]] = [{"role": "system", "content": system}]
    for turn in list(history)[-2 * max_history_turns:]:
        if turn.get("role") in ("user", "assistant") and turn.get("content"):
            msgs.append({"role": turn["role"], "content": turn["content"]})
    user = f"CONTEXT:\n{format_context(chunks)}\n\n"
    if plan:
        user += f"DRAFT PLAN:\n{plan}\n\n"
    user += f"QUESTION: {question}"
    msgs.append({"role": "user", "content": user})
    return msgs


# Deterministic refusal used when retrieval confidence is below threshold:
# the LLM is not called at all, so it cannot hallucinate (see chat.py).
ABSTAIN: dict[str, str] = {
    "fr": "Je n'ai pas trouvé d'information fiable sur ce point dans mes sources. "
          "Essayez de préciser le lieu (ville, wilaya ou site) ou de reformuler.",
    "en": "I couldn't find reliable information about this in my sources. "
          "Try naming a specific place (city, wilaya or site) or rephrasing.",
    "ar": "لم أجد معلومات موثوقة حول هذا الموضوع في مصادري. "
          "حاول تحديد المكان (مدينة، ولاية أو موقع) أو إعادة صياغة السؤال.",
    "darija": "Ma l9itch ma3loumat mtaw9a 3la hadi f les sources ta3i. "
              "Jarreb t9oulli win b dabt (mdina, wilaya wela site) wela 3awed s9saak b tri9a okhra.",
}

REWRITE_PROMPT = """Rewrite the user's last message into a standalone search query in French for a knowledge base about tourism in Algeria.
- Resolve pronouns and references using the conversation ("there", "it", "lhih" -> the place discussed).
- Translate Darija / Arabizi / Arabic / English into French; keep place names.
- Also classify the intent: "qa" (a question), "itinerary" (plan a trip over days), "weather" (current/forecast weather).
- For itineraries, extract the number of days if given.
Return ONLY a JSON object: {{"query": "...", "intent": "qa|itinerary|weather", "days": null or integer}}

Conversation:
{history}
User's last message: {question}
JSON:"""
