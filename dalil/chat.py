"""Dalil conversation engine: rewrite -> route -> retrieve -> (abstain | generate).

``DalilChat.respond`` yields typed events, consumed by the FastAPI SSE endpoint
and by the evaluation harness alike:

  {"type": "meta",      "lang", "intent", "query", "rewrite_method", "days"}
  {"type": "sources",   "sources": [...]}            numbered as cited: [1] = sources[0]
  {"type": "itinerary", "itinerary": {...}}          itinerary intent only
  {"type": "weather",   "forecast": [...], "place"}  weather intent only
  {"type": "token",     "text"}                      streamed answer deltas
  {"type": "done",      "answer", "abstained", "cited", "timings_ms", "model"}
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from dalil.llm.backends import Generator
from dalil.llm.lang import detect_lang
from dalil.llm.prompts import ABSTAIN, build_messages
from dalil.processing.geo import wilaya_index
from dalil.rag.retriever import Hit, HybridRetriever
from dalil.rag.rewrite import rewrite
from dalil.tools.itinerary import plan_itinerary
from dalil.tools.weather import forecast_chunk

log = logging.getLogger(__name__)
Event = dict[str, Any]
_CITE = re.compile(r"\[(\d{1,2})\]")


@dataclass
class ChatConfig:
    # Cross-encoder relevance below which we refuse instead of generating.
    # bge-reranker-v2-m3 outputs a sigmoid probability; tuned on the dev set (eval/).
    abstain_threshold: float = 0.10
    max_new_tokens: int = 512
    temperature: float = 0.3
    itinerary_context: int = 8


def source_view(chunk: dict[str, Any], score: float | None = None,
                ranks: dict[str, int] | None = None) -> dict[str, Any]:
    """What the UI needs to render a source card / map pin."""
    body = chunk["text"].split("\n", 1)[-1]
    return {k: chunk.get(k) for k in ("chunk_id", "doc_id", "source", "lang", "title", "section", "url",
                                      "licence", "wilaya", "wilaya_code", "lat", "lon", "image",
                                      "place_type")} | {
        "snippet": body[:280] + ("…" if len(body) > 280 else ""),
        "score": None if score is None else round(score, 4), "ranks": ranks or {}}


class DalilChat:
    def __init__(self, retriever: HybridRetriever, generator: Generator,
                 rewriter: Generator | None = None, cfg: ChatConfig = ChatConfig()) -> None:
        self.retriever = retriever
        self.gen = generator
        self.rewriter = rewriter
        self.cfg = cfg
        self.wi = wilaya_index()

    # ----------------------------------------------------------------- routes
    def _weather(self, query: str, hits: list[Hit]) -> tuple[dict[str, Any] | None, str]:
        wil = self.retriever._detect(query)  # noqa: SLF001 — shared detector
        if wil:
            code = sorted(wil)[0]
            lat, lon = self.wi.capital(code)
            return forecast_chunk(self.wi.name(code), lat, lon, code), self.wi.name(code)
        for h in hits:  # fall back to the most relevant geolocated passage
            c = h.chunk
            if c.get("lat") is not None:
                return forecast_chunk(c["title"], c["lat"], c["lon"], c.get("wilaya_code")), c["title"]
        return None, ""

    def respond(self, question: str, history: Sequence[dict[str, str]] = ()) -> Iterator[Event]:
        t: dict[str, float] = {}
        t0 = time.perf_counter()
        lang = detect_lang(question)
        plan = rewrite(question, history, self.rewriter)
        t["rewrite"] = time.perf_counter() - t0
        yield {"type": "meta", "lang": lang, "intent": plan.intent, "query": plan.query,
               "rewrite_method": plan.method, "days": plan.days}

        t1 = time.perf_counter()
        top_k = 12 if plan.intent == "itinerary" else self.retriever.cfg.top_k
        hits = self.retriever.retrieve(plan.query, top_k=top_k)
        t["retrieve"] = time.perf_counter() - t1
        context: list[dict[str, Any]] = [h.chunk for h in hits]
        sources = [source_view(h.chunk, h.score, h.ranks) for h in hits]
        itin_text: str | None = None

        if plan.intent == "weather":
            wchunk, place = self._weather(plan.query, hits)
            if wchunk:
                context = [wchunk, *context[:3]]
                sources = [source_view(wchunk), *sources[:3]]
                yield {"type": "weather", "place": place, "forecast": wchunk["forecast"]}
        elif plan.intent == "itinerary":
            region = self.retriever._detect(plan.query)  # noqa: SLF001
            itin = plan_itinerary(self.retriever.chunks, plan.days or 3, region, context,
                                  self.wi.capital, lambda c: self.wi.name(c) or c)
            if itin:
                stops = [s for day in itin.days for s in day]
                context = [s.chunk for s in stops][:self.cfg.itinerary_context]
                sources = [source_view(s.chunk, s.score) for s in stops][:self.cfg.itinerary_context]
                itin_text = itin.to_prompt()
                yield {"type": "itinerary", "itinerary": itin.to_json()}

        # Abstention: only for plain QA, where a low reranker score means "not in the KB".
        top = max((h.score for h in hits), default=0.0)
        abstain = (plan.intent == "qa" and self.retriever.cfg.use_rerank
                   and top < self.cfg.abstain_threshold)
        yield {"type": "sources", "sources": [] if abstain else sources}

        t2 = time.perf_counter()
        if abstain:
            answer = ABSTAIN.get(lang, ABSTAIN["fr"])
            yield {"type": "token", "text": answer}
        else:
            msgs = build_messages(question, context, lang, history, plan=itin_text)
            parts: list[str] = []
            for delta in self.gen.stream(msgs, self.cfg.max_new_tokens, self.cfg.temperature):
                parts.append(delta)
                yield {"type": "token", "text": delta}
            answer = "".join(parts).strip()
        t["generate"] = time.perf_counter() - t2
        cited = sorted({int(n) for n in _CITE.findall(answer) if 1 <= int(n) <= len(sources)})
        yield {"type": "done", "answer": answer, "abstained": abstain, "cited": cited,
               "top_score": round(top, 4), "model": self.gen.name,
               "timings_ms": {k: round(v * 1000) for k, v in t.items()}}
