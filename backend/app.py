"""Dalil HTTP API (FastAPI).

Endpoints
---------
GET  /api/health   model / index / config summary
GET  /api/wilayas  69 wilayas with FR/AR names and capital coordinates (map, UI)
POST /api/chat     body {"message": str, "history": [{"role", "content"}], "options": {...}}
                   -> text/event-stream; each event is ``data: <json>\\n\\n`` (see dalil.chat)
/                  the built React app (frontend/dist), when present — so one
                   tunnel URL serves the whole demo from Colab.

Configuration (environment variables)
-------------------------------------
DALIL_LLM        hf | gemini | mock           (default mock)
DALIL_REWRITER   none | same | gemini         LLM used for query rewriting (default none = rules)
DALIL_DEVICE     cuda | cpu                   (default: auto)
DALIL_RERANK     1 | 0                        cross-encoder on/off (default 1)
DALIL_ABSTAIN    float                        abstention threshold (default 0.10)
DALIL_CORS       comma-separated origins      (default *)

Run:  uvicorn backend.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Iterator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from dalil.chat import ChatConfig, DalilChat
from dalil.llm.backends import Generator, make_generator
from dalil.processing.geo import wilaya_index
from dalil.rag.retriever import HybridRetriever, RetrievalConfig

log = logging.getLogger("dalil.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatOptions(BaseModel):
    rerank: bool | None = None  # override server default (debug panel toggle)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[Turn] = Field(default_factory=list, max_length=40)
    options: ChatOptions = Field(default_factory=ChatOptions)


class State:
    chat: DalilChat
    lock = threading.Lock()  # one generation at a time on a single GPU


STATE = State()


def _make_rewriter(main: Generator) -> Generator | None:
    kind = os.environ.get("DALIL_REWRITER", "none").lower()
    if kind == "none":
        return None
    if kind == "same":
        return main
    return make_generator(kind)


@asynccontextmanager
async def lifespan(_: FastAPI):
    device = os.environ.get("DALIL_DEVICE") or None
    rcfg = RetrievalConfig(use_rerank=os.environ.get("DALIL_RERANK", "1") == "1")
    retriever = HybridRetriever(rcfg, device=device)
    gen = make_generator()
    STATE.chat = DalilChat(retriever, gen, _make_rewriter(gen),
                           ChatConfig(abstain_threshold=float(os.environ.get("DALIL_ABSTAIN", "0.10"))))
    # Warm-up: load embedder/reranker now rather than on the first user request.
    retriever.retrieve("Timgad", top_k=1)
    log.info("ready: llm=%s chunks=%d rerank=%s", gen.name, len(retriever.chunks), rcfg.use_rerank)
    yield


app = FastAPI(title="Dalil API", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("DALIL_CORS", "*").split(","),
                   allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/api/health")
def health() -> dict:
    r = STATE.chat.retriever
    return {"status": "ok", "llm": STATE.chat.gen.name,
            "rewriter": getattr(STATE.chat.rewriter, "name", "rules"),
            "n_chunks": len(r.chunks), "retrieval": r.cfg.__dict__,
            "abstain_threshold": STATE.chat.cfg.abstain_threshold}


@app.get("/api/wilayas")
def wilayas() -> list[dict]:
    wi = wilaya_index()
    out = []
    for code, w in sorted(wi.wilayas.items()):
        lat, lon = wi.capital(code)
        out.append({"code": code, "name_fr": w.name_fr, "name_ar": w.name_ar, "lat": lat, "lon": lon})
    return out


def _sse(events: Iterator[dict]) -> Iterator[str]:
    try:
        for ev in events:
            yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
    except Exception as exc:  # noqa: BLE001 — report to the client instead of a broken stream
        log.exception("chat failed")
        yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"


@app.post("/api/chat")
def chat(req: ChatRequest) -> StreamingResponse:
    chat_engine = STATE.chat
    if req.options.rerank is not None and req.options.rerank != chat_engine.retriever.cfg.use_rerank:
        # Per-request override without mutating the shared engine.
        retr = chat_engine.retriever
        clone = object.__new__(HybridRetriever)
        clone.__dict__ = {**retr.__dict__, "cfg": replace(retr.cfg, use_rerank=req.options.rerank)}
        chat_engine = DalilChat(clone, chat_engine.gen, chat_engine.rewriter, chat_engine.cfg)

    def locked() -> Iterator[dict]:
        with STATE.lock:
            yield from chat_engine.respond(req.message, [t.model_dump() for t in req.history])

    return StreamingResponse(_sse(locked()), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        if path.startswith("api/"):
            raise HTTPException(404)
        f = FRONTEND_DIST / path
        return FileResponse(f if path and f.is_file() else FRONTEND_DIST / "index.html")
