"""API tests with the mock LLM and BM25-only retrieval (no model downloads).

Skipped if the index has not been built yet.
"""

from __future__ import annotations

import json
import os

import pytest

from dalil.rag.retriever import INDEX_DIR

pytestmark = pytest.mark.skipif(not (INDEX_DIR / "bm25.pkl").exists(), reason="index not built")


@pytest.fixture(scope="module")
def client():
    os.environ.update(DALIL_LLM="mock", DALIL_RERANK="0", DALIL_REWRITER="none")
    from fastapi.testclient import TestClient

    from backend import app as appmod
    from dalil.rag.retriever import HybridRetriever

    # BM25-only for speed: monkeypatch dense search away.
    HybridRetriever.search_dense = lambda self, q, k: []  # type: ignore[method-assign]
    with TestClient(appmod.app) as c:
        yield c


def _events(resp) -> list[dict]:
    return [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]


def test_health(client) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["llm"] == "mock" and r.json()["n_chunks"] > 1000


def test_wilayas(client) -> None:
    ws = client.get("/api/wilayas").json()
    assert len(ws) == 69 and all(-9 < w["lon"] < 12 and 18 < w["lat"] < 38 for w in ws)


def test_chat_stream_event_order(client) -> None:
    r = client.post("/api/chat", json={"message": "Que voir à Timgad ?"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    evs = _events(r)
    types = [e["type"] for e in evs]
    assert types[0] == "meta" and "sources" in types and types[-1] == "done"
    sources = next(e for e in evs if e["type"] == "sources")["sources"]
    assert any("Timgad" in s["title"] for s in sources)
    assert evs[-1]["cited"] == [1]  # mock cites [1]


def test_chat_itinerary_event(client) -> None:
    evs = _events(client.post("/api/chat", json={"message": "Itinéraire de 2 jours à Béjaïa"}))
    itin = next(e for e in evs if e["type"] == "itinerary")["itinerary"]
    assert len(itin["days"]) == 2 and all(s["wilaya"] == "Béjaïa" for d in itin["days"] for s in d)


def test_chat_validation(client) -> None:
    assert client.post("/api/chat", json={"message": ""}).status_code == 422
