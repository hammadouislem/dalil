"""Fetch Wikivoyage and Wikipedia articles about Algerian tourism.

Three page sources, all via the MediaWiki Action API (no HTML scraping):

1. **Wikivoyage** (fr, en): recursive crawl of the "Algeria" category tree.
   Travel-guide prose (See / Do / Eat / Get in) is the most useful text we have.
2. **Wikipedia via Wikidata**: every data-dz POI / UNESCO entry / wilaya that
   carries a Wikidata QID is resolved to its fr/en/ar Wikipedia articles through
   Wikidata sitelinks — an exact, language-independent join (no fuzzy matching).
3. **Wikipedia seed titles** (fr): overview articles listed in ``config.SCOPE``.

Each page is stored as one JSON line in data/raw/wiki/pages.jsonl:
  {id, wiki, lang, title, url, text, lat, lon, image, qid, origin}
``text`` keeps MediaWiki section markers (``== See ==``) for section-aware chunking.

Usage:  python -m dalil.ingest.wikimedia [--limit N]
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import requests

from dalil.config import RAW_DIR, SCOPE, WIKIVOYAGE_SOURCES, WikiSource
from dalil.ingest.http import RateLimiter, get_json, make_session

log = logging.getLogger(__name__)
OUT_PATH: Path = RAW_DIR / "wiki" / "pages.jsonl"
DATADZ_DIR: Path = RAW_DIR / "datadz"
_LIMITER = RateLimiter(per_minute=150)  # Wikimedia: serial requests are fine
MIN_CHARS = 200  # drop stubs that carry no information


def _api(host: str) -> str:
    return f"https://{host}/w/api.php"


# --------------------------------------------------------------------------- crawl
def crawl_category(session: requests.Session, src: WikiSource) -> list[str]:
    """Breadth-first walk of a category tree; returns article titles (ns 0)."""
    seen_cats: set[str] = {src.root_category}
    frontier: list[tuple[str, int]] = [(src.root_category, 0)]
    titles: list[str] = []
    while frontier:
        cat, depth = frontier.pop(0)
        cont: dict[str, str] = {}
        while True:
            data = get_json(session, _api(src.host), _LIMITER, action="query",
                            list="categorymembers", cmtitle=cat, cmlimit="500",
                            cmtype="page|subcat", format="json", **cont)
            for m in data["query"]["categorymembers"]:
                if m["ns"] == 14 and depth < src.max_depth and m["title"] not in seen_cats:
                    seen_cats.add(m["title"])
                    frontier.append((m["title"], depth + 1))
                elif m["ns"] == 0:
                    titles.append(m["title"])
            if "continue" not in data:
                break
            cont = {"cmcontinue": data["continue"]["cmcontinue"]}
    unique = list(dict.fromkeys(titles))
    log.info("%s: %d categories, %d pages", src.host, len(seen_cats), len(unique))
    return unique


# ------------------------------------------------------------------ wikidata join
def collect_qids() -> dict[str, str]:
    """QID -> origin tag, from every data-dz file that carries Wikidata refs."""
    qids: dict[str, str] = {}
    for path in sorted(DATADZ_DIR.glob("*/*.json")):
        if path.name.startswith("_"):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data["wilayas"] if isinstance(data, dict) and "wilayas" in data else data
        if not isinstance(rows, list):
            continue
        if path.parent.name == "ferroviaire":
            continue  # train stations have Wikipedia stubs, not tourist content
        for r in rows:
            qid = (r.get("refs") or {}).get("wikidata") or r.get("wikidata")
            if isinstance(qid, str) and qid.startswith("Q"):
                qids.setdefault(qid, f"datadz:{path.parent.name}/{path.stem}")
    log.info("collected %d Wikidata QIDs from data-dz", len(qids))
    return qids


def resolve_sitelinks(session: requests.Session, qids: Iterable[str],
                      langs: tuple[str, ...]) -> list[tuple[str, str, str]]:
    """Return (lang, title, qid) for every existing Wikipedia article."""
    out: list[tuple[str, str, str]] = []
    ids = list(qids)
    sites = "|".join(f"{lang}wiki" for lang in langs)
    for i in range(0, len(ids), 50):
        data = get_json(session, "https://www.wikidata.org/w/api.php", _LIMITER,
                        action="wbgetentities", ids="|".join(ids[i:i + 50]),
                        props="sitelinks", sitefilter=sites, format="json")
        for qid, ent in data.get("entities", {}).items():
            for site, link in (ent.get("sitelinks") or {}).items():
                out.append((site.removesuffix("wiki"), link["title"], qid))
    log.info("resolved %d Wikipedia articles from %d QIDs", len(out), len(ids))
    return out


# ------------------------------------------------------------------ page fetch
def fetch_page(session: requests.Session, host: str, title: str) -> dict[str, Any] | None:
    """Plain-text extract + coordinates + lead image + canonical URL of one page."""
    data = get_json(session, _api(host), _LIMITER, action="query", titles=title,
                    prop="extracts|coordinates|pageimages|info|pageprops",
                    explaintext="1", exsectionformat="wiki", inprop="url",
                    piprop="original|thumbnail", pithumbsize="640", ppprop="wikibase_item",
                    redirects="1", format="json", formatversion="2")
    pages = data.get("query", {}).get("pages", [])
    if not pages or pages[0].get("missing"):
        return None
    p = pages[0]
    coords = (p.get("coordinates") or [{}])[0]
    return {
        "title": p["title"],
        "url": p.get("fullurl"),
        "text": p.get("extract") or "",
        "lat": coords.get("lat"),
        "lon": coords.get("lon"),
        "image": (p.get("thumbnail") or {}).get("source"),
        "qid": (p.get("pageprops") or {}).get("wikibase_item"),
    }


def iter_targets(session: requests.Session) -> Iterator[tuple[str, str, str, str | None, str]]:
    """Yield (wiki, lang, host, title, qid, origin) work items, deduplicated later."""
    for src in WIKIVOYAGE_SOURCES:
        for t in crawl_category(session, src):
            yield "wikivoyage", src.lang, src.host, t, None, "wikivoyage-category"
    qids = collect_qids()
    for lang, title, qid in resolve_sitelinks(session, qids, SCOPE.wikipedia_langs):
        yield "wikipedia", lang, f"{lang}.wikipedia.org", title, qid, qids[qid]
    for t in SCOPE.seed_titles_fr:
        yield "wikipedia", "fr", "fr.wikipedia.org", t, None, "seed"


def main(limit: int | None = None) -> None:
    session = make_session()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if OUT_PATH.exists():  # resumable: skip pages fetched by a previous run
        for line in OUT_PATH.read_text(encoding="utf-8").splitlines():
            done.add(json.loads(line)["id"])
    n_new = n_skip = n_short = 0
    with OUT_PATH.open("a", encoding="utf-8") as fh:
        for i, (wiki, lang, host, title, qid, origin) in enumerate(iter_targets(session)):
            if limit is not None and i >= limit:
                break
            pid = f"{wiki}:{lang}:{title}"
            if pid in done:
                n_skip += 1
                continue
            done.add(pid)
            try:
                page = fetch_page(session, host, title)
            except requests.RequestException as exc:
                log.warning("fetch failed %s: %s", pid, exc)
                continue
            if page is None or len(page["text"]) < MIN_CHARS:
                n_short += 1
                continue
            rec = {"id": pid, "wiki": wiki, "lang": lang, "origin": origin,
                   **page, "qid": page["qid"] or qid}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_new += 1
            if n_new % 50 == 0:
                log.info("... %d pages saved", n_new)
    log.info("done: %d new, %d already cached, %d missing/stub", n_new, n_skip, n_short)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, default=None, help="max work items (debugging)")
    main(limit=ap.parse_args().limit)
