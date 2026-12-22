"""Scrape descriptions of protected heritage sites and museums from the Algerian
Ministry of Culture heritage map (cartes.patrimoineculturelalgerien.org).

data-dz's "culture" dataset gives a link per site; the linked page holds a short
official description (mostly Arabic) that no other source has.

Politeness: robots.txt allows /node/* with ``Crawl-delay: 10`` -> we wait 10 s
between requests (~640 pages = ~1.8 h). Resumable: already-fetched ids are skipped.

Output: data/raw/heritage/pages.jsonl  {id, url, lang, title, text, ...poi fields}
Usage:  python -m dalil.ingest.heritage_portal [--limit N]
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import re
import time
from pathlib import Path

import requests

from dalil.config import HTTP_TIMEOUT_S, RAW_DIR
from dalil.ingest.http import make_session

log = logging.getLogger(__name__)
SRC_PATH: Path = RAW_DIR / "datadz" / "culture" / "culture.json"
OUT_PATH: Path = RAW_DIR / "heritage" / "pages.jsonl"
CRAWL_DELAY_S = 10.0
# Only types a tourist cares about (libraries, directorates... are excluded).
KEEP_TYPES = frozenset({"protected-cultural-property", "museum", "museum-moudjahid",
                        "cultural-palace", "theatre"})

_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def extract_description(page_html: str) -> tuple[str, str]:
    """Return (title, body text) from a Drupal node page.

    The node body sits in ``field-name-body`` (Drupal 7); fall back to the
    og:description meta tag. Navigation/"nearby sites" blocks are excluded.
    """
    # <h1> is the site banner; the node title is the part of <title> before " | ".
    title_m = re.search(r"<title>(.*?)</title>", page_html, re.S)
    title = html.unescape(title_m.group(1)).split("|")[0].strip() if title_m else ""
    body_m = re.search(r'class="[^"]*field-name-body[^"]*"[^>]*>(.*?)</div>\s*</div>\s*</div>',
                       page_html, re.S)
    if body_m:
        body = body_m.group(1)
    else:
        meta = re.search(r'<meta[^>]+(?:property|name)="og:description"[^>]+content="([^"]*)"',
                         page_html)
        body = meta.group(1) if meta else ""
    body = re.sub(r"<br\s*/?>|</p>", "\n", body)
    text = html.unescape(_TAG.sub(" ", body))
    text = "\n".join(_WS.sub(" ", ln).strip() for ln in text.splitlines())
    return title, re.sub(r"\n{2,}", "\n", text).strip()


def main(limit: int | None = None) -> None:
    rows = [r for r in json.loads(SRC_PATH.read_text(encoding="utf-8"))
            if r.get("type") in KEEP_TYPES and r.get("url")]
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(ln)["id"] for ln in OUT_PATH.read_text(encoding="utf-8").splitlines()} \
        if OUT_PATH.exists() else set()
    todo = [r for r in rows if r["id"] not in done][:limit]
    log.info("%d target pages, %d cached, %d to fetch (~%.0f min)",
             len(rows), len(done), len(todo), len(todo) * CRAWL_DELAY_S / 60)
    session = make_session()
    with OUT_PATH.open("a", encoding="utf-8") as fh:
        for i, r in enumerate(todo):
            if i:
                time.sleep(CRAWL_DELAY_S)
            try:
                resp = session.get(r["url"], timeout=HTTP_TIMEOUT_S)
                resp.raise_for_status()
            except requests.RequestException as exc:
                log.warning("failed %s: %s", r["url"], exc)
                continue
            title, text = extract_description(resp.text)
            rec = {"id": r["id"], "url": r["url"], "lang": r["url"].split("/")[3],
                   "title": title or r.get("name"), "text": text,
                   "name_fr": r.get("name_fr"), "name_ar": r.get("name_ar"),
                   "type": r["type"], "type_label_fr": r.get("type_label_fr"),
                   "wilaya_code": r.get("wilaya_code"), "commune": r.get("commune"),
                   "lat": r.get("lat"), "lon": r.get("lng")}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if (i + 1) % 25 == 0:
                log.info("... %d/%d", i + 1, len(todo))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, default=None)
    main(limit=ap.parse_args().limit)
