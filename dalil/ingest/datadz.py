"""Download structured Algerian tourism data from the data-dz open-data API.

data-dz (https://www.data-dz.com) exposes a key-less API at api.data-dz.com/v1.
``/datasets/{slug}/download?format=..&file=..`` redirects to a signed object
storage URL, so redirects must be followed.

Outputs, per file:  data/raw/datadz/{slug}/{file}.{fmt}
plus one          data/raw/datadz/{slug}/_meta.json  (title, licence, source)
so that licence attribution can be generated automatically for the UI/README.

Usage:  python -m dalil.ingest.datadz [--force]
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import requests

from dalil.config import DATADZ_API, DATADZ_FILES, HTTP_TIMEOUT_S, RAW_DIR, DataDzFile
from dalil.ingest.http import RateLimiter, get_json, make_session

log = logging.getLogger(__name__)
OUT_DIR: Path = RAW_DIR / "datadz"
# API limit is 30 calls/min for detailed data; stay well below.
_LIMITER = RateLimiter(per_minute=20)


def fetch_meta(session: requests.Session, slug: str) -> dict:
    """Return the subset of dataset metadata needed for attribution."""
    d = get_json(session, f"{DATADZ_API}/datasets/{slug}", _LIMITER)
    return {
        "slug": slug,
        "title": d.get("titre"),
        "licence": d.get("licence_code"),
        "source": (d.get("source") or {}).get("nom"),
        "source_url": d.get("url_source"),
        "page": f"https://www.data-dz.com/datasets/{slug}",
        "updated": d.get("mis_a_jour_le"),
        "files": [r["nom"] for r in d.get("ressources", [])],
    }


def download_file(session: requests.Session, spec: DataDzFile, force: bool = False) -> Path:
    """Download one file; skipped if it already exists and is non-empty."""
    out = OUT_DIR / spec.slug / f"{spec.file}.{spec.fmt}"
    if out.exists() and out.stat().st_size > 0 and not force:
        log.info("skip (cached) %s", out.relative_to(RAW_DIR))
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    _LIMITER.wait()
    resp = session.get(
        f"{DATADZ_API}/datasets/{spec.slug}/download",
        params={"format": spec.fmt, "file": spec.file},
        timeout=HTTP_TIMEOUT_S,
        allow_redirects=True,
    )
    resp.raise_for_status()
    if not resp.content:
        raise RuntimeError(f"empty download for {spec.slug}/{spec.file}")
    if spec.fmt == "json":
        json.loads(resp.content)  # validate before writing
    out.write_bytes(resp.content)
    log.info("saved %s (%.1f kB)", out.relative_to(RAW_DIR), len(resp.content) / 1024)
    return out


def main(force: bool = False) -> None:
    session = make_session()
    metas: dict[str, dict] = {}
    failures: list[str] = []
    for spec in DATADZ_FILES:
        try:
            if spec.slug not in metas:
                metas[spec.slug] = fetch_meta(session, spec.slug)
                meta_path = OUT_DIR / spec.slug / "_meta.json"
                meta_path.parent.mkdir(parents=True, exist_ok=True)
                meta_path.write_text(json.dumps(metas[spec.slug], ensure_ascii=False, indent=2),
                                     encoding="utf-8")
            download_file(session, spec, force=force)
        except (requests.RequestException, RuntimeError, ValueError) as exc:
            log.error("FAILED %s/%s: %s", spec.slug, spec.file, exc)
            failures.append(f"{spec.slug}/{spec.file}")
    if failures:
        raise SystemExit(f"{len(failures)} download(s) failed: {failures}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download cached files")
    main(force=parser.parse_args().force)
