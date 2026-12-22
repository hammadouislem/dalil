"""Zip everything Colab needs into dist/dalil_project.zip (upload it to Drive: MyDrive/DALIL/).

Included: code, tests, raw data (to rebuild the corpus), processed chunks, SFT
data if present, and the built frontend. Excluded: the local CPU index (Colab
rebuilds it on GPU in ~1 min), node_modules, caches.

Usage:  python scripts/pack_for_colab.py   (run `npm run build` in frontend/ first)
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INCLUDE = ["dalil", "backend", "tests", "scripts", "data/raw", "data/processed/chunks.jsonl",
           "data/processed/corpus_stats.json", "data/sft", "frontend/dist", "requirements.txt", "README.md",
           "DESIGN.md"]
SKIP_PARTS = {"__pycache__", ".pytest_cache", "node_modules"}


def main() -> None:
    out = ROOT / "dist" / "dalil_project.zip"
    out.parent.mkdir(exist_ok=True)
    if not (ROOT / "frontend/dist/index.html").exists():
        raise SystemExit("frontend/dist missing: run `npm run build` in frontend/ first")
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for item in INCLUDE:
            p = ROOT / item
            files = [p] if p.is_file() else sorted(p.rglob("*")) if p.exists() else []
            for f in files:
                if f.is_file() and not SKIP_PARTS & set(f.relative_to(ROOT).parts):
                    z.write(f, f.relative_to(ROOT).as_posix())
                    n += 1
    print(f"{out} — {n} files, {out.stat().st_size / 1e6:.1f} MB. Upload to Google Drive: MyDrive/DALIL/")


if __name__ == "__main__":
    main()
